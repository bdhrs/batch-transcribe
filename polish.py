"""Polish batch-transcribe transcripts with a second pass through an LLM, then summarise them.

A general tool for any project: it reads a raw transcript made by transcribe.py, cuts it into
chunks along speaker-block boundaries, has an LLM turn each chunk into readable text with the
Pali terms corrected, and writes a polished transcript and a summary beside the raw one.

The LLM is reached through the `pi` command-line agent, so no key or HTTP client lives in this
repository. Source documents named by the user go into every prompt: they give the language
and the idiom the polished text should follow. With `--course DIR` the chapters of a written
course are matched to each transcript by its title, so every transcript gets its own day's text.
"""

import argparse
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path
from typing import Callable

TOOL = "pi"
PROVIDER = "deepseek"
MODEL = "deepseek-flash"
CHUNK_SECONDS = 600
MAX_CHUNK_CHARS = 12000
PI_TIMEOUT_SECONDS = 900
PI_FLAGS = ["-p", "--provider", PROVIDER, "--model", MODEL, "--thinking", "off",
            "-nc", "-ne", "-ns", "-nt", "--no-session"]

# A block of transcribe.py: "**[HH:MM:SS] Speaker N:** text", or "**[HH:MM:SS]** text" on --fast.
BLOCK = re.compile(r"^\*\*\[(\d\d):(\d\d):(\d\d)\](?: (Speaker \d+):)?\*\*\s*(.*)$")

POLISH_PROMPT = """You are an expert editor and Pali scholar helping a Buddhist teacher turn a raw \
speech-to-text transcript into readable text.

# What you get
A transcript chunk of about ten minutes. Each block starts with a time like [00:12:05] and a \
speaker label such as "Speaker 2:". The speaker labels are automatic guesses: a label can change \
when the same person speaks again, and a short remark is sometimes given to the wrong person.

# Source documents
The texts between the markers below come from the project this recording belongs to. They give \
the language and the idiom to follow, and the correct spelling of names and Pali terms. Treat \
them as the authority for spelling.
{sources_block}
# Transcript chunk
<transcript>
{chunk}
</transcript>

# Task
Rewrite the chunk as clean, readable English that keeps what was said.

# Rules
1. Voice: keep each speaker's own phrasing, sentence order, humour and rhetorical questions. \
Remove only fillers (um, ah), false starts, stumbles and word-for-word repetitions.
2. Speakers: start every turn with the label you are given, as "**Speaker 2:**", followed by its
first time stamp. Merge consecutive blocks of the same speaker into one turn, even when they are
far apart in time. Leave a blank line between turns. Never start a paragraph with a time stamp
alone: a time stamp always follows a speaker label.
3. Punctuation and paragraphs: add full stops, commas and question marks; break a long turn \
into paragraphs at natural changes of subject.
4. Pali and Sanskrit: write every Pali term in italics with its full diacritics (mettā, dukkha, \
vedanā, satipaṭṭhāna). Use the source documents for the spelling. When the teacher repeats a \
term in its Sanskrit form for the audience (mettā and maitrī, dhamma and dharma), keep the \
Sanskrit form in italics. Correct misheard terms when the context makes the word clear.
5. Do not add, explain, summarise or reorder anything. Do not drop a turn, even a short one. \
Do not add headings, notes or comments.
6. Keep the first time stamp of each turn at the start of the turn, in the form [00:12:05],
right after the speaker label. Drop the other block time stamps.

Return only the rewritten chunk."""

SUMMARY_PROMPT = """You are writing a summary of a recorded session for a Buddhist teacher.

# Source documents
The texts between the markers below come from the project this recording belongs to. They give \
the language and the idiom to follow, and the correct spelling of names and Pali terms.
{sources_block}
# Polished transcript
<transcript>
{transcript}
</transcript>

# Task
Write a summary in Markdown, for someone who was not there.

# Rules
1. Start with one title line: "# Summary: {title}".
2. Then "## Speakers": one short line per speaker, saying who they seem to be (for example the \
teacher, a second monk, a student, the whole group) based only on what they say. Say "Speaker \
N" so the reader can find them in the transcript.
3. Then "## Topics": a numbered list in the order of the recording. Each point starts with the \
time it begins, like "1. [00:03:12] ...", states the question or the topic, then the answer or \
the teaching that was given. Pali terms in italics with their diacritics.
4. Then "## Points to revisit": a short list of passages that were unclear, garbled or left \
unanswered, each with its time. Write "None" when there are none.
5. Keep the teacher's meaning exactly. Do not add outside knowledge. Do not editorialise.

Return only the summary."""

NOTICE = (
    "_Polished automatically with {model} from the raw transcript {raw}. Speaker labels are "
    "automatic guesses. Times mark where each turn begins._\n"
)


class PolishError(Exception):
    pass


def fold(text: str) -> str:
    """Lower-case letters only: diacritics, hyphens, punctuation and spacing are ignored."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    letters = (c for c in decomposed if not unicodedata.combining(c) and c.isalpha())
    return "".join(letters)


def transcript_title(raw: Path) -> str:
    """The title a transcript is known by: its first header line without the fixed prefix and
    the audio extension, else its file stem. transcribe.py writes "# Transcript — <name>.<ext>"."""
    try:
        for line in raw.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                return clean_title(line[2:].strip())
    except (OSError, UnicodeDecodeError):
        pass
    return raw.stem


def clean_title(text: str) -> str:
    text = re.sub(r"^Transcript\s*[—–-]\s*", "", text)
    return re.sub(r"\.(m4a|mp3|wav|flac|ogg|opus|aac|wma|mp4|mkv)$", "", text, flags=re.IGNORECASE)


def course_chapters(raw: Path, course_dir: Path) -> list[Path]:
    """The written chapters of a course that belong to one transcript, found by its title.

    A transcript title such as "D17 Sangha Q&A" or "D2 Study of Apples, pears, plums" is split
    on commas and the word "and". A part that equals a chapter's folded name (see fold) takes
    that chapter. Otherwise the chapter wins whose folded words overlap the part's words most,
    counting whole words only ("vedana" and "sukha vedana" share one word; "up" does not match a
    word that merely contains it). On a tie the longer name wins, so a chapter beats its section
    heading ("sukhavedana" names "5.1. Sukha-vedanā", not "5. Vedanā") while a single word still
    names the section heading ("dukkha" names "7. Dukkha"). A part that shares no whole word with
    any chapter is not matched. The leading section number of a chapter file name ("4.6. ") is
    not part of the name.
    """
    if not course_dir.is_dir():
        raise PolishError(f"course folder not found: {course_dir}")
    chapters = sorted(p for p in course_dir.glob("*.md") if not p.name.startswith("X "))
    named = [(fold(re.sub(r"^[0-9.]+\s*", "", p.stem)), p) for p in chapters]
    word_lists = [(fold_words(p.stem).split(), p) for p in chapters]
    title = transcript_title(raw)
    title = re.sub(r"^D\d+\s+", "", title)
    title = re.sub(r"\s*(Q&A|QA)\s*$", "", title, flags=re.IGNORECASE)
    title = title.replace("(continued)", "")
    parts = [q.strip() for q in re.split(r"[,;/]|\band\b", title) if q.strip()]
    found: list[Path] = []
    for part in parts:
        folded = fold(part)
        equal = [path for name, path in named if name == folded]
        wanted = set(fold_words(part).split())
        near = sorted(((len(wanted & set(words)), len(words), path)
                       for words, path in word_lists if wanted & set(words)),
                      key=lambda item: (-item[0], -item[1]))
        chosen = equal or ([near[0][2]] if near else [])
        for path in chosen:
            if path not in found:
                found.append(path)
    return found


def fold_words(text: str) -> str:
    """fold() with the word boundaries kept, as single spaces."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    kept = "".join(c if not unicodedata.combining(c) else "" for c in decomposed)
    return " ".join(re.findall(r"[a-z]+", kept))


def sources_for(raw: Path, course_dir: Path | None, extra: list[Path]) -> list[Path]:
    """The source documents of one transcript: its course chapters, then the ones given by hand."""
    chapters = course_chapters(raw, course_dir) if course_dir else []
    return chapters + [p for p in extra if p not in chapters]


def parse_transcript(text: str) -> tuple[list[str], list[tuple[int, str | None, str]]]:
    """Return (header_lines, blocks). A block is (seconds, speaker, text); speaker is None
    for a --fast transcript, which carries no speaker labels."""
    header, blocks, in_header = [], [], True
    for line in text.splitlines():
        match = BLOCK.match(line.strip())
        if match:
            in_header = False
            h, m, s = (int(g) for g in match.groups()[:3])
            blocks.append((h * 3600 + m * 60 + s, match.group(4), match.group(5).strip()))
        elif in_header and line.strip():
            header.append(line.strip())
    return header, blocks


def chunk_blocks(blocks: list[tuple[int, str, str]], chunk_seconds: int = CHUNK_SECONDS,
                 max_chars: int = MAX_CHUNK_CHARS) -> list[list[tuple[int, str, str]]]:
    """Cut blocks into chunks at speaker-block boundaries.

    A chunk ends when adding the next block would pass the time span or the size limit, so no
    block is split or lost. One very long block forms its own chunk.
    """
    chunks: list[list[tuple[int, str, str]]] = []
    current: list[tuple[int, str, str]] = []
    size = 0
    for block in blocks:
        text_len = len(block[2])
        if current and (block[0] - current[0][0] >= chunk_seconds or size + text_len > max_chars):
            chunks.append(current)
            current, size = [], 0
        current.append(block)
        size += text_len
    if current:
        chunks.append(current)
    return chunks


def render_blocks(blocks: list[tuple[int, str, str]]) -> str:
    lines = []
    for seconds, speaker, text in blocks:
        h, rem = divmod(seconds, 3600)
        m, s = divmod(rem, 60)
        who = f"{speaker}: " if speaker else ""
        lines.append(f"[{h:02d}:{m:02d}:{s:02d}] {who}{text}")
    return "\n".join(lines)


def read_sources(paths: list[Path]) -> str:
    """The named source documents, each between markers, with its file name."""
    parts = []
    for path in paths:
        try:
            body = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise PolishError(f"cannot read source document {path}: {e}") from None
        parts.append(f'--- start of source document "{path.name}" ---\n{body}\n'
                     f'--- end of source document "{path.name}" ---')
    if not parts:
        return "(No source documents were given. Use your own knowledge of Pali terms.)"
    return "\n\n".join(parts)


UNLABELLED_RULES = (
    "This transcript carries no speaker labels (one voice, or the fast preset): rule 2 does not \
apply. Write paragraphs that each start with the time stamp of the block they begin at, in the \
form [00:12:05], and drop the other block time stamps."
)


def polish_prompt(chunk: str, sources: str, labelled: bool = True) -> str:
    prompt = POLISH_PROMPT.replace("{sources_block}", sources).replace("{chunk}", chunk)
    if not labelled:
        prompt = prompt.replace("# Rules\n", "# Rules\n" + UNLABELLED_RULES + "\n", 1)
    return prompt


def summary_prompt(transcript: str, sources: str, title: str) -> str:
    return (SUMMARY_PROMPT.replace("{sources_block}", sources)
            .replace("{transcript}", transcript).replace("{title}", title))


def ask_llm(prompt: str, runner: Callable[[str], str] | None = None) -> str:
    """Run one prompt through the pi command and return the answer text."""
    answer = strip_fences((runner or run_pi)(prompt))
    if not answer:
        raise PolishError("the model returned no text")
    return answer


def run_pi(prompt: str) -> str:
    if shutil.which(TOOL) is None:
        raise PolishError(f"{TOOL} is not installed or not on the PATH")
    try:
        done = subprocess.run([TOOL, *PI_FLAGS], input=prompt, capture_output=True,
                              text=True, timeout=PI_TIMEOUT_SECONDS, start_new_session=True)
    except subprocess.TimeoutExpired:
        raise PolishError(f"{TOOL} did not answer within {PI_TIMEOUT_SECONDS} s") from None
    except OSError as e:
        raise PolishError(f"cannot start {TOOL}: {e}") from None
    if done.returncode != 0:
        detail = (done.stderr.strip().splitlines() or [f"exit code {done.returncode}"])[-1]
        raise PolishError(f"{TOOL} failed: {detail}")
    return done.stdout


def strip_fences(text: str) -> str:
    """Remove a Markdown code fence when a model wrapped its whole answer in one."""
    stripped = text.strip()
    if stripped.startswith("```"):
        body = stripped.split("\n", 1)[1] if "\n" in stripped else ""
        if body.rstrip().endswith("```"):
            body = body.rstrip()[:-3]
        return body.strip()
    return stripped


BARE_TIME = re.compile(r"^\[(\d\d):(\d\d):(\d\d)\]\s*(.*)$")


def speaker_at(blocks: list[tuple[int, str, str]], seconds: int) -> str | None:
    """The speaker of the raw block that is running at a given time."""
    speaker = None
    for start, who, _ in blocks:
        if start > seconds:
            break
        speaker = who
    return speaker


def label_bare_turns(text: str, blocks: list[tuple[int, str, str]]) -> str:
    """Give every paragraph that starts with a bare time stamp its speaker's label.

    The model sometimes opens a new paragraph of the same speaker with the raw block's time
    stamp alone, which reads as a new speaker. The raw blocks say who was speaking then, so the
    label is restored here rather than trusted to the prompt. A paragraph that already has a
    label is left alone.
    """
    lines = []
    for line in text.splitlines():
        match = BARE_TIME.match(line.strip())
        if match and not match.group(4).startswith("**Speaker"):
            h, m, s = (int(g) for g in match.groups()[:3])
            who = speaker_at(blocks, h * 3600 + m * 60 + s)
            if who:
                line = f"**{who}:** {line.strip()}"
        lines.append(line)
    return "\n".join(lines)


def write_text(tmp: Path, target: Path, text: str) -> None:
    """Write through a temporary name and rename into place; never leave the temporary behind."""
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(target)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise PolishError(f"cannot write {target.name}: {e}") from None


def output_paths(raw: Path) -> tuple[Path, Path]:
    return raw.with_name(raw.stem + "_polished.md"), raw.with_name(raw.stem + "_summary.md")


def polish_file(raw: Path, sources: list[Path], force: bool = False,
                runner: Callable[[str], str] | None = None, log=print) -> tuple[Path, Path]:
    """Polish and summarise one raw transcript; sources_for() names its source documents."""
    polished_path, summary_path = output_paths(raw)
    for path in (polished_path, summary_path):
        if path.exists() and not force:
            raise PolishError(f"{path.name} exists; use --force to rebuild it")
    try:
        text = raw.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise PolishError(f"cannot read {raw}: {e}") from None
    header, blocks = parse_transcript(text)
    if not blocks:
        raise PolishError(f"{raw.name} holds no transcript blocks")
    title = transcript_title(raw)
    sources_text = read_sources(sources)
    if sources:
        log(f"source documents: {', '.join(p.name for p in sources)}")
    chunks = chunk_blocks(blocks)
    labelled = any(who for _, who, _ in blocks)
    log(f"{raw.name}: {len(blocks)} blocks, {len(chunks)} chunk(s), "
        f"{sum(len(c) for c in chunks)} blocks to polish"
        + ("" if labelled else " (no speaker labels)"))

    polished_parts = []
    for index, chunk in enumerate(chunks, 1):
        first, last = chunk[0][0], chunk[-1][0]
        log(f"chunk {index}/{len(chunks)} [{first // 60:02d}:{first % 60:02d} to "
            f"{last // 60:02d}:{last % 60:02d}]: polishing")
        answer = ask_llm(polish_prompt(render_blocks(chunk), sources_text, labelled), runner)
        polished_parts.append(label_bare_turns(answer, chunk))
    polished = "\n\n".join(polished_parts) + "\n"
    notice = NOTICE.format(model=MODEL, raw=raw.name)
    write_text(tmp=polished_path.with_name(polished_path.name + ".tmp"),
               target=polished_path, text=f"# {title}\n\n{notice}\n{polished}")
    log(f"wrote {polished_path.name}")

    log(f"summarising {polished_path.name}")
    summary = ask_llm(summary_prompt(polished, sources_text, title), runner)
    write_text(tmp=summary_path.with_name(summary_path.name + ".tmp"),
               target=summary_path, text=summary.rstrip() + "\n")
    log(f"wrote {summary_path.name}")
    return polished_path, summary_path


def plan_files(inputs: list[Path], finished_dir: Path) -> list[Path]:
    """Raw transcripts to polish: named files, else every finished .md that is not a by-product."""
    if inputs:
        files = []
        for path in inputs:
            if path.is_dir():
                files.extend(sorted(p for p in path.glob("*.md") if is_raw(p)))
            elif path.exists():
                files.append(path)
            else:
                raise PolishError(f"input not found: {path}")
        return files
    return sorted(p for p in finished_dir.glob("*.md") if is_raw(p))


def is_raw(path: Path) -> bool:
    return not path.stem.endswith(("_polished", "_summary"))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="polish",
        description="Polish raw transcripts with an LLM second pass and write a summary.\n"
                    "\n"
                    "examples:\n"
                    "  uv run polish.py                                  # every raw transcript in finished/\n"
                    "  uv run polish.py finished/talk.md                 # one transcript\n"
                    "  uv run polish.py --sources resources/pali.md      # with a source document\n"
                    "\n"
                    "exit codes:\n"
                    "  0  all done\n"
                    "  1  a file failed, or a setup error\n"
                    "  2  bad arguments\n",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", help="raw transcripts or folders of them (default: finished/)")
    ap.add_argument("--sources", nargs="*", default=None, metavar="FILE",
                    help="source documents that give the language and idiom (asked for when omitted)")
    ap.add_argument("--course", default=None, metavar="DIR",
                    help="a folder of written course chapters; each transcript gets the chapters its title names")
    ap.add_argument("--finished", default=None, metavar="DIR", help="the finished folder (default: finished/)")
    ap.add_argument("--force", action="store_true", help="rebuild polished files that already exist")
    ap.add_argument("--dry-run", action="store_true",
                    help="show the chunk plan and the first prompt; call no model")
    return ap


def check_paths(course_dir: Path | None, sources: list[Path]) -> None:
    """Bad arguments stop the run once, before any model call."""
    if course_dir is not None and not course_dir.is_dir():
        raise PolishError(f"course folder not found: {course_dir}")
    for path in sources:
        if not path.is_file():
            raise PolishError(f"source document not found: {path}")


def ask_sources() -> list[Path]:
    """Ask which source documents to include; always asked, since they give the idiom."""
    if not sys.stdin.isatty():
        raise PolishError("no source documents given: pass --sources FILE ...")
    try:
        answer = input("Source documents for the language and idiom (paths separated by spaces, "
                       "or nothing to skip): ").strip()
    except EOFError:
        raise PolishError("no source documents given: pass --sources FILE ...") from None
    return [Path(p) for p in answer.split()] if answer else []


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    finished_dir = Path(args.finished).resolve() if args.finished else Path("finished").resolve()
    try:
        files = plan_files([Path(p) for p in args.inputs], finished_dir)
    except PolishError as e:
        print(e)
        return 2
    if not files:
        print("nothing to polish")
        return 0

    if args.sources is None and args.course is None and not args.dry_run:
        try:
            extra = ask_sources()
        except PolishError as e:
            # No terminal to ask in: go on without source documents rather than stop.
            print(f"warning: {e}; the model falls back on its own knowledge of the terms")
            extra = []
    else:
        extra = [Path(p) for p in (args.sources or [])]
    course_dir = Path(args.course).resolve() if args.course else None
    try:
        check_paths(course_dir, extra)
    except PolishError as e:
        print(e)
        return 2

    failed = 0
    for raw in files:
        try:
            sources = sources_for(raw, course_dir, extra)
            if not sources and not args.dry_run:
                if course_dir:
                    detail = (f"no chapter of {course_dir.name} is named like "
                              f"{transcript_title(raw)!r}")
                else:
                    detail = "none was given"
                print(f"warning: {raw.name}: no source document ({detail}); "
                      "the model falls back on its own knowledge of the terms")
            if args.dry_run:
                dry_run(raw, sources)
            else:
                polish_file(raw, sources, force=args.force)
        except PolishError as e:
            print(f"{raw.name}: {e}")
            failed += 1
            continue
    return 1 if failed else 0

def dry_run(raw: Path, sources: list[Path]) -> None:
    try:
        text = raw.read_text(encoding="utf-8")
        sources_text = read_sources(sources)
    except (OSError, UnicodeDecodeError) as e:
        raise PolishError(f"cannot read {raw}: {e}") from None
    _, blocks = parse_transcript(text)
    if not blocks:
        raise PolishError(f"{raw.name} holds no transcript blocks")
    chunks = chunk_blocks(blocks)
    print(f"dry run: {raw.name}")
    print(f"  blocks: {len(blocks)}; chunks: {len(chunks)}; source documents: {len(sources)}")
    for index, chunk in enumerate(chunks, 1):
        first, last = chunk[0][0], chunk[-1][0]
        print(f"  chunk {index}: {len(chunk)} blocks, {first // 60:02d}:{first % 60:02d} to "
              f"{last // 60:02d}:{last % 60:02d}, prompt {len(polish_prompt(render_blocks(chunk), sources_text))} chars")
    print("  --- first prompt ---")
    print(polish_prompt(render_blocks(chunks[0]), sources_text, any(who for _, who, _ in blocks)))
    print("  --- end of first prompt ---")


if __name__ == "__main__":
    sys.exit(main())
