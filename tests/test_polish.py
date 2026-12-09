import subprocess
from pathlib import Path

import pytest

import polish


def block(seconds: int, speaker: str, text: str) -> str:
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"**[{h:02d}:{m:02d}:{s:02d}] {speaker}:** {text}"


RAW = (
    "# Transcript — talk.m4a\n"
    "\n"
    "*Source: talk.m4a, 100 bytes · Transcribed 2026-11-03 · faster-whisper medium · "
    "language en · 2 speakers · speaker engine pyannote community-1 · hint none*\n"
    "\n" + "\n\n".join([
        block(0, "Speaker 1", "sadhu"),
        block(30, "Speaker 2", "So, um, today we talk about vedana."),
        block(400, "Speaker 2", "Vedana is, is feeling. Craving follows."),
        block(1200, "Speaker 1", "Thank you bhante."),
    ]) + "\n"
)


@pytest.fixture
def raw(tmp_path):
    path = tmp_path / "finished" / "talk.md"
    path.parent.mkdir()
    path.write_text(RAW, encoding="utf-8")
    return path


# --- parsing ---------------------------------------------------------------

def test_parse_separates_header_and_blocks():
    header, blocks = polish.parse_transcript(RAW)
    assert header[0] == "# Transcript — talk.m4a"
    assert header[1].startswith("*Source:")
    assert [b[0] for b in blocks] == [0, 30, 400, 1200]
    assert blocks[1] == (30, "Speaker 2", "So, um, today we talk about vedana.")


# --- chunking --------------------------------------------------------------

def test_chunks_end_at_block_boundaries_and_keep_every_block():
    blocks = polish.parse_transcript(RAW)[1]
    chunks = polish.chunk_blocks(blocks, chunk_seconds=600)
    assert [len(c) for c in chunks] == [3, 1]
    assert chunks[0][0][0] == 0 and chunks[1][0][0] == 1200
    assert [b for c in chunks for b in c] == blocks


def test_no_chunk_spans_more_than_the_time_limit():
    blocks = [(i * 150, "Speaker 1", "x" * 20) for i in range(20)]
    for chunk in polish.chunk_blocks(blocks, chunk_seconds=600):
        assert chunk[-1][0] - chunk[0][0] < 600


def test_the_size_limit_cuts_a_chunk_of_short_blocks():
    blocks = [(i * 5, "Speaker 1", "x" * 3000) for i in range(20)]  # 100 s apart, big texts
    for chunk in polish.chunk_blocks(blocks, chunk_seconds=600, max_chars=10000):
        assert sum(len(b[2]) for b in chunk) <= 10000 or len(chunk) == 1


def test_one_oversized_block_is_its_own_chunk():
    blocks = [(0, "Speaker 1", "x" * 500), (10, "Speaker 2", "y" * 50000), (20, "Speaker 1", "z")]
    chunks = polish.chunk_blocks(blocks, chunk_seconds=600, max_chars=1000)
    assert [len(c) for c in chunks] == [1, 1, 1]


def test_a_single_block_is_one_chunk():
    assert len(polish.chunk_blocks([(0, "Speaker 1", "hi")])) == 1


# --- prompts ----------------------------------------------------------------

def test_polish_prompt_holds_the_chunk_and_the_source_documents():
    prompt = polish.polish_prompt("[00:00:00] Speaker 1: sadhu",
                                  "--- start of source document \"pali.md\" ---\nmettā\n"
                                  "--- end of source document \"pali.md\" ---")
    assert "[00:00:00] Speaker 1: sadhu" in prompt
    assert 'source document "pali.md"' in prompt
    assert "mettā" in prompt


def test_without_sources_the_prompt_says_so():
    assert "(No source documents were given" in polish.read_sources([])


def test_read_sources_names_each_document(tmp_path):
    doc = tmp_path / "idiom.md"
    doc.write_text("the idiom", encoding="utf-8")
    text = polish.read_sources([doc])
    assert '--- start of source document "idiom.md" ---\nthe idiom\n--- end' in text


def test_read_sources_reports_a_missing_document(tmp_path):
    with pytest.raises(polish.PolishError, match=r"cannot read source document .*missing\.md"):
        polish.read_sources([tmp_path / "missing.md"])


def test_summary_prompt_holds_the_title_and_the_transcript():
    prompt = polish.summary_prompt("BODY", "SOURCES", "Talk one")
    assert "# Summary: Talk one" in prompt
    assert "BODY" in prompt and "SOURCES" in prompt


# --- model calls -------------------------------------------------------------

class FakeRunner:
    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.answers.pop(0)


def test_polish_calls_the_model_once_per_chunk_then_once_for_the_summary(raw):
    runner = FakeRunner(["polished one", "polished two", "# Summary: talk"])
    polished_path, summary_path = polish.polish_file(
        raw, [], runner=runner, log=lambda *_: None)
    assert len(runner.prompts) == 3
    assert "[00:00:00] Speaker 1: sadhu" in runner.prompts[0]
    assert "[00:20:00] Speaker 1: Thank you bhante." in runner.prompts[1]
    assert "polished one" in runner.prompts[2] and "polished two" in runner.prompts[2]
    text = polished_path.read_text(encoding="utf-8")
    assert text.startswith("# talk\n")
    assert "polished one\n\npolished two" in text
    assert "_Polished automatically with deepseek-flash from the raw transcript talk.md" in text
    assert summary_path.read_text(encoding="utf-8") == "# Summary: talk\n"


def test_a_fenced_answer_is_unwrapped(raw):
    runner = FakeRunner(["```\npolished one\n```", "```\nsecond\n```", "```\n# S\n```"])
    polished_path, summary_path = polish.polish_file(raw, [], runner=runner, log=lambda *_: None)
    assert "```" not in polished_path.read_text(encoding="utf-8")
    assert summary_path.read_text(encoding="utf-8") == "# S\n"


def test_an_empty_answer_is_an_error(raw):
    with pytest.raises(polish.PolishError, match="no text"):
        polish.polish_file(raw, [], runner=FakeRunner(["  ", "x", "y"]), log=lambda *_: None)


def test_existing_outputs_are_kept_without_force(raw):
    polish.polish_file(raw, [], runner=FakeRunner(["a", "b", "c"]), log=lambda *_: None)
    with pytest.raises(polish.PolishError, match="exists; use --force"):
        polish.polish_file(raw, [], runner=FakeRunner(["d", "e", "f"]), log=lambda *_: None)


def test_force_rebuilds_both_outputs(raw):
    polish.polish_file(raw, [], runner=FakeRunner(["a", "b", "c"]), log=lambda *_: None)
    polished_path, summary_path = polish.polish_file(
        raw, [], force=True, runner=FakeRunner(["d", "e", "f"]), log=lambda *_: None)
    assert "d" in polished_path.read_text(encoding="utf-8")
    assert summary_path.read_text(encoding="utf-8") == "f\n"
    assert not list(raw.parent.glob("*.tmp"))


def test_a_file_without_blocks_is_an_error(tmp_path):
    empty = tmp_path / "empty.md"
    empty.write_text("# nothing here\n", encoding="utf-8")
    with pytest.raises(polish.PolishError, match="no transcript blocks"):
        polish.polish_file(empty, [], runner=FakeRunner([]), log=lambda *_: None)


# --- bare time stamps get their speaker back -------------------------------

def test_a_bare_time_stamp_gets_the_speaker_of_the_raw_block():
    blocks = [(0, "Speaker 1", "a"), (30, "Speaker 1", "b"), (400, "Speaker 2", "c"), (900, "Speaker 1", "d")]
    text = ("**Speaker 1:** [00:00:00] First paragraph.\n\n"
            "[00:00:30] Second paragraph of the same speaker.\n\n"
            "**Speaker 2:** [00:06:40] A question.\n\n"
            "[00:15:00] Back to the teacher.")
    out = polish.label_bare_turns(text, blocks)
    assert out.splitlines()[2] == "**Speaker 1:** [00:00:30] Second paragraph of the same speaker."
    assert out.splitlines()[4] == "**Speaker 2:** [00:06:40] A question."
    assert out.splitlines()[6] == "**Speaker 1:** [00:15:00] Back to the teacher."


def test_a_label_after_the_time_is_not_labelled_twice():
    out = polish.label_bare_turns("[00:00:30] **Speaker 1:** text", [(0, "Speaker 1", "a")])
    assert out == "[00:00:30] **Speaker 1:** text"


def test_a_time_before_the_first_block_is_left_alone():
    assert polish.label_bare_turns("[00:00:00] x", [(30, "Speaker 1", "a")]) == "[00:00:00] x"


def test_polish_file_applies_the_label_rule(raw):
    runner = FakeRunner([
        "**Speaker 1:** [00:00:00] sadhu\n\n[00:00:30] same speaker, new paragraph",
        "**Speaker 1:** [00:20:00] thank you",
        "summary",
    ])
    polished_path, _ = polish.polish_file(raw, [], runner=runner, log=lambda *_: None)
    text = polished_path.read_text(encoding="utf-8")
    assert "**Speaker 2:** [00:00:30] same speaker, new paragraph" in text


# --- pi command ----------------------------------------------------------------

def test_run_pi_passes_the_prompt_on_stdin_and_returns_stdout(monkeypatch):
    calls = {}

    def fake_run(cmd, **kwargs):
        calls["cmd"], calls["kwargs"] = cmd, kwargs
        return subprocess.CompletedProcess(cmd, 0, stdout="the answer\n", stderr="")

    monkeypatch.setattr(polish.shutil, "which", lambda name: "/usr/bin/pi")
    monkeypatch.setattr(polish.subprocess, "run", fake_run)
    assert polish.run_pi("PROMPT") == "the answer\n"
    assert calls["cmd"][0] == "pi"
    assert "--provider" in calls["cmd"] and "deepseek" in calls["cmd"]
    assert "deepseek-flash" in calls["cmd"] and "off" in calls["cmd"]
    # No tools: the polisher must give the model no way to act on this folder.
    assert "-nt" in calls["cmd"]
    assert calls["kwargs"]["input"] == "PROMPT"
    assert calls["kwargs"]["timeout"] == polish.PI_TIMEOUT_SECONDS


def test_run_pi_without_pi_installed(monkeypatch):
    monkeypatch.setattr(polish.shutil, "which", lambda name: None)
    with pytest.raises(polish.PolishError, match="pi is not installed"):
        polish.run_pi("PROMPT")


def test_run_pi_reports_a_failure(monkeypatch):
    monkeypatch.setattr(polish.shutil, "which", lambda name: "/usr/bin/pi")
    monkeypatch.setattr(polish.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a[0], 1, stdout="", stderr="boom"))
    with pytest.raises(polish.PolishError, match="pi failed: boom"):
        polish.run_pi("PROMPT")


def test_run_pi_timeout_is_an_error(monkeypatch):
    monkeypatch.setattr(polish.shutil, "which", lambda name: "/usr/bin/pi")
    monkeypatch.setattr(polish.subprocess, "run",
                        lambda *a, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired("pi", 900)))
    with pytest.raises(polish.PolishError, match="did not answer within 900 s"):
        polish.run_pi("PROMPT")


def test_run_pi_reports_a_missing_binary_as_an_error(monkeypatch):
    monkeypatch.setattr(polish.shutil, "which", lambda name: "/usr/bin/pi")

    def no_binary(cmd, **kwargs):
        raise FileNotFoundError("pi")

    monkeypatch.setattr(polish.subprocess, "run", no_binary)
    with pytest.raises(polish.PolishError, match="cannot start pi"):
        polish.run_pi("PROMPT")


def test_an_answer_that_is_only_a_fence_is_no_text(raw):
    with pytest.raises(polish.PolishError, match="no text"):
        polish.polish_file(raw, [], runner=FakeRunner(["```", "x", "y"]), log=lambda *_: None)


def test_a_failed_write_leaves_no_tmp_file_and_is_reported(raw, monkeypatch, tmp_path):
    polish.polish_file(raw, [], runner=FakeRunner(["a", "b", "c"]), log=lambda *_: None)
    polished_path, summary_path = polish.output_paths(raw)
    real_write = Path.write_text
    calls = {"n": 0}

    def failing_write(self, text, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:  # the polished file's first write under --force
            raise OSError("disk full")
        return real_write(self, text, **kwargs)

    monkeypatch.setattr(Path, "write_text", failing_write)
    with pytest.raises(polish.PolishError, match="cannot write"):
        polish.polish_file(raw, [], force=True, runner=FakeRunner(["d", "e", "f"]), log=lambda *_: None)
    assert not list(raw.parent.glob("*.tmp"))
    # The earlier polished file is still whole: the rename never happened.
    assert "a" in real_read(polished_path)


def real_read(path):
    return path.read_text(encoding="utf-8")


def test_a_fast_transcript_without_speaker_labels_polishes(tmp_path):
    raw = tmp_path / "finished" / "talk.md"
    raw.parent.mkdir()
    raw.write_text("# Transcript — talk.m4a\n\n*Source: talk*\n\n"
                   "**[00:00:00]** First words.\n\n**[00:00:30]** More words.\n",
                   encoding="utf-8")
    runner = FakeRunner(["polished", "summary"])
    polished_path, summary_path = polish.polish_file(raw, [], runner=runner, log=lambda *_: None)
    assert "[00:00:00] First words." in runner.prompts[0]
    assert "carries no speaker labels" in runner.prompts[0]
    assert 'start every turn with the label you are given' in runner.prompts[0]
    assert polished_path.exists()


def test_a_speaker_transcript_keeps_the_label_rules(raw):
    runner = FakeRunner(["a", "b", "c"])
    polish.polish_file(raw, [], runner=runner, log=lambda *_: None)
    assert "carries no speaker labels" not in runner.prompts[0]


def test_bad_course_or_source_paths_exit_2_once_before_any_work(raw, tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(polish, "polish_file", lambda *a, **k: calls.append(a))
    missing_doc = tmp_path / "nope.md"
    assert polish.main(["--finished", str(raw.parent), "--sources", str(missing_doc)]) == 2
    assert polish.main(["--finished", str(raw.parent),
                        "--course", str(tmp_path / "no-course")]) == 2
    assert calls == []
    out = capsys.readouterr().out
    assert out.count("source document not found") == 1
    assert out.count("course folder not found") == 1


# --- file planning and dry run ---------------------------------------------------

def test_plan_files_skips_by_products_and_names_named_files(tmp_path, raw):
    (tmp_path / "finished" / "talk_polished.md").write_text("x", encoding="utf-8")
    (tmp_path / "finished" / "talk_summary.md").write_text("x", encoding="utf-8")
    assert polish.plan_files([], raw.parent) == [raw]
    other = tmp_path / "other.md"
    other.write_text("x", encoding="utf-8")
    assert polish.plan_files([other], raw.parent) == [other]
    assert polish.plan_files([raw.parent], raw.parent) == [raw]


def test_plan_files_missing_input_is_an_error(tmp_path):
    with pytest.raises(polish.PolishError, match="input not found"):
        polish.plan_files([tmp_path / "nope.md"], tmp_path)


def test_main_dry_run_makes_no_call_and_prints_the_plan(raw, capsys):
    assert polish.main(["--finished", str(raw.parent), "--sources", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "chunks: 2" in out and "chunk 1: 3 blocks" in out and "chunk 2: 1 blocks" in out
    assert "--- first prompt ---" in out
    assert "[00:00:00] Speaker 1: sadhu" in out


def test_main_with_nothing_to_do_returns_0(tmp_path, capsys):
    assert polish.main(["--finished", str(tmp_path), "--sources", "--dry-run"]) == 0
    assert "nothing to polish" in capsys.readouterr().out


def test_main_returns_1_when_a_file_fails(raw, tmp_path, monkeypatch, capsys):
    doc = tmp_path / "idiom.md"
    doc.write_text("the idiom", encoding="utf-8")
    monkeypatch.setattr(polish, "polish_file",
                        lambda raw, sources, force=False, runner=None, log=print:
                        (_ for _ in ()).throw(polish.PolishError("the model returned no text")))
    assert polish.main(["--finished", str(raw.parent), "--sources", str(doc)]) == 1
    assert "the model returned no text" in capsys.readouterr().out


def test_main_warns_and_polishes_with_no_source_document(raw, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(polish, "polish_file", lambda *a, **k: calls.append(a))
    assert polish.main(["--finished", str(raw.parent), "--sources"]) == 0
    assert len(calls) == 1
    out = capsys.readouterr().out
    assert "warning: talk.md: no source document (none was given)" in out
    assert "falls back on its own knowledge" in out


def test_main_asks_for_sources_when_the_flag_is_omitted(raw, monkeypatch):
    idiom, pali = raw.parent / "idiom.md", raw.parent / "pali.md"
    idiom.write_text("x", encoding="utf-8")
    pali.write_text("x", encoding="utf-8")
    monkeypatch.setattr("builtins.input", lambda prompt: f"{idiom} {pali}")
    monkeypatch.setattr(polish.sys, "stdin", FakeTty(True))
    seen = {}

    def fake_polish(raw, sources, force=False, runner=None, log=print):
        seen["sources"] = sources

    monkeypatch.setattr(polish, "polish_file", fake_polish)
    assert polish.main(["--finished", str(raw.parent)]) == 0
    assert [p.name for p in seen["sources"]] == ["idiom.md", "pali.md"]


class FakeTty:
    def __init__(self, isatty):
        self._isatty = isatty

    def isatty(self):
        return self._isatty


def test_main_without_a_terminal_and_without_sources_warns_and_polishes(raw, monkeypatch, capsys):
    monkeypatch.setattr(polish.sys, "stdin", FakeTty(False))
    calls = []
    monkeypatch.setattr(polish, "polish_file", lambda *a, **k: calls.append(a))
    assert polish.main(["--finished", str(raw.parent)]) == 0
    assert len(calls) == 1
    out = capsys.readouterr().out
    assert "warning: no source documents given: pass --sources FILE" in out
    assert "falls back on its own knowledge" in out


def test_a_closed_stdin_is_a_warning_not_a_traceback(raw, monkeypatch, capsys):
    monkeypatch.setattr(polish.sys, "stdin", FakeTty(True))

    def closed(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", closed)
    calls = []
    monkeypatch.setattr(polish, "polish_file", lambda *a, **k: calls.append(a))
    assert polish.main(["--finished", str(raw.parent)]) == 0
    assert len(calls) == 1
    assert "warning: no source documents given: pass --sources FILE" in capsys.readouterr().out


def test_dry_run_does_not_ask_for_sources(raw, monkeypatch, capsys):
    def must_not_ask(prompt):
        raise AssertionError("a dry run asked for source documents")

    monkeypatch.setattr("builtins.input", must_not_ask)
    assert polish.main(["--finished", str(raw.parent), "--dry-run"]) == 0
    assert "chunks: 2" in capsys.readouterr().out


# --- course chapters matched by title -------------------------------------------

COURSE_FILES = [
    "0.1. About the Course.md",
    "1.5. Study of Apples.md",
    "1.6. Study of Pears.md",
    "1.7. Study of Plums.md",
    "2.2. Mend the Fence.md",
    "3.4. Growing Tomatoes.md",
    "4.1. The Inner Orchard.md",
    "4.6. Saṅgha.md",
    "4. Orchard.md",
    "5. Vedanā.md",
    "5.1. Sukha-vedanā.md",
    "6. Anicca.md",
    "7. Dukkha.md",
    "7.1. Recognizing Dukkha.md",
    "7.2. The Source of  Dukkha.md",
    "7.3. Giving Up Interest in Dukkha.md",
    "8. Anatta.md",
    "8.5. Nibbidā.md",
    "X Notes to process.md",
]


@pytest.fixture
def course(tmp_path):
    folder = tmp_path / "course"
    folder.mkdir()
    for name in COURSE_FILES:
        (folder / name).write_text(f"text of {name}\n", encoding="utf-8")
    return folder


def titled(tmp_path, title, folder=None):
    raw = tmp_path / (title + ".md")
    raw.write_text(
        f"# Transcript — {title}.m4a\n\n*Source: {title}.m4a, 100 bytes*\n\n"
        + block(0, "Speaker 1", "sadhu") + "\n",
        encoding="utf-8")
    return raw


def names(paths):
    return [p.name for p in paths]


def test_the_title_drops_the_fixed_prefix_and_the_audio_extension(tmp_path):
    raw = tmp_path / "D17 Sangha Q&A.md"
    raw.write_text("# Transcript — D17 Sangha Q&A.m4a\n\n*Source: x*\n\n", encoding="utf-8")
    assert polish.transcript_title(raw) == "D17 Sangha Q&A"
    bare = tmp_path / "talk.md"
    bare.write_text("no header here\n", encoding="utf-8")
    assert polish.transcript_title(bare) == "talk"


def test_fold_ignores_diacritics_case_punctuation_and_spacing():
    assert polish.fold("Saṅgha") == "sangha"
    assert polish.fold("Sukha-vedanā") == "sukhavedana"
    assert polish.fold("  Q&A! ") == "qa"


@pytest.mark.parametrize("title, expected", [
    ("D10 Growing Tomatoes Q&A", ["3.4. Growing Tomatoes.md"]),
    ("D17 Sangha Q&A", ["4.6. Saṅgha.md"]),
    ("D18 Sukhavedana Q&A", ["5.1. Sukha-vedanā.md"]),
    ("D2 Study of Apples,pears,plums Q&A", ["1.5. Study of Apples.md", "1.6. Study of Pears.md", "1.7. Study of Plums.md"]),
    ("D33 Anicca, Dukkha, Anatta Q&A", ["6. Anicca.md", "7. Dukkha.md", "8. Anatta.md"]),
    ("D29 The Source of Dukkha Q&A", ["7.2. The Source of  Dukkha.md"]),
    ("D12 The Inner Orchard Q&A", ["4.1. The Inner Orchard.md"]),
    ("D35 Nibbida Q&A", ["8.5. Nibbidā.md"]),
    ("D5 Mend the Fence (continued) Q&A", ["2.2. Mend the Fence.md"]),
])
def test_titles_find_their_chapters(tmp_path, course, title, expected):
    raw = titled(tmp_path, title)
    assert names(polish.course_chapters(raw, course)) == expected


def test_the_section_heading_wins_for_a_single_word_title(tmp_path, course):
    # "dukkha" alone names the section heading, not one of its chapters.
    raw = titled(tmp_path, "D28 Dukkha Q&A")
    assert names(polish.course_chapters(raw, course)) == ["7. Dukkha.md"]


def test_overlap_counts_whole_words_not_letters(tmp_path, course):
    # Regression (review 2026-11-04): overlap was counted on names already folded without
    # spaces, so it was always 0 and a tie went to the longest file name.
    assert polish.fold_words("Sukha-vedanā").split() == ["sukha", "vedana"]
    raw = titled(tmp_path, "Sukha vedana Q&A")
    # Two shared words with 5.1 beat one shared word with the section heading 5.
    assert names(polish.course_chapters(raw, course)) == ["5.1. Sukha-vedanā.md"]


def test_a_part_that_shares_no_whole_word_matches_nothing(tmp_path, course):
    raw = titled(tmp_path, "D40 Zzzblorp Q&A")
    assert polish.course_chapters(raw, course) == []


def test_a_title_from_another_course_matches_nothing(tmp_path, course):
    raw = tmp_path / "day1.md"
    raw.write_text("# Transcript — day1.mp3\n\n*Source: day1.mp3*\n\n" + block(0, "Speaker 1", "x"),
                   encoding="utf-8")
    assert polish.course_chapters(raw, course) == []


def test_x_prefixed_notes_are_not_chapters(tmp_path, course):
    raw = titled(tmp_path, "Notes to process")
    assert polish.course_chapters(raw, course) == []


def test_a_missing_course_folder_is_an_error(tmp_path):
    with pytest.raises(polish.PolishError, match="course folder not found"):
        polish.course_chapters(tmp_path / "x.md", tmp_path / "nope")


def test_sources_for_puts_the_chapters_first_then_the_named_files(tmp_path, course):
    raw = titled(tmp_path, "D17 Sangha Q&A")
    extra = tmp_path / "idiom.md"
    extra.write_text("x", encoding="utf-8")
    sources = polish.sources_for(raw, course, [extra])
    assert names(sources) == ["4.6. Saṅgha.md", "idiom.md"]


def test_main_with_a_course_passes_each_transcript_its_own_chapters(raw, monkeypatch, capsys):
    course = raw.parent.parent / "course"
    course.mkdir()
    (course / "4.6. Saṅgha.md").write_text("the chapter", encoding="utf-8")
    raw.write_text(RAW.replace("# Transcript — talk.m4a", "# Transcript — D17 Sangha Q&A.m4a"),
                   encoding="utf-8")
    seen = {}

    def fake_polish(raw, sources, force=False, runner=None, log=print):
        seen["sources"] = sources

    monkeypatch.setattr(polish, "polish_file", fake_polish)
    assert polish.main(["--finished", str(raw.parent), "--course", str(course)]) == 0
    assert names(seen["sources"]) == ["4.6. Saṅgha.md"]


def test_main_with_a_course_and_no_match_warns_and_polishes(raw, monkeypatch, capsys):
    course = raw.parent.parent / "course"
    course.mkdir()
    (course / "1.1. Other.md").write_text("unrelated", encoding="utf-8")
    calls = []
    monkeypatch.setattr(polish, "polish_file", lambda *a, **k: calls.append(a))
    assert polish.main(["--finished", str(raw.parent), "--course", str(course)]) == 0
    assert len(calls) == 1
    assert calls[0][1] == []
    out = capsys.readouterr().out
    assert "warning: talk.md: no source document (no chapter of course is named like 'talk')" in out
    assert "falls back on its own knowledge" in out


def test_dry_run_with_a_course_shows_the_chosen_chapters(raw, capsys):
    course = raw.parent.parent / "course"
    course.mkdir()
    (course / "4.6. Saṅgha.md").write_text("the chapter", encoding="utf-8")
    raw.write_text(RAW.replace("# Transcript — talk.m4a", "# Transcript — D17 Sangha Q&A.m4a"),
                   encoding="utf-8")
    assert polish.main(["--finished", str(raw.parent), "--course", str(course), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "source documents: 1" in out
    assert 'source document "4.6. Saṅgha.md"' in out
