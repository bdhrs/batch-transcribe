"""Batch transcription: audio files in todo/ become speaker-labelled transcripts in finished/."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import wave
from pathlib import Path
from typing import Mapping, NamedTuple

TOOL_VERSION = "2.0"
DEFAULT_HOME = Path("~/.local/share/batch-transcribe").expanduser()
MODEL_CACHE = Path("~/.cache/batch-transcribe/whisper").expanduser()
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma", ".mp4", ".mkv"}
BLOCK_SECONDS = 30
READY_AGE_SECONDS = 60
SIZE_GAP_SECONDS = 5
PROGRESS_SECONDS = 60
PYANNOTE_CACHE = Path("~/.cache/batch-transcribe/pyannote").expanduser()
PIPELINE_NAME = "pyannote/speaker-diarization-community-1"
ENGINE_NAME = "pyannote community-1"
ACCESS_HELP = ("If this is an access problem: accept the terms on "
               "https://huggingface.co/pyannote/speaker-diarization-community-1 and log in with: "
               "uvx --from huggingface_hub hf auth login. If it is a network problem: try again when the connection is back.")

_log_file = None
_models = {}


def resolve_home(env: Mapping[str, str], script_dir: Path) -> Path:
    """BATCH_TRANSCRIBE_HOME wins; else the script folder when it is a source checkout (pyproject.toml); else the default."""
    value = env.get("BATCH_TRANSCRIBE_HOME")
    if value:
        return Path(value).expanduser()
    if (script_dir / "pyproject.toml").exists():
        return script_dir
    return DEFAULT_HOME


class FileFailed(Exception):
    """An expected failure: the message is the reason shown in the tally."""


class RunPlan(NamedTuple):
    """Where this run reads, writes and which preset it uses."""

    input: Path
    explicit: bool
    output: Path
    name: str | None
    fast: bool
    model: str


def plan_run(args: argparse.Namespace, home: Path) -> RunPlan:
    """Turn the flags into the run's folders and preset; bad combinations raise ValueError with the user-facing message."""
    explicit = args.input is not None
    input_dir = Path(args.input).resolve() if explicit else home / "todo"
    output_dir = Path(args.output).resolve() if args.output is not None else home / "finished"
    model = args.model or ("base.en" if args.fast else "medium")
    if explicit and not input_dir.exists():
        raise ValueError(f"input not found: {input_dir}")
    if args.name and not (explicit and input_dir.is_file()):
        raise ValueError("--name needs a single input file")
    if args.fast and args.speakers:
        raise ValueError("--speakers cannot be used with --fast")
    return RunPlan(input_dir, explicit, output_dir, args.name, args.fast, model)


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for piece in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(piece)
    return digest.hexdigest()


def build_json(source: dict, asr: dict, speakers: dict, segments: list[dict], created_utc: str) -> str:
    """One JSON object; a top-level key per line, nested objects compact; one segment per line; UTF-8, no ASCII escaping."""
    def compact(obj):
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

    cleaned = []
    for seg in segments:
        start, end = round(seg["start"], 2), round(seg["end"], 2)
        if end < start:
            end = start
        cleaned.append({"start": start, "end": end, "speaker": seg.get("speaker"),
                        "text": seg["text"].strip().replace("\n", " ")})
    lines = [
        "{",
        '"schema_version": 1,',
        f'"tool_version": {json.dumps(TOOL_VERSION)},',
        f'"created_utc": {json.dumps(created_utc)},',
        f'"source": {compact(source)},',
        f'"asr": {compact(asr)},',
        f'"speakers": {compact(speakers)},',
        '"segments": [',
    ]
    for i, seg in enumerate(cleaned):
        lines.append(compact(seg) + ("," if i < len(cleaned) - 1 else ""))
    lines.append("]")
    lines.append("}")
    return "\n".join(lines) + "\n"


class StopRequest:
    """First interrupt: finish the current file, then stop. Second interrupt: stop now."""

    def __init__(self):
        self.requested = False

    def handle(self, signum, frame):
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        # os.write, not print: a signal landing while log() is printing would make print raise a reentrant-call error.
        os.write(1, b"will stop after the current file; press Ctrl-C again to stop now\n")


def fmt_ts(seconds):
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def assign_speakers(segments, turns):
    if not turns:
        return ["Speaker 1"] * len(segments)
    raw = []
    for seg in segments:
        overlap = {}
        for start, end, label in turns:
            inter = min(seg["end"], end) - max(seg["start"], start)
            if inter > 0:
                overlap[label] = overlap.get(label, 0) + inter
        if overlap:
            raw.append(max(overlap, key=overlap.get))
            continue
        mid = (seg["start"] + seg["end"]) / 2
        raw.append(min(turns, key=lambda t: max(t[0] - mid, mid - t[1], 0))[2])
    names = {}
    for label in raw:
        names.setdefault(label, f"Speaker {len(names) + 1}")
    return [names[label] for label in raw]


def merge_blocks(segments, speakers):
    blocks = []
    for seg, speaker in zip(segments, speakers):
        if blocks and blocks[-1][1] == speaker and seg["end"] - blocks[-1][0] <= BLOCK_SECONDS:
            start, spk, text = blocks[-1]
            blocks[-1] = (start, spk, f"{text} {seg['text']}")
        else:
            blocks.append((seg["start"], speaker, seg["text"]))
    return blocks


def space_needed(duration_s, audio_bytes):
    return int(duration_s * 16000 * 2 * 1.1), audio_bytes + 10 * 1024 * 1024


def build_transcript(filename, size, model, language, blocks, hint, engine=ENGINE_NAME):
    speakers = len({b[1] for b in blocks if b[1] is not None})
    lines = [
        f"# Transcript — {filename}\n",
        f"*Source: {filename}, {size} bytes · Transcribed {dt.date.today()} · faster-whisper {model} · "
        f"language {language} · {speakers} speakers · speaker engine {engine} · "
        f"hint {hint if hint else 'none'}*\n",
    ]
    if not blocks:
        lines.append("*(no speech detected)*\n")
    for start, speaker, text in blocks:
        if speaker is None:
            lines.append(f"**[{fmt_ts(start)}]** {text}\n")
        else:
            lines.append(f"**[{fmt_ts(start)}] {speaker}:** {text}\n")
    return "\n".join(lines)


def discover_files(todo_dir, now, size_before, size_after):
    ready, skipped = [], []
    for path in sorted(todo_dir.iterdir(), key=lambda p: p.name):
        if path.name.startswith("."):
            skipped.append((path, "hidden"))
        elif path.is_symlink():
            skipped.append((path, "symlink"))
        elif not path.is_file() or path.suffix.lower() not in AUDIO_EXTENSIONS:
            skipped.append((path, "ignored"))
        else:
            try:
                age = now - path.stat().st_mtime
            except FileNotFoundError:
                skipped.append((path, "disappeared"))
                continue
            # A modification time in the future (a clock jump) is no reason to wait: the size check still guards a copy in progress.
            if 0 <= age < READY_AGE_SECONDS:
                skipped.append((path, "not ready: modified under 60 s ago"))
            elif size_before.get(path) != size_after.get(path):
                skipped.append((path, "not ready: size changed"))
            else:
                ready.append(path)
    return ready, skipped


def file_sizes(todo_dir):
    sizes = {}
    for path in todo_dir.iterdir():
        try:
            if path.is_file() and not path.is_symlink():
                sizes[path] = path.stat().st_size
        except FileNotFoundError:
            continue
    return sizes


def check_names(finished_dir, filename, size, explicit=False, stem=None):
    stem = stem or Path(filename).stem
    transcript = f"{stem}.md"
    if len(f"{transcript}.tmp".encode()) > 255:
        return "refuse", f"name too long: {filename} (the transcript name would pass 255 bytes)"
    where = "the output folder" if explicit else "finished/"
    existing = {p.name.casefold(): p.name for p in finished_dir.iterdir()}
    if not explicit:
        # In explicit mode the audio is not in the output folder, so no audio-name clash is possible.
        audio_hit = existing.get(filename.casefold())
        if audio_hit:
            return "refuse", f"refused: {audio_hit} already in finished/ (clashes with {filename})"
    transcript_hit = existing.get(transcript.casefold())
    if transcript_hit:
        clash = f"refused: {transcript_hit} already in {where} (clashes with {filename})"
        transcript_path = finished_dir / transcript_hit
        try:
            # An empty transcript is what a power loss leaves between create and flush; it holds nothing to protect.
            if transcript_path.is_file() and transcript_path.stat().st_size == 0:
                return "ok", ""
            head = transcript_path.read_text(encoding="utf-8", errors="replace").splitlines()[:5]
        except OSError:
            return "refuse", clash
        if any(line.startswith(f"*Source: {filename}, {size} bytes") for line in head):
            return ("done", "") if explicit else ("recover", "")
        return "refuse", clash
    return "ok", ""


def commit_file(todo_path, finished_dir, transcript_text, json_text=None, move_audio=True, stem=None):
    stem = stem or todo_path.stem
    # Commit order: json first, then the md (the marker of a complete pair), then the audio move.
    (finished_dir / f"{stem}.md.tmp").unlink(missing_ok=True)
    (finished_dir / f"{stem}.json.tmp").unlink(missing_ok=True)
    if json_text is not None:
        tmp = finished_dir / f"{stem}.json.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json_text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, finished_dir / f"{stem}.json")
    if transcript_text is not None:
        tmp = finished_dir / f"{stem}.md.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(transcript_text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, finished_dir / f"{stem}.md")
    if move_audio:
        os.replace(todo_path, finished_dir / todo_path.name)


def log(message):
    line = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
    print(line, flush=True)
    if _log_file is not None:
        with _log_file.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def parse_probe(data):
    """Return (has_audio_stream, duration in seconds or None) from ffprobe JSON; a duration of zero is reported as 0.0."""
    streams = data.get("streams") or []
    candidates = [(data.get("format") or {}).get("duration")] + [s.get("duration") for s in streams]
    saw_zero = False
    for value in candidates:
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            continue
        if seconds > 0:
            return bool(streams), seconds
        saw_zero = True
    return bool(streams), (0.0 if saw_zero else None)


def hotword_info(text: str, count_tokens, limit: int, entries: int) -> dict:
    return {"entries": entries, "tokens": count_tokens(" " + text), "limit": limit,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


def load_hotwords(path: Path) -> tuple[str, int]:
    """One entry per line, blank lines and # comments skipped; joined with single spaces."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        raise ValueError(f"hotwords file not found: {path}") from None
    entries = [line.strip() for line in lines]
    entries = [e for e in entries if e and not e.startswith("#")]
    return " ".join(entries), len(entries)


def probe_audio(path):
    # New session: a terminal Ctrl-C goes to the whole foreground group and must not kill the child.
    try:
        p = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
             "format=duration:stream=codec_type,duration", "-of", "json", str(path)],
            capture_output=True, text=True, start_new_session=True)
    except FileNotFoundError:
        raise FileFailed("ffprobe not found - install ffmpeg") from None
    if p.returncode != 0:
        detail = (p.stderr.strip().splitlines() or [f"exit code {p.returncode}"])[0]
        raise FileFailed(f"cannot read file: {detail}")
    try:
        data = json.loads(p.stdout)
    except json.JSONDecodeError as e:
        raise FileFailed(f"cannot read file: ffprobe output was not JSON ({e})") from e
    has_stream, duration = parse_probe(data)
    if not has_stream or duration == 0.0:
        raise FileFailed("no audio found")
    return duration


def check_space(duration, audio_bytes, tmp_dir, output_dir):
    need_tmp, need_finished = space_needed(duration or 0, audio_bytes)
    checks = [("finished/", output_dir, need_finished)]
    if duration:  # some live recordings carry no length; the temp-space check is skipped for them
        checks.insert(0, ("temp folder", tmp_dir, need_tmp))
    for where, folder, need in checks:
        have = shutil.disk_usage(folder).free
        if have < need:
            raise FileFailed(f"not enough disk space in {where}: need {need // 2**20} MB, have {have // 2**20} MB")


def convert_to_wav(src, wav):
    # New session and no stdin, for the same reason as in probe_audio.
    try:
        p = subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(src), "-ac", "1", "-ar", "16000", str(wav)],
            capture_output=True, text=True, start_new_session=True)
    except FileNotFoundError:
        raise FileFailed("ffmpeg not found - install ffmpeg") from None
    if p.returncode != 0:
        detail = (p.stderr.strip().splitlines() or [f"exit code {p.returncode}"])[0]
        raise FileFailed(f"ffmpeg failed: {detail}")


def open_model(model_class, name, threads, root):
    # The cache is tried alone first: a cached model must load without any network call,
    # because a stalled connection to the hub made the loader hang for over ten minutes.
    options = dict(device="cpu", compute_type="int8", cpu_threads=threads, download_root=str(root))
    try:
        return model_class(name, local_files_only=True, **options)
    except OSError as e:
        log(f"model {name} is not in the cache ({e}); downloading it, this can take minutes")
        return model_class(name, **options)


def load_model(name):
    if name not in _models:
        from faster_whisper import WhisperModel
        log(f"loading model {name} (the first run downloads it and can take minutes)")
        threads = max(1, (os.cpu_count() or 2) * 2 // 3)
        _models[name] = open_model(WhisperModel, name, threads, MODEL_CACHE)
    return _models[name]


def transcribe_audio(wav, args, label, duration, hotwords=None):
    model = load_model(args.model)
    language = None if args.language == "auto" else args.language
    segments, info = model.transcribe(str(wav), beam_size=5, language=language, vad_filter=True, hotwords=hotwords)
    out, last = [], 0.0
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        out.append({"start": seg.start, "end": seg.end, "text": text})
        if seg.end - last >= PROGRESS_SECONDS:
            total = fmt_ts(duration) if duration else "?"
            log(f"{label} · transcribing {fmt_ts(seg.end)} / {total}")
            last = seg.end
    return out, info.language


def read_wav(path):
    import numpy as np
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return data.astype(np.float32) / 32768.0, rate


def open_pipeline(pipeline_class, hub_constants, name, cache_dir):
    # Cache first, for the same reason as open_model.
    was_offline = hub_constants.HF_HUB_OFFLINE
    hub_constants.HF_HUB_OFFLINE = True
    try:
        return pipeline_class.from_pretrained(name, cache_dir=str(cache_dir))
    except OSError as e:
        log(f"speaker model {name} is not in the cache ({e}); downloading it, this can take minutes")
    finally:
        hub_constants.HF_HUB_OFFLINE = was_offline
    try:
        pipeline = pipeline_class.from_pretrained(name, cache_dir=str(cache_dir))
    except Exception as e:
        raise FileFailed(f"speaker model not available: {type(e).__name__}: {str(e)[:100]}. {ACCESS_HELP}") from e
    if pipeline is None:
        raise FileFailed(f"speaker model not available (no access?). {ACCESS_HELP}")
    return pipeline


def get_pipeline():
    import huggingface_hub.constants as hub_constants
    from pyannote.audio import Pipeline
    if "pipeline" not in _models:
        log(f"loading speaker model {PIPELINE_NAME}")
        _models["pipeline"] = open_pipeline(Pipeline, hub_constants, PIPELINE_NAME, PYANNOTE_CACHE)
    return _models["pipeline"]


def diarize(wav_path, num_speakers):
    import torch
    pipeline = get_pipeline()
    samples, rate = read_wav(wav_path)
    # The waveform is passed in memory because torchcodec, which pyannote uses to read files, does not load here.
    audio = {"waveform": torch.from_numpy(samples).unsqueeze(0), "sample_rate": rate}
    output = pipeline(audio, num_speakers=num_speakers) if num_speakers else pipeline(audio)
    annotation = getattr(output, "speaker_diarization", output)
    return [(seg.start, seg.end, label) for seg, _, label in annotation.itertracks(yield_label=True)]


def process_file(path, index, total, args, plan):
    label = f"file {index}/{total}"
    size = path.stat().st_size
    kind, message = check_names(plan.output, path.name, size, explicit=plan.explicit, stem=plan.name)
    if kind == "refuse":
        raise FileFailed(message)
    if kind == "recover":
        commit_file(path, plan.output, None, move_audio=not plan.explicit)
        log(f"{label} · {path.name} recovered")
        return "recovered", ""
    if kind == "done":
        log(f"{label} · {path.name} already done")
        return "skipped", "already done"
    duration = probe_audio(path)
    with tempfile.TemporaryDirectory(prefix="batch-transcribe-") as tmp:
        check_space(duration, size, tmp, plan.output)
        wav = Path(tmp) / "audio.wav"
        t0 = time.time()
        log(f"{label} · {path.name} · converting")
        convert_to_wav(path, wav)
        log(f"{label} · converting done in {time.time() - t0:.0f} s")
        t0 = time.time()
        log(f"{label} · transcribing started")
        segments, language = transcribe_audio(wav, args, label, duration,
                                              hotwords=getattr(args, "hotwords_text", None))
        log(f"{label} · transcribing done in {time.time() - t0:.0f} s")
        if plan.fast:
            # The speaker model is never imported and never called on the fast preset.
            speakers = [None] * len(segments)
        else:
            t0 = time.time()
            log(f"{label} · speaker stage started")
            turns = diarize(wav, args.speakers)
            log(f"{label} · speaker stage done in {time.time() - t0:.0f} s")
            speakers = assign_speakers(segments, turns)
    engine = "none" if plan.fast else ENGINE_NAME
    text = build_transcript(path.name, size, args.model, language,
                            merge_blocks(segments, speakers), args.speakers, engine=engine)
    created = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    source = {"name": path.name, "bytes": size,
              "duration_s": round(duration, 3) if duration is not None else None,
              "sha256": sha256_file(path)}
    asr = {"engine": "faster-whisper", "model": args.model, "language": language,
           "vad": True, "beam_size": 5, "hotwords": getattr(args, "hotwords_info", None)}
    speakers_block = {"engine": engine, "hint": args.speakers,
                      "found": len({s for s in speakers if s is not None})}
    json_segments = [{"start": s["start"], "end": s["end"], "speaker": spk, "text": s["text"]}
                     for s, spk in zip(segments, speakers)]
    json_text = build_json(source, asr, speakers_block, json_segments, created)
    commit_file(path, plan.output, text, json_text=json_text,
                move_audio=not plan.explicit, stem=plan.name)
    log(f"{label} · {path.name} done")
    return "done", ""


def sweep_stale_tmp(root, max_age_seconds=48 * 3600, now=None):
    """Remove temp folders of this tool left by a run that was killed; only folders older than two days, so a long live run is safe."""
    now = time.time() if now is None else now
    removed = 0
    for p in Path(root).glob("batch-transcribe-*"):
        try:
            if p.is_dir() and not p.is_symlink() and now - p.stat().st_mtime > max_age_seconds:
                shutil.rmtree(p, ignore_errors=True)
                removed += 1
        except FileNotFoundError:
            continue
    return removed


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


def main(argv=None):
    global _log_file
    ap = argparse.ArgumentParser(
        prog="batch-transcribe",
        description="Transcribe audio into speaker-labelled Markdown transcripts and a JSON data file.\n"
                    "\n"
                    "examples:\n"
                    "  batch-transcribe                        # queue mode: todo/ to finished/\n"
                    "  batch-transcribe --input day1.mp3 --output results --name day1    # explicit file\n"
                    "  batch-transcribe --input clips/ --fast  # quick preset: base.en, no speakers\n"
                    "\n"
                    "exit codes:\n"
                    "  0    all done, or nothing to do\n"
                    "  1    a file failed, or a setup error\n"
                    "  2    another run is active, or bad arguments (missing input, --fast with --speakers)\n"
                    "  130  stopped at once (second Ctrl-C)",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="faster-whisper model (default: medium, or base.en with --fast)")
    ap.add_argument("--language", default="en", help="language code, or auto to detect (default: en)")
    ap.add_argument("--speakers", type=positive_int, default=None,
                    help="exact number of speakers; omit to let the engine estimate")
    ap.add_argument("--input", default=None, help="input file or folder (default: the home folder's todo/)")
    ap.add_argument("--output", default=None, help="output folder (default: the home folder's finished/)")
    ap.add_argument("--name", default=None, help="result file stem; only with a single input file")
    ap.add_argument("--fast", action="store_true", help="quick preset: base.en model, no speaker labels")
    ap.add_argument("--hotwords", default=None, metavar="FILE",
                    help="file of favoured words, one per line (# comments and blank lines ignored)")
    ap.add_argument("--version", action="version", version=f"batch-transcribe {TOOL_VERSION}")
    args = ap.parse_args(argv)

    home = resolve_home(os.environ, Path(__file__).resolve().parent)
    try:
        plan = plan_run(args, home)
    except ValueError as e:
        print(e)
        return 2
    args.model = plan.model
    args.hotwords_text = None
    args.hotwords_info = None
    if args.hotwords is not None:
        try:
            args.hotwords_text, hotword_entries = load_hotwords(Path(args.hotwords))
        except ValueError as e:
            print(e)
            return 2
    todo_dir, finished_dir = plan.input, plan.output
    logs_dir = home / "logs"
    if not plan.explicit:
        todo_dir.mkdir(parents=True, exist_ok=True)
    finished_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    lock_path = finished_dir / ".batch-transcribe.lock"
    try:
        probe = finished_dir / ".probe"
        probe.write_text("")
        probe.unlink()
    except OSError as e:
        print(f"{finished_dir}/ is not writable: {e}")
        return 1
    lock = open(lock_path, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another run is active")
        return 2
    _log_file = logs_dir / f"run-{dt.datetime.now():%Y%m%d-%H%M%S}.log"
    log(f"pid {os.getpid()}")
    log(f"home {home}")
    stop = StopRequest()
    signal.signal(signal.SIGINT, stop.handle)
    signal.signal(signal.SIGTERM, stop.handle)

    current_stem = None
    results = []
    try:
        swept = sweep_stale_tmp(tempfile.gettempdir())
        if swept:
            log(f"removed {swept} stale temporary folder(s) left by an earlier run")
        if plan.explicit and plan.input.is_file():
            # A single named file is ready by declaration; no readiness checks.
            ready, skipped = [plan.input], []
        else:
            before = file_sizes(todo_dir)
            if any(p.suffix.lower() in AUDIO_EXTENSIONS for p in before):
                time.sleep(SIZE_GAP_SECONDS)
            ready, skipped = discover_files(todo_dir, time.time(), before, file_sizes(todo_dir))
        results = [(p.name, "skipped", reason) for p, reason in skipped]
        if ready and args.hotwords_text is not None:
            # The engine's own tokenizer counts; the hint is cut to half the context minus one.
            model = load_model(plan.model)
            count_tokens = lambda t: len(model.hf_tokenizer.encode(t, add_special_tokens=False).ids)
            limit = model.max_length // 2 - 1
            args.hotwords_info = hotword_info(args.hotwords_text, count_tokens, limit, hotword_entries)
            log(f"hotwords: {hotword_entries} entries, {args.hotwords_info['tokens']} tokens")
            if args.hotwords_info["tokens"] > limit:
                log(f"hotwords: {args.hotwords_info['tokens']} tokens; "
                    f"the engine uses only the first {limit} tokens; shorten the list")
        if not ready:
            log("nothing to do")
        elif not plan.fast:
            try:
                # Loaded before any file's hours of work, so a missing login stops the run here, once.
                get_pipeline()
            except FileFailed as e:
                log(f"cannot start: {e}")
                return 1
        for i, path in enumerate(ready, 1):
            if stop.requested:
                left = ready[i - 1:]
                results.extend((p.name, "skipped", "not reached: run stopped") for p in left)
                where = "after the current file" if i > 1 else "before the first file"
                log(f"stopped {where}; {len(left)} file(s) stay in {todo_dir.name}/, run again to continue")
                break
            current_stem = plan.name or path.stem
            try:
                outcome, reason = process_file(path, i, len(ready), args, plan)
                results.append((path.name, outcome, reason))
            except FileFailed as e:
                log(f"file {i}/{len(ready)} · {path.name} failed: {e}")
                results.append((path.name, "failed", str(e)))
            except Exception as e:
                detail = f"{type(e).__name__}: {e}"
                log(f"file {i}/{len(ready)} · {path.name} failed: {detail}")
                with _log_file.open("a", encoding="utf-8") as f:
                    f.write(traceback.format_exc())
                results.append((path.name, "failed", detail))
    except KeyboardInterrupt:
        if current_stem:
            (finished_dir / f"{current_stem}.md.tmp").unlink(missing_ok=True)
            (finished_dir / f"{current_stem}.json.tmp").unlink(missing_ok=True)
        print("stopped; unfinished file stays in todo/, run again to continue")
        return 130

    done = sum(1 for _, o, _ in results if o in ("done", "recovered"))
    failed = sum(1 for _, o, _ in results if o == "failed")
    skipped_count = sum(1 for _, o, _ in results if o == "skipped")
    log(f"done: {done}")
    log(f"failed: {failed}")
    log(f"skipped: {skipped_count}")
    for name, outcome, reason in results:
        log(f"  {name}: {outcome}" + (f" - {reason}" if reason else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
