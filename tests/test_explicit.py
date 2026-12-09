import os
import signal
import time
from pathlib import Path

import transcribe

OLD = time.time() - 3600


def make_input(tmp_path, name="a.wav", size=100):
    folder = tmp_path / "in"
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_bytes(b"x" * size)
    os.utime(path, (OLD, OLD))
    return path


def fake_engine(monkeypatch):
    monkeypatch.setattr(transcribe, "get_pipeline", lambda: None)
    monkeypatch.setattr(transcribe, "probe_audio", lambda path: 5.0)
    monkeypatch.setattr(transcribe, "convert_to_wav", lambda src, wav: Path(wav).write_bytes(b"w"))
    monkeypatch.setattr(transcribe, "transcribe_audio", lambda wav, args, label, duration, hotwords=None: ([{"start": 0.0, "end": 2.0, "text": "hello"}], "en"))
    monkeypatch.setattr(transcribe, "diarize", lambda wav, n: [(0.0, 2.0, "A")])


def run(monkeypatch, tmp_path, argv):
    monkeypatch.setenv("BATCH_TRANSCRIBE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(transcribe, "SIZE_GAP_SECONDS", 0)
    monkeypatch.setattr(transcribe, "_log_file", None)
    (tmp_path / "tmproot").mkdir(exist_ok=True)
    monkeypatch.setattr(transcribe.tempfile, "gettempdir", lambda: str(tmp_path / "tmproot"))
    saved = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        return transcribe.main(argv)
    finally:
        for s, handler in saved.items():
            signal.signal(s, handler)


def test_explicit_file_leaves_the_audio_in_place(tmp_path, monkeypatch):
    file = make_input(tmp_path)
    out = tmp_path / "out"
    fake_engine(monkeypatch)
    assert run(monkeypatch, tmp_path, ["--input", str(file), "--output", str(out)]) == 0
    assert (out / "a.md").exists()
    assert file.exists() and not (out / "a.wav").exists()


def test_name_names_both_outputs_and_source_keeps_the_audio_name(tmp_path, monkeypatch):
    file = make_input(tmp_path)
    out = tmp_path / "out"
    fake_engine(monkeypatch)
    argv = ["--input", str(file), "--output", str(out), "--name", "first"]
    assert run(monkeypatch, tmp_path, argv) == 0
    assert (out / "first.md").exists()
    head = (out / "first.md").read_text().splitlines()[:5]
    assert any(line.startswith("*Source: a.wav, 100 bytes") for line in head)


def test_second_run_is_skipped_as_already_done(tmp_path, monkeypatch):
    file = make_input(tmp_path)
    out = tmp_path / "out"
    fake_engine(monkeypatch)
    argv = ["--input", str(file), "--output", str(out)]
    assert run(monkeypatch, tmp_path, argv) == 0
    before = (out / "a.md").read_bytes()
    assert run(monkeypatch, tmp_path, argv) == 0
    assert (out / "a.md").read_bytes() == before
    assert file.exists()


def test_a_different_source_is_refused_with_the_explicit_clash_text(tmp_path, monkeypatch):
    file = make_input(tmp_path, size=200)
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.md").write_text("# Transcript — a.wav\n\n*Source: a.wav, 999 bytes · old*\n")
    fake_engine(monkeypatch)
    assert run(monkeypatch, tmp_path, ["--input", str(file), "--output", str(out)]) == 1


def test_folder_input_still_skips_a_young_file(tmp_path, monkeypatch):
    folder = tmp_path / "in"
    folder.mkdir()
    young = folder / "young.wav"
    young.write_bytes(b"x" * 100)  # mtime is now: modified under 60 s ago
    out = tmp_path / "out"
    fake_engine(monkeypatch)
    assert run(monkeypatch, tmp_path, ["--input", str(folder), "--output", str(out)]) == 0
    assert young.exists() and not (out / "young.md").exists()


def test_two_output_folders_give_two_locks(tmp_path, monkeypatch):
    import fcntl

    file = make_input(tmp_path)
    out1, out2 = tmp_path / "out1", tmp_path / "out2"
    fake_engine(monkeypatch)
    assert run(monkeypatch, tmp_path, ["--input", str(file), "--output", str(out1)]) == 0
    assert (out1 / ".batch-transcribe.lock").exists()
    out2.mkdir()
    with open(out2 / ".batch-transcribe.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert run(monkeypatch, tmp_path, ["--input", str(file), "--output", str(out2)]) == 2


def test_interrupt_cleanup_removes_both_tmp_files(tmp_path, monkeypatch):
    file = make_input(tmp_path)
    out = tmp_path / "out"

    real_commit = transcribe.commit_file

    def crashing_commit(todo_path, finished_dir, transcript_text, json_text=None, move_audio=True, stem=None):
        stem = stem or todo_path.stem
        (finished_dir / f"{stem}.md.tmp").write_text("partial")
        (finished_dir / f"{stem}.json.tmp").write_text("partial")
        raise KeyboardInterrupt

    fake_engine(monkeypatch)
    monkeypatch.setattr(transcribe, "commit_file", crashing_commit)
    assert run(monkeypatch, tmp_path, ["--input", str(file), "--output", str(out)]) == 130
    assert not (out / "a.md.tmp").exists()
    assert not (out / "a.json.tmp").exists()
