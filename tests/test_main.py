import fcntl
import os
import signal
import time
from pathlib import Path

import pytest

import transcribe

OLD = time.time() - 3600


@pytest.fixture
def folders(tmp_path, monkeypatch):
    todo, finished, logs = tmp_path / "todo", tmp_path / "finished", tmp_path / "logs"
    tmproot = tmp_path / "tmproot"
    tmproot.mkdir()
    # main resolves the home folder from the environment; todo/, finished/ and logs/ sit inside it.
    monkeypatch.setenv("BATCH_TRANSCRIBE_HOME", str(tmp_path))
    monkeypatch.setattr(transcribe, "SIZE_GAP_SECONDS", 0)
    monkeypatch.setattr(transcribe, "_log_file", None)
    monkeypatch.setattr(transcribe.tempfile, "gettempdir", lambda: str(tmproot))
    saved = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    yield todo, finished, logs
    for s, handler in saved.items():
        signal.signal(s, handler)


def put(folder, name, size=100):
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_bytes(b"x" * size)
    os.utime(path, (OLD, OLD))
    return path


def fake_engine(monkeypatch, on_transcribe=None):
    calls = {"transcribe": 0}

    def transcribe_audio(wav, args, label, duration, hotwords=None):
        calls["transcribe"] += 1
        if on_transcribe:
            on_transcribe(calls["transcribe"])
        return [{"start": 0.0, "end": 2.0, "text": "hello"}], "en"

    monkeypatch.setattr(transcribe, "get_pipeline", lambda: None)
    monkeypatch.setattr(transcribe, "probe_audio", lambda path: 5.0)
    monkeypatch.setattr(transcribe, "convert_to_wav", lambda src, wav: Path(wav).write_bytes(b"w"))
    monkeypatch.setattr(transcribe, "transcribe_audio", transcribe_audio)
    monkeypatch.setattr(transcribe, "diarize", lambda wav, n: [(0.0, 2.0, "A")])
    return calls


def test_main_finishes_a_file_and_returns_0(folders, monkeypatch, capfd):
    todo, finished, _ = folders
    put(todo, "a.wav")
    fake_engine(monkeypatch)
    assert transcribe.main([]) == 0
    assert (finished / "a.md").exists() and (finished / "a.wav").exists() and not (todo / "a.wav").exists()
    assert "a.wav: done" in capfd.readouterr().out


def test_main_with_nothing_to_do_returns_0_without_loading_the_speaker_model(folders, monkeypatch, capfd):
    def must_not_load():
        raise AssertionError("speaker model loaded with nothing to do")

    monkeypatch.setattr(transcribe, "get_pipeline", must_not_load)
    assert transcribe.main([]) == 0
    assert "nothing to do" in capfd.readouterr().out


def test_main_returns_1_when_a_file_fails_and_leaves_it_in_todo(folders, monkeypatch):
    todo, finished, _ = folders
    put(todo, "bad.wav")
    fake_engine(monkeypatch)

    def no_audio(path):
        raise transcribe.FileFailed("no audio found")

    monkeypatch.setattr(transcribe, "probe_audio", no_audio)
    assert transcribe.main([]) == 1
    assert (todo / "bad.wav").exists() and not list(finished.glob("bad*"))


def test_main_returns_2_when_another_run_holds_the_lock(folders):
    _, finished, _ = folders
    finished.mkdir()
    with open(finished / ".batch-transcribe.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert transcribe.main([]) == 2


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
def test_main_returns_1_when_finished_is_not_writable(folders):
    _, finished, _ = folders
    finished.mkdir()
    finished.chmod(0o555)
    try:
        assert transcribe.main([]) == 1
    finally:
        finished.chmod(0o755)


def test_main_stops_before_any_work_when_the_speaker_model_is_unavailable(folders, monkeypatch):
    todo, _, _ = folders
    put(todo, "a.wav")
    calls = fake_engine(monkeypatch)

    def unavailable():
        raise transcribe.FileFailed("speaker model not available: no login")

    monkeypatch.setattr(transcribe, "get_pipeline", unavailable)
    assert transcribe.main([]) == 1
    assert calls["transcribe"] == 0 and (todo / "a.wav").exists()


def test_recovery_finishes_the_move_without_any_transcription(folders, monkeypatch, capfd):
    todo, finished, _ = folders
    put(todo, "a.wav", size=100)
    finished.mkdir()
    (finished / "a.md").write_text(transcribe.build_transcript("a.wav", 100, "m", "en", [], None))

    def must_not_run(*args, **kwargs):
        raise AssertionError("work done for a file that only needed its move")

    fake_engine(monkeypatch)
    monkeypatch.setattr(transcribe, "probe_audio", must_not_run)
    assert transcribe.main([]) == 0
    assert (finished / "a.wav").exists() and not (todo / "a.wav").exists()
    assert "a.wav: recovered" in capfd.readouterr().out


def test_first_interrupt_finishes_the_file_and_leaves_the_rest(folders, monkeypatch, capfd):
    todo, finished, _ = folders
    put(todo, "a.wav")
    put(todo, "b.wav")
    fake_engine(monkeypatch, on_transcribe=lambda n: signal.raise_signal(signal.SIGINT) if n == 1 else None)
    assert transcribe.main([]) == 0
    out = capfd.readouterr().out
    assert (finished / "a.wav").exists() and (todo / "b.wav").exists()
    assert "b.wav: skipped - not reached: run stopped" in out
    assert "stopped after the current file; 1 file(s) stay in todo/" in out


def test_second_interrupt_stops_at_once_and_keeps_the_file(folders, monkeypatch, capfd):
    todo, finished, _ = folders
    put(todo, "a.wav")

    def twice(n):
        signal.raise_signal(signal.SIGINT)
        signal.raise_signal(signal.SIGINT)

    fake_engine(monkeypatch, on_transcribe=twice)
    assert transcribe.main([]) == 130
    assert (todo / "a.wav").exists() and not list(finished.glob("a*"))
    assert "stopped; unfinished file stays in todo/" in capfd.readouterr().out


def test_interrupt_before_the_first_file_says_so(folders, monkeypatch, capfd):
    todo, _, _ = folders
    put(todo, "a.wav")
    fake_engine(monkeypatch)
    monkeypatch.setattr(transcribe, "get_pipeline", lambda: signal.raise_signal(signal.SIGINT))
    assert transcribe.main([]) == 0
    out = capfd.readouterr().out
    assert "stopped before the first file; 1 file(s) stay in todo/" in out
    assert (todo / "a.wav").exists()
