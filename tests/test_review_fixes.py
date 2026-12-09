import errno
import os
import subprocess
import time
from types import SimpleNamespace

import pytest

import transcribe


def test_parse_probe_uses_the_container_duration():
    assert transcribe.parse_probe({"format": {"duration": "12.5"}, "streams": [{}]}) == (True, 12.5)


def test_parse_probe_falls_back_to_the_stream_duration():
    # A recording from a live recorder (mkv, webm) can have an empty container length.
    assert transcribe.parse_probe({"format": {}, "streams": [{"duration": "3.0"}]}) == (True, 3.0)


def test_parse_probe_reports_an_unknown_duration_as_none():
    assert transcribe.parse_probe({"format": {}, "streams": [{}]}) == (True, None)


def test_parse_probe_reports_zero_length_and_no_stream():
    assert transcribe.parse_probe({"format": {"duration": "0"}, "streams": [{}]}) == (True, 0.0)
    assert transcribe.parse_probe({"format": {"duration": "5"}, "streams": []}) == (False, 5.0)


class Done:
    returncode = 0
    stderr = ""
    stdout = '{"format": {}, "streams": [{"codec_type": "audio"}]}'


def test_probe_accepts_a_file_with_no_length(monkeypatch, tmp_path):
    monkeypatch.setattr(transcribe.subprocess, "run", lambda *a, **k: Done())
    assert transcribe.probe_audio(tmp_path / "x.mkv") is None


def test_ffmpeg_runs_in_its_own_session_without_stdin(monkeypatch, tmp_path):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"], seen["kwargs"] = cmd, kwargs
        return Done()

    monkeypatch.setattr(transcribe.subprocess, "run", fake_run)
    transcribe.convert_to_wav(tmp_path / "a.mp3", tmp_path / "a.wav")
    assert "-nostdin" in seen["cmd"] and seen["kwargs"]["start_new_session"] is True


def test_ffprobe_runs_in_its_own_session(monkeypatch, tmp_path):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["kwargs"] = kwargs
        return Done()

    monkeypatch.setattr(transcribe.subprocess, "run", fake_run)
    transcribe.probe_audio(tmp_path / "a.mp3")
    assert seen["kwargs"]["start_new_session"] is True


def test_missing_ffmpeg_gives_a_clear_failure(monkeypatch, tmp_path):
    def missing(*a, **k):
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr(transcribe.subprocess, "run", missing)
    with pytest.raises(transcribe.FileFailed, match="ffmpeg not found"):
        transcribe.convert_to_wav(tmp_path / "a.mp3", tmp_path / "a.wav")
    with pytest.raises(transcribe.FileFailed, match="ffprobe not found"):
        transcribe.probe_audio(tmp_path / "a.mp3")


def test_killed_ffmpeg_with_no_message_still_gives_a_reason(monkeypatch, tmp_path):
    class Killed:
        returncode = 255
        stderr = ""

    monkeypatch.setattr(transcribe.subprocess, "run", lambda *a, **k: Killed())
    with pytest.raises(transcribe.FileFailed, match="ffmpeg failed: exit code 255"):
        transcribe.convert_to_wav(tmp_path / "a.mp3", tmp_path / "a.wav")


def test_unreadable_file_message_is_not_no_audio(monkeypatch, tmp_path):
    class Bad:
        returncode = 1
        stderr = "Invalid data found when processing input"
        stdout = ""

    monkeypatch.setattr(transcribe.subprocess, "run", lambda *a, **k: Bad())
    with pytest.raises(transcribe.FileFailed, match="cannot read file: Invalid data"):
        transcribe.probe_audio(tmp_path / "a.mp3")


def test_check_space_skips_the_temp_check_for_an_unknown_length(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(transcribe.shutil, "disk_usage", lambda folder: seen.append(folder) or SimpleNamespace(free=10**12))
    transcribe.check_space(None, 100, "/definitely/not/used", tmp_path)
    assert seen == [tmp_path]


def test_commit_file_flushes_the_transcript_to_disk_before_the_rename(monkeypatch, tmp_path):
    todo, finished = tmp_path / "todo", tmp_path / "finished"
    todo.mkdir()
    finished.mkdir()
    audio = todo / "a.wav"
    audio.write_bytes(b"x")
    synced = []
    real_fsync = os.fsync
    monkeypatch.setattr(transcribe.os, "fsync", lambda fd: synced.append(fd) or real_fsync(fd))
    transcribe.commit_file(audio, finished, "text")
    assert len(synced) == 1


def test_an_empty_transcript_left_by_a_crash_does_not_block_the_file(tmp_path):
    (tmp_path / "talk.md").write_text("")
    assert transcribe.check_names(tmp_path, "talk.mp3", 100) == ("ok", "")


def test_a_directory_in_the_way_is_refused_not_a_traceback(tmp_path):
    (tmp_path / "talk.md").mkdir()
    kind, message = transcribe.check_names(tmp_path, "talk.mp3", 100)
    assert kind == "refuse" and message == "refused: talk.md already in finished/ (clashes with talk.mp3)"


def test_a_file_dated_in_the_future_is_not_held_back_forever(tmp_path):
    path = tmp_path / "a.mp3"
    path.write_bytes(b"x")
    future = time.time() + 7200
    os.utime(path, (future, future))
    sizes = transcribe.file_sizes(tmp_path)
    ready, skipped = transcribe.discover_files(tmp_path, time.time(), sizes, sizes)
    assert ready == [path] and skipped == []


def test_a_file_removed_while_listing_is_skipped_not_fatal(tmp_path, monkeypatch):
    path = tmp_path / "a.mp3"
    path.write_bytes(b"x")
    original = type(path).stat

    def vanishing(self, *args, **kwargs):
        if self.name == "a.mp3":
            raise FileNotFoundError(errno.ENOENT, "gone", self.name)
        return original(self, *args, **kwargs)

    # The file is still listed and still looks like a file, then vanishes before its age is read.
    monkeypatch.setattr(type(path), "is_file", lambda self: True)
    monkeypatch.setattr(type(path), "stat", vanishing)
    ready, skipped = transcribe.discover_files(tmp_path, time.time(), {}, {})
    assert ready == [] and skipped == [(path, "disappeared")]


def test_a_block_may_run_exactly_thirty_seconds_but_not_more():
    first = {"start": 0.0, "end": 10.0, "text": "a"}
    same_30 = {"start": 10.0, "end": 30.0, "text": "b"}
    over_30 = {"start": 10.0, "end": 30.01, "text": "b"}
    assert len(transcribe.merge_blocks([first, same_30], ["Speaker 1", "Speaker 1"])) == 1
    assert len(transcribe.merge_blocks([first, over_30], ["Speaker 1", "Speaker 1"])) == 2


def test_empty_segments_are_dropped_before_merging(monkeypatch):
    segments = [SimpleNamespace(start=0.0, end=1.0, text="  "),
                SimpleNamespace(start=1.0, end=2.0, text=" hi ")]
    model = SimpleNamespace(transcribe=lambda *a, **k: (iter(segments), SimpleNamespace(language="en")))
    monkeypatch.setattr(transcribe, "load_model", lambda name: model)
    out, language = transcribe.transcribe_audio("x.wav", SimpleNamespace(model="m", language="en"), "file 1/1", None)
    assert out == [{"start": 1.0, "end": 2.0, "text": "hi"}] and language == "en"


def test_stale_temp_folders_are_swept_but_recent_ones_are_not(tmp_path):
    old, fresh, other = tmp_path / "batch-transcribe-old", tmp_path / "batch-transcribe-new", tmp_path / "unrelated"
    for folder in (old, fresh, other):
        folder.mkdir()
    long_ago = time.time() - 3 * 24 * 3600
    os.utime(old, (long_ago, long_ago))
    assert transcribe.sweep_stale_tmp(tmp_path) == 1
    assert not old.exists() and fresh.exists() and other.exists()
