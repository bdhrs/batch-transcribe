import json
import subprocess
import sys
from pathlib import Path

import pytest

import transcribe

SAMPLE = json.loads((Path(__file__).resolve().parent.parent / "tests" / "sample.json").read_text())


def build(**overrides):
    args = dict(
        source={"name": "a.wav", "bytes": 10, "duration_s": 5.0, "sha256": "ab" * 32},
        asr={"engine": "faster-whisper", "model": "medium", "language": "en", "vad": True, "beam_size": 5, "hotwords": None},
        speakers={"engine": transcribe.ENGINE_NAME, "hint": None, "found": 1},
        segments=[{"start": 0.0, "end": 1.0, "speaker": "Speaker 1", "text": "hello"}],
        created_utc="2026-11-03T00:00:00Z",
    )
    args.update(overrides)
    return transcribe.build_json(**args)


def test_types_and_rounding():
    text = build(segments=[{"start": 1.23456, "end": 9.87654, "speaker": None, "text": "hi"}])
    data = json.loads(text)
    seg = data["segments"][0]
    assert seg["start"] == 1.23 and isinstance(seg["start"], float)
    assert seg["end"] == 9.88 and isinstance(seg["end"], float)
    assert data["schema_version"] == 1 and isinstance(data["schema_version"], int)
    assert data["tool_version"] == transcribe.TOOL_VERSION
    assert data["source"]["duration_s"] == 5.0


def test_end_is_raised_to_start_after_rounding():
    text = build(segments=[{"start": 1.005, "end": 1.0049, "speaker": None, "text": "hi"}])
    seg = json.loads(text)["segments"][0]
    assert seg["end"] >= seg["start"]


def test_newlines_in_text_become_spaces():
    text = build(segments=[{"start": 0.0, "end": 1.0, "speaker": None, "text": "one\ntwo\nthree"}])
    assert json.loads(text)["segments"][0]["text"] == "one two three"


def test_non_ascii_text_is_kept():
    text = build(segments=[{"start": 0.0, "end": 1.0, "speaker": None, "text": "mettā — Sāvatthī"}])
    assert "mettā — Sāvatthī" in text
    assert "\\u" not in text


def test_empty_segment_list_is_valid():
    data = json.loads(build(segments=[]))
    assert data["segments"] == []


def test_sha256_file_matches_sha256sum(tmp_path):
    file = tmp_path / "small.bin"
    file.write_bytes(b"some arbitrary bytes for hashing")
    expected = subprocess.run(["sha256sum", str(file)], capture_output=True, text=True).stdout.split()[0]
    assert transcribe.sha256_file(file) == expected


def test_layout_rule_one_segment_per_line_and_it_parses():
    text = build(segments=[
        {"start": 0.0, "end": 1.0, "speaker": "Speaker 1", "text": "first"},
        {"start": 1.0, "end": 2.0, "speaker": "Speaker 2", "text": "second"},
    ])
    lines = text.splitlines()
    assert '"segments": [' in lines
    seg_index = lines.index('"segments": [')
    assert json.loads(lines[seg_index + 1].rstrip(","))["text"] == "first"
    assert json.loads(lines[seg_index + 2].rstrip(","))["text"] == "second"
    assert lines[seg_index + 3] == "]"
    assert json.loads(text)  # the whole file parses
    assert text.endswith("}\n")


def test_sample_fixture_follows_the_schema():
    assert SAMPLE["schema_version"] == 1
    assert len(SAMPLE["segments"]) == 14
    assert SAMPLE["source"]["name"] == "clip-60s.wav"


def commit_paths(finished_dir, stem="a"):
    return finished_dir / f"{stem}.json", finished_dir / f"{stem}.md"


def make_todo_file(tmp_path):
    todo = tmp_path / "todo"
    todo.mkdir()
    audio = todo / "a.wav"
    audio.write_bytes(b"x")
    return audio


def test_a_failing_audio_move_leaves_both_json_and_md(tmp_path, monkeypatch):
    finished = tmp_path / "finished"
    finished.mkdir()
    audio = make_todo_file(tmp_path)

    real_replace = transcribe.os.replace

    def failing_move(src, dst):
        if str(dst).endswith(".wav"):
            raise OSError("disk full")
        return real_replace(src, dst)

    monkeypatch.setattr(transcribe.os, "replace", failing_move)
    with pytest.raises(OSError):
        transcribe.commit_file(audio, finished, "md text", json_text="{}")
    assert (finished / "a.json").exists()
    assert (finished / "a.md").exists()
    assert audio.exists()


def test_a_failing_md_rename_leaves_json_and_no_md(tmp_path, monkeypatch):
    finished = tmp_path / "finished"
    finished.mkdir()
    audio = make_todo_file(tmp_path)
    real_replace = transcribe.os.replace
    calls = []

    def replace(src, dst):
        calls.append(dst)
        if str(dst).endswith(".md"):
            raise OSError("md rename failed")
        return real_replace(src, dst)

    monkeypatch.setattr(transcribe.os, "replace", replace)
    with pytest.raises(OSError):
        transcribe.commit_file(audio, finished, "md text", json_text="{}")
    assert (finished / "a.json").exists()
    assert not (finished / "a.md").exists()
    assert audio.exists()


def test_stale_json_tmp_is_removed(tmp_path):
    finished = tmp_path / "finished"
    finished.mkdir()
    audio = make_todo_file(tmp_path)
    (finished / "a.json.tmp").write_text("stale")
    (finished / "a.md.tmp").write_text("stale")
    transcribe.commit_file(audio, finished, "md text", json_text="{}")
    assert not (finished / "a.json.tmp").exists()
    assert not (finished / "a.md.tmp").exists()


def test_recovery_removes_a_stale_json_tmp_without_writing_anything(tmp_path):
    finished = tmp_path / "finished"
    finished.mkdir()
    audio = make_todo_file(tmp_path)
    (finished / "a.json.tmp").write_text("stale")
    transcribe.commit_file(audio, finished, None, move_audio=False)
    assert not (finished / "a.json.tmp").exists()
    assert not (finished / "a.json").exists()
