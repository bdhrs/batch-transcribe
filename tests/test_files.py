import os

import pytest

import transcribe

NOW = 1_000_000.0
OLD = NOW - 3600


def make_audio(folder, name, size=100, mtime=OLD):
    path = folder / name
    path.write_bytes(b"x" * size)
    os.utime(path, (mtime, mtime))
    return path


def discover(folder, grown=()):
    before = transcribe.file_sizes(folder)
    after = dict(before)
    for path in grown:
        after[path] = before[path] + 1
    return transcribe.discover_files(folder, NOW, before, after)


def test_discover_accepts_audio_in_any_case_and_sorts_by_name(tmp_path):
    b = make_audio(tmp_path, "b.MP3")
    a = make_audio(tmp_path, "a.wav")
    ready, skipped = discover(tmp_path)
    assert ready == [a, b] and skipped == []


def test_discover_skips_with_a_reason(tmp_path):
    make_audio(tmp_path, "notes.txt")
    make_audio(tmp_path, "talk.mp3.part")
    make_audio(tmp_path, ".hidden.mp3")
    target = make_audio(tmp_path, "real.mp3")
    (tmp_path / "link.mp3").symlink_to(target)
    (tmp_path / "folder.mp3").mkdir()
    ready, skipped = discover(tmp_path)
    reasons = {p.name: r for p, r in skipped}
    assert ready == [target]
    assert reasons == {
        "notes.txt": "ignored",
        "talk.mp3.part": "ignored",
        ".hidden.mp3": "hidden",
        "link.mp3": "symlink",
        "folder.mp3": "ignored",
    }


def test_discover_skips_a_file_modified_under_a_minute_ago(tmp_path):
    fresh = make_audio(tmp_path, "fresh.mp3", mtime=NOW - 30)
    ready, skipped = discover(tmp_path)
    assert ready == [] and skipped == [(fresh, "not ready: modified under 60 s ago")]


def test_discover_skips_a_file_whose_size_changed(tmp_path):
    growing = make_audio(tmp_path, "growing.mp3")
    ready, skipped = discover(tmp_path, grown=[growing])
    assert ready == [] and skipped == [(growing, "not ready: size changed")]


def finished_with(folder, names):
    for name in names:
        (folder / name).write_text("")


def test_check_names_ok_when_finished_is_empty(tmp_path):
    assert transcribe.check_names(tmp_path, "talk.mp3", 100) == ("ok", "")


def test_check_names_refuses_a_second_file_with_the_same_stem(tmp_path):
    (tmp_path / "talk.m4a").write_text("")
    (tmp_path / "talk.md").write_text(transcribe.build_transcript("talk.m4a", 100, "m", "en", [], None))
    kind, message = transcribe.check_names(tmp_path, "talk.mp3", 100)
    assert kind == "refuse"
    assert message == "refused: talk.md already in finished/ (clashes with talk.mp3)"


def test_check_names_refuses_an_existing_audio_name_ignoring_case(tmp_path):
    finished_with(tmp_path, ["talk.mp3"])
    kind, message = transcribe.check_names(tmp_path, "Talk.mp3", 100)
    assert kind == "refuse"
    assert message == "refused: talk.mp3 already in finished/ (clashes with Talk.mp3)"


def test_check_names_refuses_a_name_that_is_too_long(tmp_path):
    name = "a" * 250 + ".mp3"
    kind, message = transcribe.check_names(tmp_path, name, 100)
    assert kind == "refuse" and message.startswith("name too long")


def test_check_names_recognises_a_crash_between_rename_and_move(tmp_path):
    (tmp_path / "talk.md").write_text(transcribe.build_transcript("talk.mp3", 100, "m", "en", [], None))
    assert transcribe.check_names(tmp_path, "talk.mp3", 100) == ("recover", "")


def test_check_names_refuses_a_leftover_transcript_of_another_size(tmp_path):
    (tmp_path / "talk.md").write_text(transcribe.build_transcript("talk.mp3", 100, "m", "en", [], None))
    kind, message = transcribe.check_names(tmp_path, "talk.mp3", 101)
    assert kind == "refuse"
    assert message == "refused: talk.md already in finished/ (clashes with talk.mp3)"


def setup_commit(tmp_path):
    todo, finished = tmp_path / "todo", tmp_path / "finished"
    todo.mkdir()
    finished.mkdir()
    return make_audio(todo, "talk.mp3"), finished


def test_commit_file_writes_the_transcript_and_moves_the_audio(tmp_path):
    audio, finished = setup_commit(tmp_path)
    transcribe.commit_file(audio, finished, "hello")
    assert (finished / "talk.md").read_text() == "hello"
    assert (finished / "talk.mp3").exists() and not audio.exists()
    assert not (finished / "talk.md.tmp").exists()


def test_commit_file_removes_a_stale_tmp_file(tmp_path):
    audio, finished = setup_commit(tmp_path)
    (finished / "talk.md.tmp").write_text("half written")
    transcribe.commit_file(audio, finished, "hello")
    assert not (finished / "talk.md.tmp").exists()
    assert (finished / "talk.md").read_text() == "hello"


def test_commit_file_without_text_only_moves_the_audio(tmp_path):
    audio, finished = setup_commit(tmp_path)
    (finished / "talk.md").write_text("earlier transcript")
    transcribe.commit_file(audio, finished, None)
    assert (finished / "talk.md").read_text() == "earlier transcript"
    assert (finished / "talk.mp3").exists() and not audio.exists()


def test_commit_file_keeps_the_transcript_when_the_audio_move_fails(tmp_path):
    audio, finished = setup_commit(tmp_path)
    (finished / "talk.mp3").mkdir()  # a folder in the way makes the move raise OSError
    with pytest.raises(OSError):
        transcribe.commit_file(audio, finished, "hello")
    assert (finished / "talk.md").read_text() == "hello"
    assert audio.exists()
