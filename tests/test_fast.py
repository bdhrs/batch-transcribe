import transcribe

from tests.test_text import SEGMENTS


def fast_transcript():
    speakers = [None] * len(SEGMENTS)
    return transcribe.build_transcript(
        "a.wav", 100, "base.en", "en", transcribe.merge_blocks(SEGMENTS, speakers), None, engine="none")


def test_fast_blocks_carry_no_label():
    text = fast_transcript()
    for line in text.splitlines():
        if line.startswith("**["):
            assert ":**" not in line


def test_fast_header_says_engine_none_and_zero_speakers():
    head = fast_transcript().splitlines()[:5]
    assert any("speaker engine none" in line for line in head)
    assert any("0 speakers" in line for line in head)
    assert any("hint none" in line for line in head)


def test_fast_still_merges_by_the_thirty_second_rule():
    segments = [
        {"start": 0.0, "end": 10.0, "text": "a"},
        {"start": 10.0, "end": 20.0, "text": "b"},
        {"start": 40.0, "end": 45.0, "text": "c"},
    ]
    blocks = transcribe.merge_blocks(segments, [None, None, None])
    assert len(blocks) == 2
    assert blocks[0] == (0.0, None, "a b")
    assert blocks[1] == (40.0, None, "c")


def test_diarize_is_never_called_on_the_fast_preset(tmp_path, monkeypatch):
    from pathlib import Path

    def must_not_run(*args, **kwargs):
        raise AssertionError("the speaker step ran on the fast preset")

    monkeypatch.setattr(transcribe, "diarize", must_not_run)
    monkeypatch.setattr(transcribe, "get_pipeline", must_not_run)
    monkeypatch.setattr(transcribe, "probe_audio", lambda path: 5.0)
    monkeypatch.setattr(transcribe, "convert_to_wav", lambda src, wav: Path(wav).write_bytes(b"w"))
    monkeypatch.setattr(transcribe, "transcribe_audio", lambda wav, args, label, duration, hotwords=None: ([{"start": 0.0, "end": 2.0, "text": "hello"}], "en"))
    monkeypatch.setattr(transcribe, "commit_file", lambda *a, **k: None)

    file = tmp_path / "a.wav"
    file.write_bytes(b"x" * 100)
    (tmp_path / "out").mkdir()
    import os
    os.utime(file, (1_000_000_000, 1_000_000_000))
    plan = transcribe.RunPlan(file, True, tmp_path / "out", None, True, "base.en")
    args = transcribe.argparse.Namespace(model="base.en", language="en", speakers=None, fast=True)
    outcome, reason = transcribe.process_file(file, 1, 1, args, plan)
    assert (outcome, reason) == ("done", "")
