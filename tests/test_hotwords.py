import hashlib
import signal
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import transcribe

OLD = time.time() - 3600


# --- loader rules -----------------------------------------------------------

def test_loader_joins_with_single_spaces_and_counts(tmp_path):
    f = tmp_path / "words.txt"
    f.write_text("mettā\n\n  Sāvatthī  \n# a comment\nUdāna\n# another\n", encoding="utf-8")
    text, count = transcribe.load_hotwords(f)
    assert text == "mettā Sāvatthī Udāna"
    assert count == 3


def test_loader_missing_file_raises_with_the_message(tmp_path):
    with pytest.raises(ValueError, match=r"hotwords file not found: .*/nope\.txt"):
        transcribe.load_hotwords(tmp_path / "nope.txt")


def test_loader_empty_file_gives_empty_text(tmp_path):
    f = tmp_path / "empty.txt"
    f.write_text("# only a comment\n\n", encoding="utf-8")
    assert transcribe.load_hotwords(f) == ("", 0)


# --- hotword_info -----------------------------------------------------------

def fake_counter(t):
    return len(t) // 4


def test_hotword_info_fields():
    text = "mettā Sāvatthī Udāna"  # " " + text is 21 characters -> 5 tokens
    info = transcribe.hotword_info(text, fake_counter, 223, 3)
    assert info == {"entries": 3, "tokens": 5, "limit": 223,
                    "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


def test_hotword_info_counts_the_leading_space():
    assert transcribe.hotword_info("abcd", fake_counter, 10, 1)["tokens"] == 1


# --- main() with a fake model -----------------------------------------------

class FakeTokenizer:
    def encode(self, t, add_special_tokens=False):
        return SimpleNamespace(ids=[0] * (len(t) // 4))


class FakeInfo:
    language = "en"


class FakeModel:
    max_length = 448
    hf_tokenizer = FakeTokenizer()

    def __init__(self):
        self.kwargs = None

    def transcribe(self, wav, **kwargs):
        self.kwargs = kwargs
        seg = SimpleNamespace(start=0.0, end=2.0, text=" hello ")
        return iter([seg]), FakeInfo()


@pytest.fixture
def folders(tmp_path, monkeypatch):
    todo, finished, logs = tmp_path / "todo", tmp_path / "finished", tmp_path / "logs"
    tmproot = tmp_path / "tmproot"
    tmproot.mkdir()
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
    import os
    os.utime(path, (OLD, OLD))
    return path


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeModel()
    monkeypatch.setitem(transcribe._models, "base.en", model)
    monkeypatch.setitem(transcribe._models, "medium", model)
    return model


def write_words(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_main_passes_hotwords_as_the_joined_text(folders, monkeypatch, capfd, fake_model):
    todo, finished, _ = folders
    words = write_words(todo.parent / "words.txt", ["mettā", "", "# c", "Sāvatthī"])
    put(todo, "a.wav")
    monkeypatch.setattr(transcribe, "get_pipeline", lambda: None)
    monkeypatch.setattr(transcribe, "probe_audio", lambda path: 5.0)
    monkeypatch.setattr(transcribe, "convert_to_wav", lambda src, wav: Path(wav).write_bytes(b"w"))
    monkeypatch.setattr(transcribe, "diarize", lambda wav, n: [(0.0, 2.0, "A")])
    assert transcribe.main(["--hotwords", str(words)]) == 0
    assert fake_model.kwargs["hotwords"] == "mettā Sāvatthī"
    assert "hotwords: 2 entries" in capfd.readouterr().out


def test_main_without_the_flag_passes_no_hotwords(folders, monkeypatch, capfd, fake_model):
    todo, finished, _ = folders
    put(todo, "a.wav")
    monkeypatch.setattr(transcribe, "get_pipeline", lambda: None)
    monkeypatch.setattr(transcribe, "probe_audio", lambda path: 5.0)
    monkeypatch.setattr(transcribe, "convert_to_wav", lambda src, wav: Path(wav).write_bytes(b"w"))
    monkeypatch.setattr(transcribe, "diarize", lambda wav, n: [(0.0, 2.0, "A")])
    assert transcribe.main([]) == 0
    assert fake_model.kwargs["hotwords"] is None


def test_main_records_asr_hotwords_in_the_json(folders, monkeypatch, fake_model):
    import json as jsonlib
    todo, finished, _ = folders
    words = write_words(todo.parent / "words.txt", ["mettā"])
    put(todo, "a.wav")
    monkeypatch.setattr(transcribe, "get_pipeline", lambda: None)
    monkeypatch.setattr(transcribe, "probe_audio", lambda path: 5.0)
    monkeypatch.setattr(transcribe, "convert_to_wav", lambda src, wav: Path(wav).write_bytes(b"w"))
    monkeypatch.setattr(transcribe, "diarize", lambda wav, n: [(0.0, 2.0, "A")])
    assert transcribe.main(["--hotwords", str(words)]) == 0
    data = jsonlib.loads((finished / "a.json").read_text(encoding="utf-8"))
    assert data["asr"]["hotwords"]["entries"] == 1
    assert data["asr"]["hotwords"]["tokens"] == len(" mettā") // 4
    assert data["asr"]["hotwords"]["limit"] == 223
    assert data["asr"]["hotwords"]["sha256"] == hashlib.sha256("mettā".encode("utf-8")).hexdigest()


def test_main_without_the_flag_records_null_hotwords(folders, monkeypatch, fake_model):
    import json as jsonlib
    todo, finished, _ = folders
    put(todo, "a.wav")
    monkeypatch.setattr(transcribe, "get_pipeline", lambda: None)
    monkeypatch.setattr(transcribe, "probe_audio", lambda path: 5.0)
    monkeypatch.setattr(transcribe, "convert_to_wav", lambda src, wav: Path(wav).write_bytes(b"w"))
    monkeypatch.setattr(transcribe, "diarize", lambda wav, n: [(0.0, 2.0, "A")])
    assert transcribe.main([]) == 0
    data = jsonlib.loads((finished / "a.json").read_text(encoding="utf-8"))
    assert data["asr"]["hotwords"] is None


def test_main_warns_over_the_token_limit(folders, monkeypatch, capfd, fake_model):
    todo, finished, _ = folders
    long_word = "ā" * 1200  # " " + word is 1201 characters -> 300 tokens, over 223
    words = write_words(todo.parent / "words.txt", [long_word])
    put(todo, "a.wav")
    monkeypatch.setattr(transcribe, "get_pipeline", lambda: None)
    monkeypatch.setattr(transcribe, "probe_audio", lambda path: 5.0)
    monkeypatch.setattr(transcribe, "convert_to_wav", lambda src, wav: Path(wav).write_bytes(b"w"))
    monkeypatch.setattr(transcribe, "diarize", lambda wav, n: [(0.0, 2.0, "A")])
    assert transcribe.main(["--hotwords", str(words)]) == 0
    out = capfd.readouterr().out
    assert "hotwords: 1 entries, 300 tokens" in out
    assert "hotwords: 300 tokens; the engine uses only the first 223 tokens; shorten the list" in out


def test_main_missing_hotwords_file_returns_2(folders, capfd, monkeypatch):
    todo, finished, _ = folders
    put(todo, "a.wav")
    monkeypatch.setattr(transcribe, "get_pipeline", lambda: None)
    assert transcribe.main(["--hotwords", str(todo.parent / "nope.txt")]) == 2
    assert f"hotwords file not found: {todo.parent / 'nope.txt'}" in capfd.readouterr().out


def test_fast_with_hotwords_is_accepted(folders, monkeypatch, capfd, fake_model):
    todo, finished, _ = folders
    words = write_words(todo.parent / "words.txt", ["mettā"])
    put(todo, "a.wav")
    monkeypatch.setattr(transcribe, "get_pipeline",
                        lambda: (_ for _ in ()).throw(AssertionError("speaker model loaded on --fast")))
    monkeypatch.setattr(transcribe, "probe_audio", lambda path: 5.0)
    monkeypatch.setattr(transcribe, "convert_to_wav", lambda src, wav: Path(wav).write_bytes(b"w"))
    assert transcribe.main(["--fast", "--hotwords", str(words)]) == 0
    assert fake_model.kwargs["hotwords"] == "mettā"
    assert "hotwords: 1 entries" in capfd.readouterr().out
