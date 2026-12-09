import transcribe

from pathlib import Path

import pytest


def make_args(**overrides):
    defaults = dict(input=None, output=None, name=None, fast=False, speakers=None, model=None)
    defaults.update(overrides)
    return transcribe.argparse.Namespace(**defaults)


def test_no_flags_gives_queue_mode(tmp_path):
    plan = transcribe.plan_run(make_args(), tmp_path)
    assert plan.input == tmp_path / "todo"
    assert plan.output == tmp_path / "finished"
    assert plan.model == "medium"
    assert plan.explicit is False
    assert plan.name is None
    assert plan.fast is False


def test_fast_gives_base_en(tmp_path):
    assert transcribe.plan_run(make_args(fast=True), tmp_path).model == "base.en"


def test_fast_with_explicit_model_keeps_the_model(tmp_path):
    assert transcribe.plan_run(make_args(fast=True, model="small.en"), tmp_path).model == "small.en"


def test_fast_with_speakers_raises(tmp_path):
    with pytest.raises(ValueError, match="--speakers cannot be used with --fast"):
        transcribe.plan_run(make_args(fast=True, speakers=2), tmp_path)


def test_input_file_with_name_is_ok(tmp_path):
    file = tmp_path / "a.wav"
    file.write_bytes(b"x")
    plan = transcribe.plan_run(make_args(input=str(file), name="x"), tmp_path)
    assert plan.explicit is True
    assert plan.input == file
    assert plan.name == "x"


def test_input_folder_with_name_raises(tmp_path):
    folder = tmp_path / "clips"
    folder.mkdir()
    with pytest.raises(ValueError, match="--name needs a single input file"):
        transcribe.plan_run(make_args(input=str(folder), name="x"), tmp_path)


def test_name_without_input_raises(tmp_path):
    with pytest.raises(ValueError, match="--name needs a single input file"):
        transcribe.plan_run(make_args(name="x"), tmp_path)


def test_missing_explicit_input_raises(tmp_path):
    with pytest.raises(ValueError, match="input not found"):
        transcribe.plan_run(make_args(input=str(tmp_path / "nope.wav")), tmp_path)


def test_relative_paths_resolve_against_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "clips"
    folder.mkdir()
    plan = transcribe.plan_run(make_args(input="clips", output="out"), tmp_path)
    assert plan.input == folder
    assert plan.output == tmp_path / "out"


def test_paths_with_spaces_and_special_letters_stay_intact(tmp_path):
    folder = tmp_path / "odd dir !/mettā ü"
    folder.mkdir(parents=True)
    plan = transcribe.plan_run(make_args(input=str(folder)), tmp_path)
    assert plan.input == folder


def test_main_returns_2_for_fast_with_speakers(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BATCH_TRANSCRIBE_HOME", str(tmp_path))
    assert transcribe.main(["--fast", "--speakers", "2"]) == 2
    assert "--speakers cannot be used with --fast" in capsys.readouterr().out


def test_main_returns_2_for_name_with_a_folder(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BATCH_TRANSCRIBE_HOME", str(tmp_path))
    folder = tmp_path / "clips"
    folder.mkdir()
    assert transcribe.main(["--input", str(folder), "--name", "x"]) == 2
    assert "--name needs a single input file" in capsys.readouterr().out


def test_main_returns_2_for_a_missing_input(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BATCH_TRANSCRIBE_HOME", str(tmp_path))
    assert transcribe.main(["--input", str(tmp_path / "nope.wav")]) == 2
    assert "input not found" in capsys.readouterr().out
