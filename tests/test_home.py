import transcribe

from pathlib import Path


def test_variable_wins(tmp_path):
    script_dir = tmp_path / "proj"
    script_dir.mkdir()
    home_var = tmp_path / "elsewhere"
    # The variable wins even when the script folder is a source checkout.
    (script_dir / "pyproject.toml").write_text("")
    assert transcribe.resolve_home({"BATCH_TRANSCRIBE_HOME": str(home_var)}, script_dir) == home_var


def test_variable_expands_user():
    home = transcribe.resolve_home({"BATCH_TRANSCRIBE_HOME": "~/bt-home"}, Path("/nowhere"))
    assert home == Path("~/bt-home").expanduser()
    assert home.is_absolute()


def test_empty_variable_ignored(tmp_path):
    script_dir = tmp_path / "proj"
    script_dir.mkdir()
    (script_dir / "pyproject.toml").write_text("")
    assert transcribe.resolve_home({"BATCH_TRANSCRIBE_HOME": ""}, script_dir) == script_dir


def test_script_folder_wins_with_pyproject(tmp_path):
    script_dir = tmp_path / "proj"
    script_dir.mkdir()
    (script_dir / "pyproject.toml").write_text("")
    assert transcribe.resolve_home({}, script_dir) == script_dir


def test_default_without_pyproject():
    home = transcribe.resolve_home({}, Path("/nowhere/special"))
    assert home == Path("~/.local/share/batch-transcribe").expanduser()
    assert home.is_absolute()
