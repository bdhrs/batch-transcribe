import pytest

import transcribe

HELP_EXIT_LINES = [
    "0    all done, or nothing to do",
    "1    a file failed, or a setup error",
    "2    another run is active, or bad arguments",
    "130  stopped at once",
]

HELP_EXAMPLES = [
    "batch-transcribe                        # queue mode",
    "--input day1.mp3 --output results --name day1",
    "--input clips/ --fast",
]


def test_help_contains_the_exit_codes(capsys):
    with pytest.raises(SystemExit) as e:
        transcribe.main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for line in HELP_EXIT_LINES:
        assert line in out, line


def test_help_contains_the_three_examples(capsys):
    with pytest.raises(SystemExit):
        transcribe.main(["--help"])
    out = capsys.readouterr().out
    for example in HELP_EXAMPLES:
        assert example in out, example


def test_version_prints_the_tool_version(capsys):
    with pytest.raises(SystemExit) as e:
        transcribe.main(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == f"batch-transcribe {transcribe.TOOL_VERSION}"
    assert transcribe.TOOL_VERSION == "2.0"


def test_speakers_zero_exits_2(capsys):
    with pytest.raises(SystemExit) as e:
        transcribe.main(["--speakers", "0"])
    assert e.value.code == 2


def test_unknown_flag_exits_2(capsys):
    with pytest.raises(SystemExit) as e:
        transcribe.main(["--nope"])
    assert e.value.code == 2
