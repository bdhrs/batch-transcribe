import pytest

import transcribe


def test_first_interrupt_only_sets_the_flag_and_says_so(capfd):
    stop = transcribe.StopRequest()
    assert stop.requested is False
    stop.handle(2, None)
    assert stop.requested is True
    assert "will stop after the current file; press Ctrl-C again to stop now" in capfd.readouterr().out


def test_second_interrupt_stops_at_once():
    stop = transcribe.StopRequest()
    stop.handle(2, None)
    with pytest.raises(KeyboardInterrupt):
        stop.handle(2, None)
