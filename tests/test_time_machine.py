import pandas as pd
import pytest
from strategy.time_machine import replay_trade


def bars(rows):
    return pd.DataFrame(rows, columns=["high", "low", "close"])


def test_long_target_and_costs():
    r = replay_trade(bars([(110, 101, 109)]), "long", 100, 95, 108)
    assert r.status == "TARGET"
    assert r.gross_r == pytest.approx(1.6)
    assert r.net_r < r.gross_r


def test_same_bar_both_is_stop():
    r = replay_trade(bars([(110, 94, 102)]), "long", 100, 95, 108)
    assert r.status == "STOP" and r.gross_r == -1


def test_short_stop_and_target():
    r = replay_trade(bars([(105, 90, 94)]), "short", 100, 104, 92)
    assert r.status == "STOP"


def test_timeout_and_no_data():
    assert replay_trade(bars([(103, 98, 101)]), "long", 100, 95, 108).status == "TIMEOUT"
    assert replay_trade(bars([]), "long", 100, 95, 108).status == "NO_DATA"


def test_rejects_bad_geometry():
    with pytest.raises(ValueError):
        replay_trade(bars([(110, 99, 102)]), "long", 100, 105, 110)
