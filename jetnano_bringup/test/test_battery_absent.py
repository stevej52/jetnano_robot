"""battery_monitor, 2026-11-15: "no battery" is believed only once it has lasted.

Three garbled I2C reads in a row (7.37 V, 1.5 s, the machine busy) restarted the average
there. For one second she had "no battery": the safety gate inhibited her for "bench power",
sensor_sleep filed her rest as "on the bench", and on waking she searched the whole house
for herself and came out unsure - the next drive was refused.
"""
from collections import deque

import pytest

pytest.importorskip('rclpy')
from jetnano_bringup import battery_monitor as bm  # noqa: E402

PRESENT_V, RATE, SLOW_S = 8.0, 2.0, 5.0


def averages(readings, v_slow, hold_s=5.0):
    """The slow average after each reading, worked out the way _tick does."""
    recent, gone, out = deque(maxlen=3), None, []
    for k, v in enumerate(readings):
        recent.append(v)
        counts, restart = bm.judge_reading(v_slow, list(recent), v)
        if counts:
            restart, gone, held = bm.hold_absent(gone, k / RATE, v_slow, restart, PRESENT_V, hold_s)
            if not held:
                v_slow = restart if restart is not None else v_slow + (v - v_slow) * min(1.0, 1.0 / (SLOW_S * RATE))
        out.append(v_slow)
    return out


def test_three_garbled_reads_in_a_row_are_not_a_missing_pack():
    that_afternoon = [7.37, 7.37, 7.37, 11.59, 11.59, 11.59, 11.58]
    assert min(averages(that_afternoon, 11.58)) > 11.0
    # with no hold - how it was - the third read made the average 7.37 V: "no battery"
    assert min(averages(that_afternoon, 11.58, hold_s=0.0)) < PRESENT_V


def test_garbled_reads_for_four_seconds_still_are_not():
    assert min(averages([7.37] * 8 + [11.6] * 4, 11.6)) > 11.0


def test_a_pack_really_unplugged_is_believed_after_five_seconds():
    got = averages([7.3] * 16, 11.6)               # 8 s on the bench supply
    assert got[8] > 11.0                            # 4 s in (2 s to agree + under 5 s gone): not yet
    assert got[-1] < PRESENT_V                      # ... and then it is


def test_the_hold_starts_again_after_a_good_reading():
    got = averages([7.37] * 6 + [11.6] + [7.37] * 6, 11.6)
    assert min(got) > 11.0


def test_no_hold_at_a_start_on_the_bench_or_for_a_fresh_pack():
    assert averages([7.3, 7.3], None)[0] == 7.3                       # booted on the wall supply: none at once
    assert bm.hold_absent(None, 0.0, 9.9, 12.4, PRESENT_V, 5.0) == (12.4, None, False)   # a pack swapped
    assert bm.hold_absent(None, 0.0, 7.3, 7.2, PRESENT_V, 5.0) == (7.2, None, False)     # already absent
    assert bm.hold_absent(3.0, 4.0, 11.6, None, PRESENT_V, 5.0) == (None, None, False)   # an ordinary reading
