"""drive.sh --park-at X Y H, 2026-11-15: the lap must end where THAT spot's parking arc starts,
or the parking cannot take over while she rolls.

A box stood 5 cm behind her spot, the laps were run with --no-park and the parking started by
hand afterwards at (0.22, -0.10): she stood about 10 s at the lap's end before the parking had
even started. Steve: "there's a huge delay... we had this before, and we fixed it, and now it's
back." With --park-at the lap's last waypoint moves with the spot and the hand-over stays rolling.
"""
import math
import os
import shutil
import subprocess

from jetnano_navigation import nav_park
import pytest

DRIVE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..',
                                      'jetnano_bringup', 'scripts', 'drive.sh'))
pytestmark = pytest.mark.skipif(not os.path.isfile(DRIVE) or shutil.which('bash') is None or shutil.which('awk') is None,
                                reason='needs drive.sh from the source tree, bash and awk')


def lap_end(x, y, h):
    script = f'source <(sed -n "/^lap_end() {{/,/^}}/p" "{DRIVE}"); lap_end {x} {y} {h}'
    out = subprocess.run(['bash', '-c', script], capture_output=True, text=True, check=True).stdout
    return [float(v) for v in out.split()]


def test_her_own_spot_keeps_the_lap_end_it_always_had():
    assert lap_end(0, 0, 0) == [0.85, -0.81, 134.0]


def test_the_spot_of_2026_11_15_moves_the_lap_end_with_it():
    assert lap_end(0.22, -0.10, 0) == [1.07, -0.91, 134.0]


@pytest.mark.parametrize('spot', [(0.0, 0.0, 0.0), (0.22, -0.10, 0.0), (1.0, 2.0, 90.0), (-0.3, 0.4, -30.0)])
def test_the_lap_ends_where_that_spots_parking_arc_starts(spot):
    x, y, h = spot
    qx, qy, qh = lap_end(x, y, h)
    hr = math.radians(h)
    px, py = x + 1.2 * math.cos(hr), y + 1.2 * math.sin(hr)      # the point in front of the spot (--pre 1.2)
    there, _, _, delta = nav_park.at_arc_start((qx, qy, math.radians(qh)), px, py, hr)
    assert there, f'the parking would not take over rolling at {qx, qy, qh} for the spot {spot}'
    assert abs(math.degrees(delta) + 134) < 1.5


def test_the_runner_parks_where_it_was_told():
    text = open(DRIVE, encoding='utf-8').read()
    assert 'PARKARG="--park $PARK_AT"' in text and 'nav_park $PARK_AT' in text
    assert '--park 0 0 0' not in text.replace('(0 0 0)', '')     # no parking target left fixed at her spot
    assert '$(lap_end $PARK_AT)"' in text                        # the lap's end follows the spot
