"""predrive: Nav2's commands must have a way to the driver, and a camera coming back from her
rest is waited for (2026-11-15: a hung nav_translator left the chain open, predrive said GO and
two drives never moved; a drive started from her rest was NO-GO two seconds after the wake)."""
import json

import pytest

pytest.importorskip('rclpy')
from jetnano_bringup import predrive  # noqa: E402

WHOLE = {'cmd_vel_nav_smoothed': (1, 1), 'cmd_vel_nav_capped': (1, 1), 'cmd_vel_nav_mps': (1, 1), 'cmd_vel_nav': (1, 5)}


def test_a_whole_chain_has_no_gaps():
    assert predrive.chain_gaps(WHOLE) == []


def test_the_hung_translator_of_2026_11_15_is_a_no_go():
    # what `ros2 topic info` showed that afternoon: nobody read cmd_vel_nav_mps, nobody published cmd_vel_nav
    counts = dict(WHOLE, cmd_vel_nav_mps=(1, 0), cmd_vel_nav=(0, 5))
    gaps = predrive.chain_gaps(counts)
    assert len(gaps) == 2
    assert any('nobody publishes cmd_vel_nav ' in g and 'nav_translator' in g for g in gaps)
    assert any('nobody reads cmd_vel_nav_mps' in g and 'nav_translator' in g for g in gaps)


def test_a_missing_near_cap_and_an_empty_graph_are_gaps():
    gaps = predrive.chain_gaps(dict(WHOLE, cmd_vel_nav_smoothed=(1, 0), cmd_vel_nav_capped=(0, 1)))
    assert len(gaps) == 2 and all('near_cap' in g for g in gaps)
    assert len(predrive.chain_gaps({})) == 8


def test_the_camera_coming_back_from_her_rest_is_waited_for():
    asleep = json.dumps({'state': 'inhibited', 'reasons': ['sensors asleep: a drive command wakes them']})
    back = json.dumps({'state': 'degraded', 'reasons': ['camera obstacles: no health report for 8 s: lidar only',
                                                         'visual odometry silent 117 s']})
    assert predrive.camera_waking(asleep) and predrive.camera_waking(back)
    assert not predrive.camera_waking(json.dumps({'state': 'ok', 'reasons': []}))
    assert not predrive.camera_waking(json.dumps({'state': 'degraded', 'reasons': ['watchdog: brain: gone for 140 s']}))
    assert not predrive.camera_waking(None) and not predrive.camera_waking('not json')


def test_a_start_off_the_spot_is_a_no_go_unless_asked_for():
    """2026-11-26, Steve: "drive autonomously from here ... from its starting point right now".
    A start away from the spot needs asking for; --force would have waived every other check too."""
    ok, line = predrive.start_check(0.2, -0.1, 3.0)
    assert ok and 'from the spot' in line
    ok, line = predrive.start_check(6.42, -6.82, -170.0)
    assert not ok and 'not on the parking spot' in line
    ok, line = predrive.start_check(6.42, -6.82, -170.0, from_here=True)
    assert ok and 'x +6.42 y -6.82' in line and 'from here' in line


def test_drive_sh_knows_explore():
    """drive.sh N --explore [MINUTES]: no route, no parking, predrive told so, no lap report."""
    import os
    import subprocess
    sh = os.path.join(os.path.dirname(__file__), '..', 'scripts', 'drive.sh')
    src = open(sh, encoding='utf-8').read()
    assert subprocess.run(['bash', '-n', sh]).returncode == 0
    assert 'mission_cmd explore "$EXPLORE"' in src and 'HERE="--explore"' in src and '[ -z "$EXPLORE" ]' in src
