"""watchdog: a node that leaves the graph while its process lives on is hung, and gets the
ladder; a node whose process died gets no action (its respawn brings it back)."""
import re

import pytest

pytest.importorskip('rclpy')
from jetnano_bringup import watchdog  # noqa: E402


def test_hung_node_gets_acted_on_dead_node_does_not():
    why, act = watchdog.node_gone_verdict(52.0, process_alive=True)
    assert act and 'hung' in why and '52 s' in why
    why, act = watchdog.node_gone_verdict(52.0, process_alive=False)
    assert not act and why == 'gone for 52 s'


def test_every_hung_candidate_is_a_watched_node_with_a_pgrep_pattern():
    for node, pattern in watchdog.NODE_PROCS.items():
        assert node in watchdog.NODES + watchdog.NAV_NODES, node
        re.compile(pattern)
        assert pattern.startswith('/lib/') and pattern.endswith('( |$)'), pattern
    assert watchdog.NODE_PROCS['ekf_filter_node'] == '/lib/robot_localization/ekf_node( |$)'


def test_a_node_that_never_joined_the_graph_while_its_process_runs_is_hung():
    # 2026-11-15: nav_translator, alive since boot, never on the graph: two drives never moved
    verdict = watchdog.never_seen_verdict(process_age_s=700.0, waited_s=700.0, patience_s=60.0)
    assert verdict is not None and verdict[1] and 'hung' in verdict[0] and '700 s' in verdict[0]
    # no process at all: its respawn (or nobody) brings it; reported, not acted on - as before
    assert watchdog.never_seen_verdict(None, 700.0, 180.0) == ('never started', False)
    # a process just (re)started, and a side of the robot still coming up: not judged yet
    assert watchdog.never_seen_verdict(20.0, 700.0, 60.0) is None
    assert watchdog.never_seen_verdict(700.0, 30.0, 60.0) is None
    assert watchdog.never_seen_verdict(None, 30.0, 180.0) is None


def test_the_nav2_helpers_are_watched_and_can_be_restarted():
    for node in ('nav_translator', 'near_cap', 'mission', 'nav_park_server', 'nav_helper', 'battery_home'):
        assert node in watchdog.NAV_NODES and node in watchdog.NODE_PROCS, node
        assert node not in watchdog.NODES, node          # judged only while jetnano-nav2 runs
    line = ('/usr/bin/python3 /home/jeston/ros2_ws/install/jetnano_navigation/lib/jetnano_navigation/'
            'nav_translator --ros-args -r __node:=nav_translator --params-file /tmp/x')
    assert re.search(watchdog.NODE_PROCS['nav_translator'], line)
    lib = '/home/jeston/ros2_ws/install/jetnano_navigation/lib/jetnano_navigation/'
    serve = re.compile(watchdog.NODE_PROCS['nav_park_server'])
    assert serve.search('/usr/bin/python3 ' + lib + 'nav_park --serve --ros-args -r __node:=nav_park_server')
    assert not serve.search('/usr/bin/python3 ' + lib + 'nav_park 0.22 -0.10 0')      # a park run by hand
    assert not re.search(watchdog.NODE_PROCS['mission'], '/usr/bin/python3 ' + lib + 'mission_cmd route 1 2 3')


def test_a_name_on_the_graph_with_no_output_is_hung_too():
    assert watchdog.NODE_OUTPUT['nav_translator'] == 'cmd_vel_nav'
    why, act = watchdog.node_gone_verdict(45.0, process_alive=True, output='cmd_vel_nav')
    assert act and 'hung' in why and 'cmd_vel_nav' in why
