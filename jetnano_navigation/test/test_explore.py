# Copyright 2026 stevej52
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""explore: run around on the local costmap, hit nothing (Steve, 2026-11-26)."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('geometry_msgs')
from jetnano_navigation import explore as ex  # noqa: E402

RES = 0.05


def floor(size_m=4.0, origin=-2.0):
    """An empty local costmap: size_m square, her at its middle (0, 0)."""
    n = int(round(size_m / RES))
    return ex.Costs(np.zeros((n, n), dtype=np.uint8), RES, origin, origin)


def wall(costs, x0, y0, x1, y1, value=ex.LETHAL):
    c0, c1 = int(round((x0 - costs.ox) / RES)), int(round((x1 - costs.ox) / RES))
    r0, r1 = int(round((y0 - costs.oy) / RES)), int(round((y1 - costs.oy) / RES))
    costs.data[max(0, r0):max(0, r1), max(0, c0):max(0, c1)] = value
    return costs


HERE = (0.0, 0.0, 0.0)


# ------------------------------------------------------------------------------- the arcs --

def test_an_arc_is_what_she_would_drive():
    a = ex.arc(0.0, 1.0)
    assert len(a) == 20 and a[-1] == pytest.approx([1.0, 0.0, 0.0])
    q = ex.arc(2.0, math.pi / 4)                       # a quarter turn left on a 0.5 m circle
    assert q[-1, 0] == pytest.approx(0.5, abs=0.03) and q[-1, 1] == pytest.approx(0.5, abs=0.03)
    back = ex.arc(0.0, -0.5)
    assert back[-1] == pytest.approx([-0.5, 0.0, 0.0])
    assert ex.moved(HERE, 2.0, math.pi / 4) == pytest.approx((0.5, 0.5, math.pi / 2))
    assert ex.moved((1.0, 1.0, math.pi / 2), 0.0, -0.5) == pytest.approx((1.0, 0.5, math.pi / 2))


def test_open_floor_is_free_all_the_way_and_a_wall_ends_it_at_her_nose():
    assert ex.free_length(floor(), HERE, 0.0, ex.LOOK_M)[0] == pytest.approx(ex.LOOK_M)
    free, _ = ex.free_length(wall(floor(), 1.0, -2.0, 1.05, 2.0), HERE, 0.0, ex.LOOK_M)
    assert 0.60 <= free <= 0.75                        # the wall at 1.0 m less her padded half length (0.30)


def test_a_thing_only_the_width_of_a_chair_leg_stops_the_arc():
    free, _ = ex.free_length(wall(floor(), 0.80, -0.05, 0.85, 0.0), HERE, 0.0, ex.LOOK_M)
    assert free < 0.60
    beside, _ = ex.free_length(wall(floor(), 0.80, 0.30, 0.85, 0.35), HERE, 0.0, ex.LOOK_M)
    assert beside == pytest.approx(ex.LOOK_M)          # 30 cm to the side: she passes


def test_she_takes_the_open_side():
    c = wall(wall(floor(), 0.9, -2.0, 0.95, 0.6), -2.0, -0.7, 0.9, -0.65)      # a wall ahead and one along her right
    k, free, _ = ex.choose(c, HERE)
    assert k > 0 and free >= 1.0                       # left
    c = wall(wall(floor(), 0.9, -0.6, 0.95, 2.0), -2.0, 0.65, 0.9, 0.7)        # the mirror
    assert ex.choose(c, HERE)[0] < 0


def test_straight_on_when_nothing_says_otherwise_and_no_swerving_between_equals():
    assert ex.choose(floor(), HERE)[0] == 0.0
    assert ex.choose(floor(), HERE, last_k=ex.CURVES[9])[0] > 0        # she was curving left: she does not flip


def test_boxed_in_ahead_there_is_no_arc_but_there_is_a_way_back_out():
    c = wall(wall(wall(floor(), 0.40, -2.0, 0.45, 2.0), -0.3, 0.33, 0.45, 0.38), -0.3, -0.38, 0.45, -0.33)
    assert ex.choose(c, HERE) is None
    assert ex.choose(c, HERE, shape=ex.OUT_TIGHT) is None
    back = ex.choose_reverse(c, HERE)
    assert back is not None and back[1] >= ex.BACK_MIN_M


def test_boxed_in_all_round_there_is_no_way_at_all():
    c = floor()
    for box in ((0.35, -2, 0.4, 2), (-0.4, -2, -0.35, 2), (-2, 0.3, 2, 0.35), (-2, -0.35, 2, -0.3)):
        wall(c, *box)
    assert ex.choose(c, HERE, shape=ex.OUT_TIGHT) is None and ex.choose_reverse(c, HERE) is None


def test_she_prefers_floor_she_has_not_just_crossed():
    seen = ex.Visits()
    for _ in range(4):
        seen.here(1.2, 0.9)
        seen.here(0.0, 0.0)
    left_seen = lambda x, y: seen(x, y)                                # noqa: E731
    c = wall(floor(), 1.0, -0.3, 1.05, 0.3)                            # a post ahead: left or right, alike
    assert ex.choose(c, HERE, visited=left_seen)[0] < 0                # the left has been walked: right


def test_the_fence_is_obeyed():
    k, _, _ = ex.choose(floor(), HERE, allowed=lambda x, y: y > 0.25)  # only floor to her left is allowed
    assert k > 0
    assert ex.choose(floor(), HERE, allowed=lambda x, y: False) is None


def test_the_leash_pulls_before_it_stops():
    """The first sim run: a hard leash, and 31 back-outs at the same spot, driving at it and off it."""
    assert ex.leash_pull(1.0, 2.0, 6.0) == 0.0                         # well inside: nothing
    assert ex.leash_pull(5.0, 4.0, 6.0) == 0.0                         # on the way back in: nothing
    assert 0.0 < ex.leash_pull(3.5, 4.5, 6.0) < ex.leash_pull(4.5, 5.5, 6.0) < 1.0
    assert ex.leash_pull(5.5, 6.5, 6.0) == 1.0


def test_a_back_out_that_turns_her_beats_one_that_does_not():
    c = wall(floor(), 0.40, -2.0, 0.45, 2.0)                           # a wall ahead, open floor behind and beside
    k, d, _ = ex.choose_reverse(c, HERE)
    assert abs(k) == ex.K_MAX and d >= 0.5
    only_left = lambda end: ex.choose(c, end, allowed=lambda x, y: y > 0.5)      # noqa: E731
    k, _, ahead = ex.choose_reverse(c, HERE, only_left)
    assert ahead >= ex.MIN_GO_M and k < 0                              # backing with the wheels right turns her nose left


def test_the_arc_through_a_point_ahead_or_behind():
    assert ex.curvature_to(HERE, 1.0, 0.0) == 0.0 and ex.curvature_to(HERE, -1.0, 0.0) == 0.0
    assert ex.curvature_to(HERE, 0.5, 0.5) == pytest.approx(2.0)        # the quarter circle of 0.5 m, left
    assert ex.curvature_to(HERE, -0.5, 0.5) == pytest.approx(2.0)       # the same circle, driven backwards
    assert ex.curvature_to(HERE, -0.5, -0.1) < 0
    assert ex.curvature_to(HERE, 0.05, 0.3) == ex.K_MAX                 # held to what she can steer
    assert ex.curvature_to((1.0, 1.0, math.pi / 2), 1.0, 2.0) == pytest.approx(0.0)


def test_a_way_off_turns_her_aside_and_not_back_to_the_dead_end():
    assert ex.way_off(wall(floor(), 0.45, -2.0, 0.5, 2.0), HERE) is None          # nose to a wall: not yet
    c = wall(floor(), 1.2, -2.0, 1.25, 2.0)                                      # backed off 0.75 m: now there is
    k, free = ex.way_off(c, HERE)
    assert abs(k) * (free - 0.3) >= ex.WAY_OFF_RAD and free >= ex.GO_AGAIN_M
    left = ex.moved(HERE, ex.K_MAX, 1.3)
    k, _ = ex.way_off(c, HERE, blocks=[(left[0], left[1], 0.0)])
    assert k < 0                                                                 # the left ends at a dead end: right
    assert ex.way_off(c, HERE, allowed=lambda x, y: False) is None
    lane = wall(wall(floor(), -2.0, 0.5, 2.0, 0.55), -2.0, -0.55, 2.0, -0.5)     # a lane 1 m wide: no room to turn
    assert ex.way_off(lane, HERE) is None


def test_slower_on_a_short_arc_and_on_a_tight_one():
    assert ex.speed_for(ex.LOOK_M, 0.0) == pytest.approx(ex.V_MAX)
    assert ex.speed_for(ex.MIN_GO_M, 0.0) == pytest.approx(ex.V_MIN)
    assert ex.V_MIN <= ex.speed_for(ex.LOOK_M, ex.K_MAX) < ex.V_MAX
    assert ex.speed_for(ex.LOOK_M, 0.0, v_max=0.20) == pytest.approx(0.20)


def test_a_point_of_the_odometry_frame_on_the_map():
    # she is at (1, 0) facing +x in odometry and at (5, 5) facing +y on the map: 1 m ahead of her is (5, 6)
    assert ex.to_map((1.0, 0.0, 0.0), (5.0, 5.0, math.pi / 2), 2.0, 0.0) == pytest.approx((5.0, 6.0))


# ---------------------------------------------------------------------------- one explore --

class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def costmap_msg(costs):
    md = SimpleNamespace(size_x=costs.w, size_y=costs.h, resolution=costs.res,
                         origin=SimpleNamespace(position=SimpleNamespace(x=costs.ox, y=costs.oy)))
    return SimpleNamespace(map=SimpleNamespace(metadata=md, data=costs.data.reshape(-1).tolist()))


class Client:
    def __init__(self, costs=None, ready=True):
        self.costs, self.ready, self.calls = costs, ready, 0

    def service_is_ready(self):
        return self.ready

    def call_async(self, request):
        self.calls += 1
        msg = None if self.costs is None else costmap_msg(self.costs)
        return SimpleNamespace(done=lambda: True, result=lambda: msg)


class Node:
    """What ExploreRun asks of the mission controller."""

    def __init__(self, local, house=None, placed=False, map_pose=None):
        self.sent, self.lines = [], []
        self.explore_pub = SimpleNamespace(publish=lambda m: self.sent.append((round(m.linear.x, 3), round(m.angular.z, 3))))
        self.local_costmap_cli, self.house_cli = Client(local), Client(house, ready=house is not None)
        self.pose, self._placed, self._map_pose = HERE, placed, map_pose
        self.timers = 0

    def tf_on(self):
        pass

    def tf_off(self):
        pass

    def create_timer(self, period, callback):
        self.timers += 1
        return SimpleNamespace(cancel=lambda: None)

    def destroy_timer(self, timer):
        self.timers -= 1

    def costmap_request(self):
        return None

    def odom_pose(self):
        return self.pose

    def map_pose(self):
        return self._map_pose

    def placed(self):
        return self._placed


def run(node, seconds=60.0, **kw):
    clock = Clock()
    r = ex.ExploreRun(node, seconds, node.lines.append, clock=clock, **kw)
    r.start()
    return r, clock


def spin(r, clock, seconds, dt=0.1, follow=None):
    """The drive loop for a while; follow(v, w) moves her as she asked, if given."""
    for _ in range(int(round(seconds / dt))):
        clock.t += dt
        r._drive()
        if follow is not None and r.node.sent:
            follow(*r.node.sent[-1], dt)
        r.tick(clock.t, False, [])
        if r.done:
            break


def drive(node):
    def follow(v, w, dt):
        x, y, th = node.pose
        node.pose = (x + v * dt * math.cos(th), y + v * dt * math.sin(th), th + w * dt)
    return follow


def test_on_open_floor_she_sets_off_straight_and_stops_when_her_time_is_up():
    node = Node(floor())
    r, clock = run(node, seconds=5.0)
    spin(r, clock, 3.0, follow=drive(node))
    assert r.phase == 'driving' and r.doing == 'forward'
    v, w = node.sent[-1]
    assert ex.V_MIN <= v <= ex.V_MAX and abs(w) < 0.05
    spin(r, clock, 3.0, follow=drive(node))
    assert r.done and r.outcome == 'SUCCEEDED' and node.sent[-1] == (0.0, 0.0) and node.timers == 0
    assert r.line.startswith('result SUCCEEDED') and 'explored' in r.line and r.metres > 0.3


def test_not_sure_of_the_map_the_leash_is_short_and_said():
    node = Node(floor())
    r, clock = run(node)
    spin(r, clock, 3.0)
    assert r.fence is False and r.leash == ex.LEASH_UNSURE_M
    assert any('not sure of the map' in line and 'leash of 3 m' in line for line in node.lines)


def test_sure_of_the_map_its_unknown_floor_is_a_fence():
    house = wall(floor(8.0, -4.0), 1.0, -4.0, 4.0, 4.0, value=ex.UNKNOWN)      # past x = 1 m the map knows nothing
    node = Node(floor(), house=house, placed=True, map_pose=HERE)
    r, clock = run(node)
    spin(r, clock, 3.0)
    assert r.fence is True and r.leash == ex.LEASH_M
    assert node.sent[-1][0] > 0 and abs(node.sent[-1][1]) > 0.1              # she turns off the straight line
    ends = [ex.moved(HERE, k, 1.3) for k in ex.CURVES]
    assert not r._allowed(HERE, *ends[6][:2]) and r._allowed(HERE, *ends[12][:2])


def test_a_keep_out_box_on_the_house_map_is_no_floor_either():
    house = wall(floor(8.0, -4.0), 0.9, -0.5, 1.9, 0.5)                       # the vacuum's corner, as a box
    node = Node(floor(), house=house, placed=True, map_pose=HERE)
    r, clock = run(node)
    spin(r, clock, 3.0)
    assert not r._allowed(HERE, 1.3, 0.0) and r._allowed(HERE, 1.0, 1.0)


def test_the_leash_turns_her_but_lets_her_back_in():
    node = Node(floor())
    r, clock = run(node, leash=1.0)
    spin(r, clock, 3.0)
    assert not r._allowed(HERE, 1.3, 0.0) and r._allowed(HERE, 0.8, 0.0)
    assert r._allowed((2.0, 0.0, math.pi), 1.5, 0.0)      # outside it already: the way back in is allowed


def test_on_a_leash_she_turns_round_on_open_floor_and_never_backs_out():
    """A big empty floor, a 2 m leash: she must wander inside it without a single back-out."""
    node = Node(floor(12.0, -6.0))
    r, clock = run(node, seconds=120.0, leash=2.0)
    far = []

    def follow(v, w, dt):
        drive(node)(v, w, dt)
        far.append(math.hypot(node.pose[0], node.pose[1]))
    spin(r, clock, 110.0, follow=follow)
    assert r.backs == 0 and r.waits == 0 and max(far) <= 2.0 + 0.3 and r.metres > 15.0


def test_out_of_a_blind_lane_she_reverses_the_way_she_came():
    """The second sim run: the end of the kitchen's west aisle, no room to turn, 34 nudges back and
    forth. A lane 1 m wide and closed at its end, open floor behind where she starts."""
    c = floor(12.0, -6.0)
    wall(c, 0.5, 0.5, 3.6, 0.55)
    wall(c, 0.5, -0.55, 3.6, -0.5)
    wall(c, 3.6, -0.55, 3.65, 0.55)
    node = Node(c)
    node.pose = (-0.5, 0.0, 0.0)
    r, clock = run(node, seconds=200.0, leash=50.0)
    xs = []

    def follow(v, w, dt):
        drive(node)(v, w, dt)
        xs.append(node.pose[0])
    spin(r, clock, 60.0, follow=follow)
    assert max(xs) > 2.5                                 # she went up the lane to its end
    assert any('along her track' in line for line in node.lines)
    spin(r, clock, 60.0, follow=follow)
    assert r.backs <= 3 and r.waits == 0                 # one retreat, not a nudge every five seconds
    assert not (0.5 < node.pose[0] < 3.6 and abs(node.pose[1]) < 0.5)     # and she is out of it
    assert sum(1 for x in xs[len(xs) // 2:] if 0.6 < x < 3.6) == 0 or r.backs <= 2      # and did not go back in


def test_a_dead_end_is_remembered_for_a_while():
    node = Node(floor())
    r, clock = run(node, seconds=600.0)
    spin(r, clock, 3.0, follow=drive(node))
    r.blocks.append((1.3, 0.0, clock.t))
    assert r._dislike(HERE, 1.3, 0.2) > r._dislike(HERE, 0.2, 1.3) + 0.5
    clock.t += ex.BLOCK_KEEP_S + 1.0
    spin(r, clock, 1.0, follow=drive(node))
    assert r.blocks == []


def test_the_gate_holds_her_and_lets_her_go_again():
    node = Node(floor())
    r, clock = run(node)
    spin(r, clock, 3.0)
    r.hold()
    assert r.phase == 'held' and node.sent[-1] == (0.0, 0.0)
    n = len(node.sent)
    spin(r, clock, 2.0)
    assert len(node.sent) == n                           # held: nothing asked of the wheels
    r.resume()
    spin(r, clock, 0.3)
    assert node.sent[-1] == (0.0, 0.0)                   # a pause first
    spin(r, clock, 1.0)
    assert r.phase == 'driving' and node.sent[-1][0] > 0


def test_a_person_taking_the_wheel_ends_it_at_once():
    node = Node(floor())
    r, clock = run(node)
    spin(r, clock, 3.0)
    r.abandon('a person took the wheel (cmd_vel_web)')
    assert r.done and r.outcome == 'CANCELED' and node.sent[-1] == (0.0, 0.0) and 'took the wheel' in r.line
    n = len(node.sent)
    r._drive()
    assert len(node.sent) == n


def test_nothing_ahead_she_stops_pauses_and_backs_out():
    c = wall(wall(wall(floor(), 0.40, -2.0, 0.45, 2.0), -0.3, 0.33, 0.45, 0.38), -0.3, -0.38, 0.45, -0.33)
    node = Node(c)
    r, clock = run(node)
    spin(r, clock, 4.0)                                  # 2.5 s for a house map that never comes, the pause, then back
    assert r.backs == 1 and any('backing out' in line for line in node.lines)
    assert node.sent[-1][0] == pytest.approx(-ex.V_BACK)
    assert (0.0, 0.0) in node.sent                       # stood still before reversing


def test_boxed_in_she_waits_then_gives_up():
    c = floor()
    for box in ((0.35, -2, 0.4, 2), (-0.4, -2, -0.35, 2), (-2, 0.3, 2, 0.35), (-2, -0.35, 2, -0.3)):
        wall(c, *box)
    node = Node(c)
    r, clock = run(node, seconds=120.0)
    spin(r, clock, 10.0)
    assert r.doing == 'waiting' and all(s == (0.0, 0.0) for s in node.sent)
    spin(r, clock, ex.WAIT_MAX_S + 2.0)
    assert r.done and r.outcome == 'STUCK'


def test_asked_to_move_and_not_moving_she_backs_out_instead_of_pushing():
    node = Node(floor())                                 # open floor on the costmap, but she does not move
    r, clock = run(node)
    spin(r, clock, 3.0 + ex.STALL_S + 1.5)
    assert r.backs == 1


def test_after_the_motion_check_locked_her_she_backs_out_first():
    node = Node(floor())
    r, clock = run(node)
    spin(r, clock, 3.0)
    r.tick(clock.t, True, [])                            # the motion check: she pushed at something
    r.hold()
    r.resume()
    spin(r, clock, 2.0)
    assert r.backs == 1 and node.sent[-1][0] < 0


def test_no_costmap_she_does_not_start():
    node = Node(None)
    r, clock = run(node)
    spin(r, clock, ex.START_S + 1.0)
    assert r.done and r.outcome == 'REFUSED' and all(s == (0.0, 0.0) for s in node.sent)


def test_a_costmap_gone_stale_stops_her():
    node = Node(floor())
    r, clock = run(node, seconds=300.0)
    spin(r, clock, 3.0)
    assert node.sent[-1][0] > 0
    node.local_costmap_cli.ready = False
    spin(r, clock, ex.STALE_S + 0.5)
    assert node.sent[-1] == (0.0, 0.0) and r.doing == 'waiting'
