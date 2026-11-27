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

"""recent_map: what she saw last, over the house map (Steve, 2026-11-26: "it shouldn't freak out
if it sees something different ... it just updates the overlay map")."""

import math
import sys

import numpy as np

from jetnano_navigation import recent_map as rm

RES = 0.05
N = 80                                         # a room 4 m square, walls round it
LEG = (slice(30, 32), slice(50, 52))           # a chair leg of the house map: rows (y), columns (x)
BOX = (slice(44, 50), slice(24, 30))           # where a box is put down later
HERE = (2.0, 2.0)                              # she stands in the middle


def house():
    g = np.zeros((N, N), np.int8)
    g[0:2, :] = g[-2:, :] = 100
    g[:, 0:2] = g[:, -2:] = 100
    g[LEG] = 100
    return g


def look(world, origin=HERE, step=0.5):
    """A lidar sweep in a world grid: the returns, as points."""
    hits = []
    for a in np.radians(np.arange(0.0, 360.0, step)):
        for r in np.arange(0.1, 7.0, 0.01):
            x, y = origin[0] + r * math.cos(a), origin[1] + r * math.sin(a)
            c, rr = int(x / RES), int(y / RES)
            if not (0 <= c < N and 0 <= rr < N):
                break
            if world[rr, c] >= 65:
                hits.append((x, y))
                break
    return np.array(hits)


def memory():
    m = rm.Recent()
    m.set_base(house(), RES, 0.0, 0.0)
    return m


def looks(m, world, n, origin=HERE, t0=1000.0):
    out = None
    for i in range(n):
        out = m.observe(origin, look(world, origin), t0 + i)
    return out


def with_box(world):
    w = world.copy()
    w[BOX] = 100
    return w


# ---------------------------------------------------------------------- the house map's parts --

def test_walls_are_the_house_and_a_chair_leg_is_furniture():
    m = memory()
    assert m.structure[0, 40] and m.structure[40, 0] and not m.movable[0, 40]
    assert m.movable[LEG].all() and not m.structure[LEG].any()
    sofa = house()
    sofa[20:23, 20:40] = 100                                    # a metre long: not furniture she would see "gone"
    assert not rm.movable_cells(sofa >= 65)[21, 30] and rm.movable_cells(sofa >= 65)[LEG].all()


def test_the_blobs_are_found_without_opencv_too(monkeypatch):
    monkeypatch.setitem(sys.modules, 'cv2', None)
    m = memory()
    assert m.movable[LEG].all() and m.structure[0, 40] and int(m.movable.sum()) == 4


# ------------------------------------------------------------------------- things come and go --

def test_nothing_new_nothing_written():
    m = memory()
    assert looks(m, house(), 8) == 0
    assert m.counts() == {'there': 0, 'gone': 0, 'camera': 0, 'scans': 8, 'doubts': 0}
    assert (m.compose(house()) == house()).all() and (m.overlay() == -1).all()


def test_a_box_that_was_not_there_is_written_down_after_three_looks():
    m = memory()
    world = with_box(house())
    looks(m, world, 2)
    assert m.counts()['there'] == 0                             # two looks: not yet (someone walking past)
    assert looks(m, world, 1) > 0
    there = m.there[BOX]
    assert there.any() and m.there.sum() == there.sum()         # the faces she can see, and nothing else
    planner = m.compose(house())
    assert planner[BOX][there].min() == 70 and planner.max() == 100 and (planner[BOX] < 100).all()
    assert (m.overlay()[BOX][there] == 100).all()
    assert m.dirty


def test_a_remembered_box_is_expensive_never_forbidden():
    m = memory()
    looks(m, with_box(house()), 4)
    assert set(np.unique(m.compose(house(), value=70)[m.there])) == {70}
    assert set(np.unique(m.compose(house(), value=85)[m.there])) == {85}
    live = house()
    live[BOX] = 100                                            # the planner's map already has it lethal (seen now)
    assert (m.compose(live)[BOX] == 100).all()
    unknown = house()
    unknown[BOX] = -1
    assert (m.compose(unknown)[BOX] == -1).all()                # floor the map does not know stays unknown


def test_the_box_taken_away_is_rubbed_out_without_fuss():
    m = memory()
    looks(m, with_box(house()), 5)
    assert m.counts()['there'] > 0
    looks(m, house(), 3)
    assert m.counts()['there'] > 0                              # three looks: she is not sure yet
    looks(m, house(), 4)
    assert m.counts() == {'there': 0, 'gone': 0, 'camera': 0, 'scans': 12, 'doubts': 0}
    assert (m.compose(house()) == house()).all()


def test_a_chair_gone_from_the_house_map_is_free_for_the_planner_and_back_when_it_is():
    m = memory()
    empty = house()
    empty[LEG] = 0
    looks(m, empty, 3)
    assert not m.gone.any()
    looks(m, empty, 8)                                          # it had six looks' worth of being there first
    assert m.gone[LEG].all() and m.gone.sum() == 4
    planner = m.compose(house())
    assert (planner[LEG] == 0).all() and planner[0, 40] == 100
    assert (m.overlay()[LEG] == 0).all()
    looks(m, house(), 1)                                        # the chair is back: one look at any side of it
    assert not m.gone.any() and (m.compose(house())[LEG] == 100).all()


def test_someone_walking_past_is_not_written_down():
    m = memory()
    for i, col in enumerate((20, 26, 32, 38, 44, 50)):          # a pair of legs, somewhere else at every look
        world = house()
        world[50:53, col:col + 3] = 100
        m.observe(HERE, look(world), 1000.0 + i)
    assert m.counts()['there'] == 0


# ------------------------------------------------- what moves is not written; what stands still is --

def thing(row, col, size=3):
    world = house()
    world[row:row + size, col:col + size] = 100
    return world


def test_legs_that_walk_in_and_stand_are_written_only_once_they_have_stood_still():
    """Steve, 2026-11-26: "anything that's moving, a leg, a cat, those wouldn't get put into the most
    recent map if it can tell that it's moving. Anything stationary would be put in the map." """
    m = memory()
    looks(m, house(), 4)                                        # she has just seen that floor empty
    t = 1004.0
    for i in range(6):                                          # someone steps in and stands: six looks
        m.observe(HERE, look(thing(50, 30)), t + i)
    assert m.counts()['there'] == 0 and m.moving(t + 5).any()   # it arrived: that is movement, not a thing
    for i in range(6, 12):                                      # ... and goes on standing, quite still
        m.observe(HERE, look(thing(50, 30)), t + i)
    assert m.counts()['there'] == 0                             # twelve seconds: not yet
    for i in range(12, 18):
        m.observe(HERE, look(thing(50, 30)), t + i)
    assert m.counts()['there'] > 0 and not m.moving(t + 17.5).any()       # stood still a quarter of a minute: written
    for i in range(18, 30):                                     # and walks off
        m.observe(HERE, look(house()), t + i)
    assert m.counts()['there'] == 0


def test_a_cat_on_its_way_is_never_written_down():
    m = memory()
    looks(m, house(), 3)
    col = 12
    for i in range(40):                                         # three cells on at most looks, a sit of 3 looks now and then
        if i % 10 < 7:
            col = 12 + (col - 12 + 3) % 54
        m.observe(HERE, look(thing(52, col, size=2)), 1003.0 + i)
        assert m.counts()['there'] == 0, i


def test_a_person_shifting_from_foot_to_foot_is_never_written_down():
    m = memory()
    looks(m, house(), 3)
    for i in range(45):                                         # the same spot, a step of 20 cm every few seconds
        m.observe(HERE, look(thing(50, 30 + 4 * ((i // 5) % 2))), 1003.0 + i)
    assert m.counts()['there'] == 0


def test_a_bag_put_down_while_she_watches_is_written_once_it_lies_still():
    m = memory()
    looks(m, house(), 5)
    world = with_box(house())
    for i in range(7):
        m.observe(HERE, look(world), 1005.0 + i)
    assert m.counts()['there'] == 0                             # it came while she looked: wait and see
    for i in range(7, 18):
        m.observe(HERE, look(world), 1005.0 + i)
    assert m.there[BOX].any() and m.there.sum() == m.there[BOX].sum()


def test_a_thing_she_comes_upon_needs_no_waiting():
    m = memory()                                                # no look at that floor before: nothing "arrived"
    looks(m, with_box(house()), 3)
    assert m.there[BOX].any() and not m.moving(1002.5).any()


def test_movement_beside_a_remembered_box_does_not_rub_the_box_out():
    m = memory()
    looks(m, with_box(house()), 5)
    n = int(m.there.sum())
    for i in range(12):                                         # legs passing close by it, the box in view all the while
        world = with_box(house())
        world[40:43, 14 + 3 * i:17 + 3 * i] = 100
        m.observe(HERE, look(world), 1005.0 + i)
    assert m.there[BOX].sum() == n and m.there.sum() == n


def test_a_thing_against_the_wall_is_the_wall():
    m = memory()
    world = house()
    world[2:4, 30:40] = 100                                    # ten centimetres of something along a wall
    looks(m, world, 6)
    assert m.counts()['there'] == 0


def test_the_other_side_of_a_box_is_not_guessed():
    m = memory()
    looks(m, with_box(house()), 4)
    seen = m.there[BOX]                                         # she stands south-east of it
    assert seen[0, :].any() and seen[:, -1].any()               # its south and east faces
    assert not seen[-1, :-1].any() and not seen[1:, 0].any() and not seen[2:-1, 1:-1].any()     # not its back, nor its inside


# ----------------------------------------------------------------- the house is never rewritten --

def test_a_door_found_open_does_not_take_the_wall_off_the_map():
    m = memory()
    world = house()
    world[30:44, -2:] = 0                                      # 70 cm of the east wall is open today
    assert looks(m, world, 12) != 'doubt'
    assert not m.gone.any() and (m.compose(house())[30:44, -2:] == 100).all()


def test_a_wrong_pose_does_not_rewrite_memory():
    """2026-11-26: an hour in the 'dining room' while she stood on her spot. A sweep that runs
    through the house map's walls is left out, and counted."""
    m = memory()
    looks(m, with_box(house()), 4)
    before = (m.ev.copy(), m.there.copy())
    sweep = look(house()) + np.array([2.6, 0.0])                # the same room, believed 2.6 m to the east
    assert m.observe((HERE[0] + 2.6, HERE[1]), sweep, 2000.0) == 'doubt'
    assert (m.ev == before[0]).all() and (m.there == before[1]).all()
    assert m.counts()['doubts'] == 1


# ------------------------------------------------------------------------------- the camera --

def test_what_only_the_camera_sees_is_remembered_softer_and_cleared_by_the_camera():
    m = memory()
    grid = np.full((N, N), -1, np.int8)
    grid[40:60, 20:40] = 0                                     # what the camera looked at: floor
    grid[45:47, 25:27] = 100                                   # and a bag on it, under the lidar's plane
    for i in range(3):
        m.observe_camera(grid, 1000.0 + i)
    assert m.cam[45:47, 25:27].all() and m.cam.sum() == 4 and m.counts()['there'] == 0
    assert (m.compose(house())[45:47, 25:27] == 60).all() and (m.overlay()[45:47, 25:27] == 60).all()
    looks(m, house(), 10)                                       # the lidar looks over it: no say
    assert m.cam.sum() == 4
    grid[45:47, 25:27] = 0
    for i in range(7):
        m.observe_camera(grid, 1100.0 + i)
    assert not m.cam.any()
    assert m.observe_camera(np.zeros((5, 5), np.int8), 0.0) is None        # another grid's shape: left alone


# --------------------------------------------------------------------- it outlasts a restart --

def test_the_memory_is_a_file_and_follows_the_house_map_when_slam_shifts_it(tmp_path):
    m = memory()
    looks(m, with_box(house()), 4)
    path = str(tmp_path / 'home.recent.npz')
    assert m.save(path) and not m.dirty
    again = rm.Recent()
    assert again.load(path)
    grown = np.zeros((N + 3, N + 5), np.int8)                   # SLAM's map two cells further west, one south, a bit bigger
    grown[1:N + 1, 2:N + 2] = house()
    again.set_base(grown, RES, -2 * RES, -1 * RES)
    assert again.there.sum() == m.there.sum() and again.there[1:N + 1, 2:N + 2][BOX].any()
    assert (again.there[1:N + 1, 2:N + 2] == m.there).all()
    assert not rm.Recent().load(str(tmp_path / 'none.npz'))
    other = rm.Recent()
    other.load(path)
    other.set_base(np.zeros((40, 40), np.int8), 0.10, 0.0, 0.0)             # a map of another cell size: that memory is not its
    assert other.counts()['there'] == 0


def test_forgetting():
    m = memory()
    looks(m, with_box(house()), 4, t0=1000.0)
    assert m.forget(now=1000.0 + 86400.0, older_than_s=30 * 86400.0) == 0   # a day old: kept
    assert m.forget(now=1000.0 + 31 * 86400.0, older_than_s=30 * 86400.0) > 0 and m.counts()['there'] == 0
    looks(m, with_box(house()), 4)
    assert m.forget() > 0 and m.counts()['there'] == 0 and (m.ev == 0).all()


# --------------------------------------------------------------------------- a scan as points --

def test_a_scan_becomes_points_on_the_map():
    ranges = [1.0, float('inf'), 0.01, 8.0]
    origin, hits, far = rm.scan_points(ranges, 0.0, math.pi / 2, 0.15, (1.0, 2.0, 0.0))
    assert origin == (1.0, 2.0) and hits.shape == (1, 2) and np.allclose(hits[0], [2.0, 2.0])
    assert far.shape == (1, 2) and np.allclose(far[0], [1.0, 2.0 - rm.FAR_M])           # 270 deg, cut at FAR_M
    _, hits, _ = rm.scan_points([1.0, 1.0], 0.0, math.pi / 2, 0.15, (0.0, 0.0, math.pi / 2, -1.0))
    assert np.allclose(hits, [[0.0, 1.0], [1.0, 0.0]], atol=1e-9)                       # upside down: angles run the other way


def test_rays_that_come_back_from_far_away_still_clear_the_floor_near_her():
    m = memory()
    looks(m, with_box(house()), 4)
    far = np.array([[HERE[0] + rm.FAR_M * math.cos(a), HERE[1] + rm.FAR_M * math.sin(a)] for a in np.radians(np.arange(0, 360, 0.5))])
    big = rm.Recent()                                          # the same memory in a hall with no walls near
    hall = np.zeros((N, N), np.int8)
    big.set_base(hall, RES, 0.0, 0.0)
    big.ev[BOX], big.there[BOX] = 6, True
    for i in range(7):
        big.observe(HERE, None, 3000.0 + i, far)
    assert not big.there.any()
