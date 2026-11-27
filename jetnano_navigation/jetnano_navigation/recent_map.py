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

"""The recent map: what she saw the last time she looked, laid over the house map.

Steve, 2026-11-26: "a secondary map, a most recent map, where it uses the original house map,
because that's not going to change, but also if it saw something ... it can have a constantly
updating map that can be overlaid on the house map, which would be the last time it saw
something. And it shouldn't freak out if it sees something different, because it saw a box
last time that's not there. It sees a bag this time that wasn't there before, but it just
updates the overlay map."

Two maps, then:
- the HOUSE map (SLAM's /map, from the saved house): walls, counters, the island. Never
  changed by this node.
- the RECENT map, kept here: for every cell of the house map, what the lidar and the camera
  last said about it, as a count for and against. From it two things are read:
    THERE  something stands where the house map has open floor (a box, a bag, a chair moved
           to a new place) - last seen there;
    GONE   furniture the house map has (a chair leg, a box that was there on mapping day) was
           last seen absent. Only small pieces can be GONE: a wall the lidar "sees through"
           is no news about the wall, it is doubt about where she is.
  Every cell carries when it was last looked at. The file lives beside the house map
  (<map>.recent.npz) and outlasts restarts.

Nothing here raises an alarm. A thing that is new is written down, a thing that is gone is
rubbed out, each after a few looks.

Only what stands still is written down (Steve, 2026-11-26: "anything that's moving, a leg, a
cat, those wouldn't get put into the most recent map if it can tell that it's moving. Anything
stationary would be put in the map. But you would still want to avoid those moving things").
She can tell: a return in a cell she saw floor in seconds ago, or floor where she had a return
seconds ago, is something moving. Round such a cell (MOVE_CELLS) nothing new is written until
it has been quiet for QUIET_S, and a count that had begun starts again. So legs walking
through, a cat on its way, a person shifting from foot to foot never get in; a bag put down in
front of her gets in once it has lain still (about a quarter of a minute: the quiet time, then
enough looks to outweigh the empty floor she had just seen there). The moving things are not lost for the driving:
what she sees NOW, still or moving, is in Nav2's costmaps and in front of the collision
monitor, which is where things to avoid this second belong and which are never saved. This
node only shows where it saw movement (/recent_map/moving), for the page and whoever asks.

What the planner gets (planner_out; navigation.launch.py recent_map:=true has Nav2 read it):
the planner's map with GONE cells free and THERE cells expensive but never forbidden. What
she remembers is advice about where she is not looking now: the route goes round a remembered
box when there is a way, and through its place when there is not, and when she gets there her
live sensors, which are the only thing that forbids, say whether it still stands.

Writing only when she knows where she is: where_am_i must have placed her, and a scan in which
many rays run through the house map's walls is left out and counted as doubt (2026-11-26: an
hour lost to a map pose that was confidently wrong; a wrong pose must not rewrite memory).
What does get written from a wrong pose heals: the next look from the right one corrects it.

    /recent_map          OccupancyGrid: 100 THERE (lidar), 60 THERE (camera only), 0 GONE, -1 no news
    /recent_map/moving   OccupancyGrid: 100 where something moved in the last QUIET_S (never saved)
    /recent_map/state    JSON: cells there / gone / moving, scans taken and left out, the file
    ros2 param set /recent_map forget true      # rub the whole memory out

Not driven on the floor yet (2026-11-26): unit tests and the simulator only.
"""

import json
import math
import os
import time

import numpy as np

EV_MAX = 6          # the count stops here either way: ten looks turn any opinion round
THERE_AT = 6        # three looks in a row with a return in the cell (+2 each) and it is THERE
GONE_AT = -4        # four looks through a furniture cell (-1 each) and it is GONE
HIT, PASS = 2, 1
NEAR_M, FAR_M = 0.25, 6.0       # rays count from this far out, to this far
SHORT_M = 0.15                  # a ray's free stretch ends this far before its return
STEP_M = 0.025                  # along a ray: fine enough that a ray through a cell's middle has a sample there
DOUBT_SHARE = 0.15              # this share of rays running through walls: the scan is left out
MOVABLE_CELLS, MOVABLE_SPAN = 30, 12        # furniture: a blob of at most this many cells, this many across
CAMERA_OCC = 65                 # the camera grid's threshold (grid_to_points, nav2.yaml)
WALL_MARGIN_CELLS = 2           # a return this close to the house map's own cells is that wall or chair, not news
CHANGE_S = 4.0                  # a return where she saw floor this lately (or the other way round) is movement
QUIET_S = 8.0                   # ... and nothing new is written near it until it has been quiet this long
MOVE_CELLS = 6                  # near: 30 cm
EDGE_CELLS = 3                  # movement shows this far (15 cm) from surfaces she saw a moment ago: while she turns
                                # the same wall lands a cell or three sideways from sweep to sweep, and that is
                                # her, not the wall (sim run 7: 98 of 234 sweeps "moved" in a world that stood still)
PASS_CLEAR_CELLS = 2            # floor is "seen" only this far from the sweep's returns (her pose wobbles a cell or two)
MIDDLE = 0.35                   # ... and only where the ray crosses the cell within this share of its middle: a ray
                                # that clips a cell's corner has not seen through it (sim run 6: "movement" at
                                # every box corner she drove past, in a world where nothing moved)


def blobs(occupied):
    """Label the 8-connected blobs of a boolean grid: (labels, sizes, spans); label 0 is no blob."""
    try:
        import cv2
        n, labels, stats, _ = cv2.connectedComponentsWithStats(occupied.astype(np.uint8), connectivity=8)
        return labels, stats[:, cv2.CC_STAT_AREA], np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    except ImportError:
        pass
    h, w = occupied.shape
    labels = np.zeros((h, w), dtype=np.int32)
    sizes, spans = [0], [0]
    for r0, c0 in zip(*np.nonzero(occupied)):
        if labels[r0, c0]:
            continue
        n = len(sizes)
        labels[r0, c0] = n
        stack, cells = [(r0, c0)], []
        while stack:
            r, c = stack.pop()
            cells.append((r, c))
            for rr in range(max(0, r - 1), min(h, r + 2)):
                for cc in range(max(0, c - 1), min(w, c + 2)):
                    if occupied[rr, cc] and not labels[rr, cc]:
                        labels[rr, cc] = n
                        stack.append((rr, cc))
        rs, cs = [p[0] for p in cells], [p[1] for p in cells]
        sizes.append(len(cells))
        spans.append(max(max(rs) - min(rs), max(cs) - min(cs)) + 1)
    return labels, np.array(sizes), np.array(spans)


def grow(mask, n):
    """The mask with n cells added all round."""
    out = mask.copy()
    for _ in range(n):
        g = out.copy()
        g[1:, :] |= out[:-1, :]
        g[:-1, :] |= out[1:, :]
        g[:, 1:] |= out[:, :-1]
        g[:, :-1] |= out[:, 1:]
        g[1:, 1:] |= out[:-1, :-1]
        g[1:, :-1] |= out[:-1, 1:]
        g[:-1, 1:] |= out[1:, :-1]
        g[:-1, :-1] |= out[1:, 1:]
        out = g
    return out


def furniture(occupied):
    """The house map's furniture: its occupied cells in small blobs, numbered by blob (0 = not
    furniture). Everything bigger is the house."""
    labels, sizes, spans = blobs(occupied)
    small = (sizes <= MOVABLE_CELLS) & (spans <= MOVABLE_SPAN)
    small[0] = False
    return np.where(small[labels], labels, 0)


def movable_cells(occupied):
    return furniture(occupied) > 0


class Recent:
    """The memory itself, on the house map's grid (row = y). No ROS in here."""

    def __init__(self):
        self.geo = None                      # (res, ox, oy, w, h)
        self.ev = self.cev = self.seen = self.there = self.gone = self.cam = None
        self.t_hit = self.t_pass = self.moving_until = None      # when a cell last had a return / was seen through; not saved
        self.free = self.structure = self.movable = self.pieces = None
        self.dirty = False
        self.scans = self.doubts = self.moved_sweeps = 0

    # ----------------------------------------------------------------------- the house map --

    def set_base(self, grid, res, ox, oy):
        """The house map (int8, -1 unknown / 0 free / 100 occupied, row = y). Memory kept on an
        older geometry (SLAM's map grows and shrinks by a few cells) moves with the world."""
        h, w = grid.shape
        geo = (float(res), float(ox), float(oy), w, h)
        if self.geo is not None and abs(self.geo[0] - geo[0]) > 1e-6:
            self.geo = None                              # another cell size: that memory is of another map
        if self.geo is not None and geo != self.geo:
            self._regrid(geo)
        elif self.geo is None:
            self.geo = geo
            self.ev, self.cev = np.zeros((h, w), np.int8), np.zeros((h, w), np.int8)
            self.seen = np.zeros((h, w), np.float64)
            self.there, self.gone, self.cam = (np.zeros((h, w), bool) for _ in range(3))
        if self.t_hit is None or self.t_hit.shape != (h, w):
            self.t_hit, self.t_pass, self.moving_until = (np.zeros((h, w), np.float64) for _ in range(3))
        occupied = grid >= CAMERA_OCC
        self.free = (grid == 0) & ~grow(occupied, WALL_MARGIN_CELLS)      # open floor: where a new thing can be THERE
        self.pieces = furniture(occupied)                # which piece of furniture a cell belongs to
        self.movable = self.pieces > 0
        self.structure = occupied & ~self.movable
        self._read()

    def _regrid(self, geo):
        res, ox, oy, w, h = geo
        _, ox0, oy0, w0, h0 = self.geo
        dc, dr = int(round((ox0 - ox) / res)), int(round((oy0 - oy) / res))
        c0, c1, r0, r1 = max(0, dc), min(w, dc + w0), max(0, dr), min(h, dr + h0)
        for name in ('ev', 'cev', 'seen', 'there', 'gone', 'cam', 't_hit', 't_pass', 'moving_until'):
            old = getattr(self, name)
            new = np.zeros((h, w), old.dtype)
            if c0 < c1 and r0 < r1:
                new[r0:r1, c0:c1] = old[r0 - dr:r1 - dr, c0 - dc:c1 - dc]
            setattr(self, name, new)
        self.geo = geo

    def cells(self, x, y):
        """World points -> (rows, columns, inside the grid)."""
        res, ox, oy, w, h = self.geo
        c = np.floor((np.asarray(x) - ox) / res).astype(np.int64)
        r = np.floor((np.asarray(y) - oy) / res).astype(np.int64)
        return r, c, (c >= 0) & (c < w) & (r >= 0) & (r < h)

    # ------------------------------------------------------------------------------ looking --

    def observe(self, origin, hits, now, far=None):
        """One lidar sweep from origin (x, y): hits (N x 2) are its returns within FAR_M, far
        (M x 2) the points at FAR_M of rays that returned from beyond it. 'doubt' when the
        sweep runs through the house's walls; else how many cells changed their reading."""
        if self.geo is None:
            return None
        hits = np.zeros((0, 2)) if hits is None or not len(hits) else np.asarray(hits, float)
        far = np.zeros((0, 2)) if far is None or not len(far) else np.asarray(far, float)
        ends = np.vstack([hits, far])
        if not len(ends):
            return 0
        d = ends - np.asarray(origin, float)
        rng = np.hypot(d[:, 0], d[:, 1])
        ok = rng > NEAR_M + SHORT_M
        ends, d, rng = ends[ok], d[ok], rng[ok]
        is_hit = (np.arange(len(ok)) < len(hits))[ok]
        if not len(ends):
            return 0
        t = np.arange(NEAR_M, FAR_M, STEP_M)
        on = t[None, :] < (rng - np.where(is_hit, SHORT_M, 0.0))[:, None]
        unit = d / rng[:, None]
        sx, sy = origin[0] + unit[:, 0:1] * t[None, :], origin[1] + unit[:, 1:2] * t[None, :]
        r, c, inside = self.cells(sx, sy)
        res, ox, oy = self.geo[0], self.geo[1], self.geo[2]
        on &= inside & (np.abs((sx - ox) / res % 1.0 - 0.5) < MIDDLE) & (np.abs((sy - oy) / res % 1.0 - 0.5) < MIDDLE)
        r, c = np.where(on, r, 0), np.where(on, c, 0)
        through = (self.structure[r, c] & on).sum(axis=1) >= 2
        self.scans += 1
        if through.mean() > DOUBT_SHARE:
            self.doubts += 1
            return 'doubt'
        h, w = self.geo[4], self.geo[3]
        passed = np.zeros((h, w), bool)
        passed[r[on], c[on]] = True
        hit = np.zeros((h, w), bool)
        hr, hc, hin = self.cells(ends[is_hit, 0], ends[is_hit, 1])
        hit[hr[hin], hc[hin]] = True
        passed &= ~grow(hit, PASS_CLEAR_CELLS)           # a return's own cell and those near it are not "seen through"
        ev = self.ev.astype(np.int16)
        back = np.unique(self.pieces[hit])               # furniture with a return on it is there, all of it:
        back = back[back > 0]                            # the cells she cannot see behind it are not "gone"
        if len(back):
            ev[np.isin(self.pieces, back) & (ev < 0)] = 0
            passed &= ~np.isin(self.pieces, back)
        # movement: a return where she saw floor a moment ago, or floor where she had a return
        lately_hit = now - self.t_hit < CHANGE_S
        moved = (hit & (now - self.t_pass < CHANGE_S) & ~grow(lately_hit, EDGE_CELLS)) \
            | (passed & lately_hit & ~grow(hit, EDGE_CELLS))
        if moved.any():
            self.moved_sweeps += 1
            self.moving_until[grow(moved, MOVE_CELLS)] = now + QUIET_S
        quiet = now >= self.moving_until
        ev[hit & (quiet | ~self.free)] += HIT            # near movement nothing new is counted on open floor ...
        begun = hit & ~quiet & self.free & ~self.there
        ev[begun] = np.minimum(ev[begun], 0)             # ... and a count that had begun starts again
        ev[passed] -= PASS
        self.ev = np.clip(ev, -EV_MAX, EV_MAX).astype(np.int8)
        self.t_hit[hit], self.t_pass[passed] = now, now
        self.seen[hit | passed] = now
        return self._read()

    def moving(self, now):
        """Where something moved in the last QUIET_S: for showing, never for the file."""
        return self.moving_until > now

    def observe_camera(self, grid, now):
        """The camera's grid on the house map's cells (-1 not looked at / 0 free / occupied)."""
        if self.geo is None or grid.shape != self.ev.shape:
            return None
        occ, free = (grid >= CAMERA_OCC) & self.free, grid == 0
        cev = self.cev.astype(np.int16)
        cev[occ] += HIT
        cev[free] -= PASS
        self.cev = np.clip(cev, -EV_MAX, EV_MAX).astype(np.int8)
        self.seen[occ | (free & self.cam)] = now
        return self._read()

    def _read(self):
        """The counts read as THERE / GONE, each with its own way in and way out; how many changed."""
        before = (self.there.copy(), self.gone.copy(), self.cam.copy())
        self.there = (self.there | (self.ev >= THERE_AT)) & (self.ev > 0) & self.free
        self.gone = (self.gone | (self.ev <= GONE_AT)) & (self.ev < 0) & self.movable
        self.cam = (self.cam | (self.cev >= THERE_AT)) & (self.cev > 0) & self.free
        changed = int(sum((a != b).sum() for a, b in zip(before, (self.there, self.gone, self.cam))))
        self.dirty = self.dirty or changed > 0
        return changed

    def forget(self, now=None, older_than_s=None):
        """Rub out everything, or the THERE cells not looked at for older_than_s."""
        if self.geo is None:
            return 0
        old = np.ones(self.ev.shape, bool) if older_than_s is None else \
            (self.there | self.cam) & (now - self.seen > older_than_s)
        n = int((old & (self.there | self.gone | self.cam)).sum())
        self.ev[old], self.cev[old] = 0, 0
        self._read()
        self.dirty = self.dirty or n > 0
        return n

    # ------------------------------------------------------------------------------- reading --

    def compose(self, planner, value=70, camera_value=60):
        """The planner's map with the memory on it: GONE furniture free, THERE cells expensive
        (never 100: what she remembers does not forbid; what she sees does)."""
        if self.geo is None or planner.shape != self.ev.shape:
            return planner
        out = planner.copy()
        out[self.gone & (out >= CAMERA_OCC)] = 0
        out[self.cam & (out >= 0) & (out < camera_value)] = camera_value
        out[self.there & (out >= 0) & (out < value)] = value
        return out

    def overlay(self):
        """The memory alone: 100 THERE (lidar), 60 THERE (camera only), 0 GONE, -1 no news."""
        out = np.full(self.ev.shape, -1, np.int8)
        out[self.gone] = 0
        out[self.cam] = 60
        out[self.there] = 100
        return out

    def counts(self):
        return {'there': int(self.there.sum()), 'gone': int(self.gone.sum()), 'camera': int(self.cam.sum()),
                'scans': self.scans, 'doubts': self.doubts}

    # ---------------------------------------------------------------------------- the file --

    def save(self, path):
        if self.geo is None:
            return False
        tmp = path + '.tmp.npz'
        np.savez_compressed(tmp, geo=np.array(self.geo, float), ev=self.ev, cev=self.cev, seen=self.seen,
                            there=self.there, gone=self.gone, cam=self.cam)
        os.replace(tmp, path)
        self.dirty = False
        return True

    def load(self, path):
        """Memory from the file; the next set_base() moves it onto the house map as it is now."""
        try:
            with np.load(path) as f:
                g = f['geo']
                self.geo = (float(g[0]), float(g[1]), float(g[2]), int(g[3]), int(g[4]))
                self.ev, self.cev, self.seen = f['ev'].astype(np.int8), f['cev'].astype(np.int8), f['seen'].astype(np.float64)
                self.there, self.gone, self.cam = f['there'].astype(bool), f['gone'].astype(bool), f['cam'].astype(bool)
        except (OSError, KeyError, ValueError):
            return False
        h, w = self.ev.shape
        self.t_hit, self.t_pass, self.moving_until = (np.zeros((h, w), np.float64) for _ in range(3))
        self.free = self.movable = self.structure = np.zeros((h, w), bool)
        self.pieces = np.zeros((h, w), np.int32)
        return True


def scan_points(ranges, angle_min, angle_increment, range_min, pose):
    """A LaserScan in the map: (origin, hits within FAR_M, far points of longer rays). pose is
    the lidar's (x, y, yaw) on the map; yaw_sign -1 for a lidar mounted upside down is in pose[3]."""
    r = np.asarray(ranges, dtype=np.float64)
    a = angle_min + np.arange(len(r)) * angle_increment
    good = np.isfinite(r) & (r > max(range_min, 0.05))
    x, y, yaw = pose[0], pose[1], pose[2]
    flip = pose[3] if len(pose) > 3 else 1.0
    ang = yaw + flip * a
    near = good & (r <= FAR_M)
    long = good & (r > FAR_M)
    hits = np.stack([x + r[near] * np.cos(ang[near]), y + r[near] * np.sin(ang[near])], axis=1)
    far = np.stack([x + FAR_M * np.cos(ang[long]), y + FAR_M * np.sin(ang[long])], axis=1)
    return (x, y), hits, far


# ------------------------------------------------------------------------------------ the node --

def main(args=None):
    import array

    import rclpy
    import tf2_ros
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rcl_interfaces.msg import SetParametersResult
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import String
    from tf2_msgs.msg import TFMessage

    MAP_FRAME_CDR = b'\x04\x00\x00\x00map\x00'           # "map" as a CDR string: /tf messages without it are not opened

    class RecentMap(Node):
        def __init__(self):
            super().__init__('recent_map')
            p = self.declare_parameter
            self.file = os.path.expanduser(str(p('file', '~/maps/home.recent.npz').value))
            self.period = float(p('period_s', 1.0).value)
            self.value = int(p('recent_value', 70).value)
            self.camera_value = int(p('camera_value', 60).value)
            self.require_placed = bool(p('require_placed', True).value)
            self.forget_days = float(p('forget_days', 30.0).value)
            p('forget', False)
            self.mem = Recent()
            loaded = self.mem.load(self.file)
            latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.base = self.planner = None
            self.placed, self.last_scan, self.last_cam, self.last_pub = False, 0.0, 0.0, 0.0
            self.raw_tf = self.raw_odom = None
            self.tf = tf2_ros.Buffer()                   # fed by hand: a listener on /tf costs a fifth of a core
            self.out_pub = self.create_publisher(OccupancyGrid, str(p('planner_out', '/planner_map_recent').value), latched)
            self.overlay_pub = self.create_publisher(OccupancyGrid, 'recent_map', latched)
            self.moving_pub = self.create_publisher(OccupancyGrid, 'recent_map/moving', latched)
            self.state_pub = self.create_publisher(String, 'recent_map/state', latched)
            self.create_subscription(OccupancyGrid, str(p('map_topic', '/map').value), self.on_map, latched)
            self.create_subscription(OccupancyGrid, str(p('planner_in', '/planner_map').value), self.on_planner, latched)
            self.create_subscription(String, 'where_am_i/state', self.on_where, latched)
            self.create_subscription(LaserScan, str(p('scan_topic', '/scan').value), self.on_scan, qos_profile_sensor_data)
            camera = str(p('camera_topic', '/nvblox_node/map_grid').value)
            if camera:
                self.create_subscription(OccupancyGrid, camera, self.on_camera, latched)
            self.create_subscription(TFMessage, '/tf', self.on_tf_raw, QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE), raw=True)
            self.create_subscription(TFMessage, '/tf_static', self.on_tf_static, QoSProfile(
                depth=50, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.create_subscription(Odometry, str(p('odom_topic', '/odometry/filtered').value), self.on_odom_raw,
                                     qos_profile_sensor_data, raw=True)
            self.add_on_set_parameters_callback(self.on_params)
            self.create_timer(60.0, self.housekeeping)
            self.get_logger().info(f'recent map: {self.file} ' + ('read' if loaded else '(new)')
                                   + f'; written only when she is placed; the planner reads {self.out_pub.topic_name}')

        # ---- what comes in
        def on_map(self, m):
            grid = np.asarray(m.data, dtype=np.int8).reshape(m.info.height, m.info.width)
            self.mem.set_base(grid, m.info.resolution, m.info.origin.position.x, m.info.origin.position.y)
            self.base = m
            self.publish(force=True)

        def on_planner(self, m):
            self.planner = m
            self.publish(force=True)

        def on_where(self, m):
            try:
                self.placed = json.loads(m.data).get('state') == 'placed'
            except ValueError:
                self.placed = False

        def on_tf_raw(self, raw):
            if MAP_FRAME_CDR in raw:
                self.raw_tf = raw                        # opened only when a scan is taken

        def on_odom_raw(self, raw):
            self.raw_odom = raw

        def on_tf_static(self, m):
            for t in m.transforms:
                self.tf.set_transform_static(t, 'recent_map')

        def on_params(self, params):
            for q in params:
                if q.name == 'forget' and q.value:
                    n = self.mem.forget()
                    self.get_logger().info(f'forgotten: {n} cell(s) of memory rubbed out')
                    self.publish(force=True)
            return SetParametersResult(successful=True)

        def lidar_pose(self, frame):
            """The lidar on the map now: SLAM's map -> odom, the filter's odom -> base, the static rest."""
            if self.raw_odom is None:
                return None
            now = self.get_clock().now().to_msg()
            if self.raw_tf is not None:                  # (the simulator's map -> odom is a static one)
                for t in deserialize_message(self.raw_tf, TFMessage).transforms:
                    if t.header.frame_id.lstrip('/') == 'map':
                        t.header.stamp = now
                        self.tf.set_transform(t, 'recent_map')
            o = deserialize_message(self.raw_odom, Odometry)
            t = TransformStamped()
            t.header.stamp, t.header.frame_id, t.child_frame_id = now, o.header.frame_id, o.child_frame_id
            t.transform.translation.x, t.transform.translation.y = o.pose.pose.position.x, o.pose.pose.position.y
            t.transform.rotation = o.pose.pose.orientation
            self.tf.set_transform(t, 'recent_map')
            try:
                tr = self.tf.lookup_transform('map', frame, rclpy.time.Time()).transform
            except tf2_ros.TransformException:
                return None
            q = tr.rotation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            upside_down = (1 - 2 * (q.x * q.x + q.y * q.y)) < 0       # the lidar's z axis points down
            return (tr.translation.x, tr.translation.y, yaw, -1.0 if upside_down else 1.0)

        def on_scan(self, m):
            now = time.monotonic()
            if now - self.last_scan < self.period or self.base is None:
                return
            if self.require_placed and not self.placed:
                return                                   # not sure where she is: memory is not written
            pose = self.lidar_pose(m.header.frame_id)
            if pose is None:
                return
            self.last_scan = now
            origin, hits, far = scan_points(m.ranges, m.angle_min, m.angle_increment, m.range_min, pose)
            stamp = time.time()
            was_moving = bool(self.mem.moving(stamp).any())
            changed = self.mem.observe(origin, hits, stamp, far)
            if changed != 'doubt' and (was_moving or self.mem.moving(stamp).any()):
                self.publish()                           # (at most every 2 s: see publish)
            if changed == 'doubt':
                self.get_logger().warning('this scan runs through the house map\'s walls: left out (is she where the map says?)',
                                          throttle_duration_sec=30.0)
            elif changed:
                self.publish()

        def on_camera(self, m):
            now = time.monotonic()
            if now - self.last_cam < self.period or self.base is None or (self.require_placed and not self.placed):
                return
            self.last_cam = now
            grid = np.asarray(m.data, dtype=np.int8).reshape(m.info.height, m.info.width)
            if self.mem.observe_camera(grid, time.time()):
                self.publish()

        # ---- what goes out
        def publish(self, force=False):
            now = time.monotonic()
            if self.base is None or (not force and now - self.last_pub < 2.0):
                return                                   # the planner's costmap re-inflates the house on every map: not too often
            self.last_pub = now
            src = self.planner if self.planner is not None and len(self.planner.data) == len(self.base.data) else self.base
            grid = np.asarray(src.data, dtype=np.int8).reshape(src.info.height, src.info.width)
            moving = self.mem.moving(time.time())
            for pub, data in ((self.out_pub, self.mem.compose(grid, self.value, self.camera_value)), (self.overlay_pub, self.mem.overlay()),
                              (self.moving_pub, np.where(moving, 100, -1))):
                msg = OccupancyGrid()
                msg.header.frame_id, msg.header.stamp = src.header.frame_id or 'map', self.get_clock().now().to_msg()
                msg.info = src.info
                msg.data = array.array('b', data.astype(np.int8).tobytes())
                pub.publish(msg)
            self.state_pub.publish(String(data=json.dumps(dict(self.mem.counts(), moving=int(moving.sum()),
                                                               moved_sweeps=self.mem.moved_sweeps, placed=self.placed,
                                                               file=self.file))))

        def housekeeping(self):
            if self.forget_days > 0 and self.mem.forget(time.time(), self.forget_days * 86400.0):
                self.publish()
            if self.mem.dirty:
                try:
                    self.mem.save(self.file)
                except OSError as exc:
                    self.get_logger().warning(f'could not write {self.file}: {exc}', throttle_duration_sec=600.0)

    rclpy.init(args=args)
    node = RecentMap()
    try:
        from rclpy.experimental import EventsExecutor
        executor = EventsExecutor()
    except ImportError:
        from rclpy.executors import SingleThreadedExecutor
        executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            if node.mem.dirty:
                node.mem.save(node.file)
            node.destroy_node()
            rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass


if __name__ == '__main__':
    main()
