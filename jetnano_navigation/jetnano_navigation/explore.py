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

"""Explore: run around on what she sees. No goal except not hitting anything.

Steve, 2026-11-26 (Thanksgiving, guests asking what she can do): "an exploratory mode. Run
around, use her sensors and drive. No goals except don't hit anything."

    ros2 run jetnano_navigation mission_cmd explore [MINUTES] [--speed 0.30] [--leash 6]

That day a drive to the front door took 97 seconds and finding out where she was took most of
an hour: her map pose was confidently wrong (the dining room for her parking spot). So this
mode does not steer by the house map at all:

- What she steers by is Nav2's LOCAL costmap, a 4 m window round her in the odometry frame
  with the lidar's obstacles and the camera's (nvblox) on it, asked for a few times a second.
- Ten times a second she tries a fan of arcs (she cannot turn on the spot; the tightest is
  0.5 m), keeps those her outline can drive without touching an obstacle, and takes the one
  that is longest, least crowded, least of a swerve and leads somewhere she has not just been.
- Nothing ahead: she stops and backs out the way she came, along her own track (floor she
  has just driven, and the lidar sees behind her), until there is a way off it: an arc that
  turns her well aside and does not lead back to where she was stopped. In an open room that
  is a few centimetres; in a narrow aisle she reverses out of it like a car out of a lane
  (the second sim run: 34 nudges back and forth at the end of the kitchen's west aisle,
  where she has no room to turn). No track yet: a short arc back, the one that opens the most.
  Nothing behind either: she waits for whoever is in the way, then gives up.
- Her commands go in at the head of Nav2's own chain (cmd_vel_nav_raw -> velocity smoother ->
  near_cap -> collision monitor -> nav_translator -> twist_mux), so every layer that guards a
  lap guards this too, and the page's knob and the joystick still outrank her.
- The mission controller runs it (mission.py), so STOP, the safety gate's holds and "a
  person took the wheel" work as for a route.

Two fences, because the lidar and the camera see walls and furniture but not a step down
(the porch, the garage, the patio door):
- a leash: she stays within leash metres of where she started, measured by odometry. It pulls
  before it stops: from 60 % of its length the arcs that lead back in score better, so she
  turns round on open floor instead of running to its end (the first sim run did that: 31
  back-outs at the same spot, driving at the limit and backing off it);
- the house map, but only as a fence and only when she is sure of it (where_am_i "placed"
  and her start on mapped floor): she does not end an arc on floor the map does not know.
  Unsure of the map, the leash is short (LEASH_UNSURE_M) instead.

She remembers where she found nothing ahead (BLOCK_KEEP_S) and likes arcs that end near
such a spot less, so a dead end is not entered again and again.

Not driven on the floor yet (2026-11-26): unit tests and the simulator only.
"""

import math
import time

import numpy as np
from geometry_msgs.msg import Twist

LETHAL = 254                    # nav2 costmap: an obstacle's own cell
UNKNOWN = 255
# her outline, x forward, y left (nav2.yaml: 0.444 x 0.296 m tyre to tyre), with Nav2's 5 cm of
# padding and 3 cm more; and tight: 2 cm, for leaving a spot where the padded one already touches
PADDED = (0.222 + 0.08, 0.148 + 0.08)
TIGHT = (0.222 + 0.02, 0.148 + 0.02)
K_MAX = 1.0 / 0.50              # 1/m: the tightest arc she asks for (she turns in 0.40, measured 2026-09-27)
CURVES = tuple(round(K_MAX * i / 6.0, 4) for i in range(-6, 7))      # 13 arcs, straight in the middle
REVERSE_CURVES = (-K_MAX, -K_MAX / 2.0, 0.0, K_MAX / 2.0, K_MAX)
LOOK_M = 1.6                    # how far ahead an arc is tried (the window reaches 2 m)
STEP_M = 0.05
MIN_GO_M = 0.45                 # an arc shorter than this is no way to go
GO_AGAIN_M = 0.90               # backing out ends when this much opens ahead
BACK_M = 0.70                   # the longest back-out tried on an arc (no track to follow)
BACK_MIN_M = 0.20
RETREAT_MAX_M = 4.0             # the longest way back along her own track
TRAIL_STEP_M, TRAIL_MAX = 0.05, 300         # her track: a point every 5 cm, the last 15 m
AIM_BACK_M = 0.25               # backing along the track she aims at the point this far behind
WAY_OFF_RAD = 1.0               # an arc that turns her this much (57 deg) leads off the line she was stopped on
V_MAX, V_MIN, V_BACK = 0.30, 0.14, 0.13     # m/s; Nav2's laps cruise at 0.44, its BackUp at 0.10-0.15
PAUSE_S = 0.5                   # standing still between forward and reverse
WAIT_MAX_S = 25.0               # nothing ahead and nothing behind for this long: she gives up
RETRY_S = 8.0                   # ... trying a back-out again this often meanwhile
START_S = 6.0                   # no costmap or no pose in this long: she does not start
STALE_S = 1.0                   # a costmap or a pose older than this is not steered by
STALL_S = 4.0                   # asked to move this long without moving 5 cm: treated as blocked
LEASH_M = 6.0
LEASH_UNSURE_M = 3.0
LEASH_PULL = 0.6                # from this share of the leash on, heading further out costs
VISIT_CELL_M = 0.5
BLOCK_NEAR_M = 0.9              # an arc ending this near a remembered dead end is liked less
BLOCK_KEEP_S = 90.0
POLL_S = 0.3                    # the costmap is asked for this often


class Costs:
    """A costmap as Nav2 holds it (0-255, row = y): the cost at points, vectorised."""

    def __init__(self, data, res, ox, oy):
        self.data, self.res, self.ox, self.oy = data, float(res), float(ox), float(oy)
        self.h, self.w = data.shape

    @classmethod
    def from_msg(cls, cm):
        md = cm.metadata
        data = np.asarray(cm.data, dtype=np.uint8).reshape(md.size_y, md.size_x)
        return cls(data, md.resolution, md.origin.position.x, md.origin.position.y)

    def at(self, x, y, outside=0):
        c = np.floor((np.asarray(x) - self.ox) / self.res).astype(np.int64)
        r = np.floor((np.asarray(y) - self.oy) / self.res).astype(np.int64)
        ok = (c >= 0) & (c < self.w) & (r >= 0) & (r < self.h)
        out = np.full(c.shape, outside, dtype=np.int16)
        out[ok] = self.data[r[ok], c[ok]]
        return out


def outline(half, step=0.04):
    """Points round a rectangle of half-sizes (length, width), in her frame, and its middle."""
    hl, hw = half
    xs = np.arange(-hl, hl + 1e-9, step)
    ys = np.arange(-hw, hw + 1e-9, step)
    pts = [(x, hw) for x in xs] + [(x, -hw) for x in xs] + [(hl, y) for y in ys] + [(-hl, y) for y in ys] + [(0.0, 0.0)]
    return np.array(pts)


OUT_PADDED, OUT_TIGHT = outline(PADDED), outline(TIGHT)


def arc(k, length, step=STEP_M):
    """Her poses (x, y, heading) along an arc of curvature k from where she stands, every step
    metres, in her own frame; a negative length is driven backwards."""
    n = int(round(abs(length) / step))
    s = np.arange(1, n + 1) * step * (1.0 if length >= 0 else -1.0)
    if abs(k) < 1e-6:
        return np.stack([s, np.zeros(n), np.zeros(n)], axis=1)
    return np.stack([np.sin(k * s) / k, (1.0 - np.cos(k * s)) / k, k * s], axis=1)


def moved(pose, k, length):
    """Where she is after driving length metres (negative: backwards) on an arc of curvature k."""
    x, y, th = pose
    if abs(length) < 1e-9:
        return pose
    if abs(k) < 1e-6:
        dx, dy, dth = length, 0.0, 0.0
    else:
        dx, dy, dth = math.sin(k * length) / k, (1.0 - math.cos(k * length)) / k, k * length
    return (x + math.cos(th) * dx - math.sin(th) * dy, y + math.sin(th) * dx + math.cos(th) * dy, th + dth)


def touching(costs, pose, shape):
    """Does her outline touch an obstacle's cell where she stands?"""
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    return bool((costs.at(x + c * shape[:, 0] - s * shape[:, 1], y + s * shape[:, 0] + c * shape[:, 1]) == LETHAL).any())


def free_length(costs, pose, k, length, shape=OUT_PADDED):
    """(metres she can drive along the arc before her outline touches an obstacle, the mean cost
    under her middle over that stretch on Nav2's 0-253 scale). length < 0: backwards."""
    x, y, th = pose
    a = arc(k, length)
    if not len(a):
        return 0.0, 0.0
    c, s = math.cos(th), math.sin(th)
    ax, ay, ath = x + c * a[:, 0] - s * a[:, 1], y + s * a[:, 0] + c * a[:, 1], th + a[:, 2]
    ca, sa = np.cos(ath)[:, None], np.sin(ath)[:, None]
    px = ax[:, None] + ca * shape[None, :, 0] - sa * shape[None, :, 1]
    py = ay[:, None] + sa * shape[None, :, 0] + ca * shape[None, :, 1]
    hit = (costs.at(px, py) == LETHAL).any(axis=1)
    first = int(np.argmax(hit)) if hit.any() else len(a)
    mid = costs.at(ax[:first], ay[:first]).astype(float)
    mid[mid >= UNKNOWN] = 0.0
    return first * STEP_M, float(mid.mean()) if first else 253.0


def speed_for(free, k, v_max=V_MAX):
    """Slower on a short arc and on a tight one."""
    v = V_MIN + (v_max - V_MIN) * min(1.0, max(0.0, (free - MIN_GO_M) / (LOOK_M - MIN_GO_M)))
    return max(V_MIN, min(v, v_max - 0.08 * abs(k) / K_MAX))


def choose(costs, pose, last_k=0.0, visited=None, allowed=None, shape=OUT_PADDED):
    """The arc to drive, (k, free metres, score), or None when none is worth driving.

    visited(x, y) -> how little she wants to end up there (0 = gladly; been there lately, far out
    on the leash, a dead end she remembers); allowed(x, y) -> may she go there at all (the end of
    the leash, the house map's known floor)."""
    best = None
    for k in CURVES:
        free, crowd = free_length(costs, pose, k, LOOK_M, shape)
        if free < MIN_GO_M:
            continue
        ex, ey, _ = moved(pose, k, max(MIN_GO_M, free - 0.30))       # where the arc leaves her, short of the obstacle
        if allowed is not None and not allowed(ex, ey):
            continue
        score = (free / LOOK_M - 0.5 * crowd / 253.0 - 0.12 * abs(k) / K_MAX
                 - 0.30 * abs(k - last_k) / (2.0 * K_MAX) - (visited(ex, ey) if visited else 0.0))
        if best is None or score > best[2]:
            best = (k, free, score)
    return best


def choose_reverse(costs, pose, forward=None, shape=OUT_TIGHT):
    """The way to back out, (k, metres, floor it opens ahead), or None: the reverse arc after
    which she has the best way forward. forward(pose) -> choose()'s answer from there, with the
    run's fences and dislikes; a back-out that turns her is preferred to one that does not, so
    she does not drive straight back to where she was."""
    forward = forward or (lambda end: choose(costs, end))
    best, best_value = None, None
    for k in REVERSE_CURVES:
        free, _ = free_length(costs, pose, k, -BACK_M, shape)
        if free < BACK_MIN_M:
            continue
        d = min(free - 0.05, 0.60)
        pick = forward(moved(pose, k, -d))
        value = (pick[2] if pick is not None else -1.0) + 0.05 * d + 0.10 * abs(k) / K_MAX
        if best is None or value > best_value:
            best, best_value = (k, d, pick[1] if pick is not None else 0.0), value
    return best


def curvature_to(pose, x, y):
    """The arc from her pose through the point (x, y), ahead of her or behind: its curvature,
    held to what she can steer."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    tx, ty = c * (x - pose[0]) + s * (y - pose[1]), -s * (x - pose[0]) + c * (y - pose[1])
    d2 = tx * tx + ty * ty
    return 0.0 if d2 < 1e-6 else max(-K_MAX, min(K_MAX, 2.0 * ty / d2))


def way_off(costs, pose, blocks=(), allowed=None):
    """An arc that takes her off the line she was stopped on, (k, free), or None: GO_AGAIN_M of
    it free, turning her WAY_OFF_RAD or more, ending on allowed floor and not near a dead end."""
    best = None
    for k in CURVES:
        free, _ = free_length(costs, pose, k, LOOK_M)
        run = free - 0.30
        if free < GO_AGAIN_M or abs(k) * run < WAY_OFF_RAD:
            continue
        ex, ey, _ = moved(pose, k, run)
        if allowed is not None and not allowed(ex, ey):
            continue
        if any(math.hypot(ex - b[0], ey - b[1]) < BLOCK_NEAR_M for b in blocks):
            continue
        if best is None or free - 0.2 * abs(k) / K_MAX > best[1] - 0.2 * abs(best[0]) / K_MAX:
            best = (k, free)
    return best


class Visits:
    """Where she has been lately, in half-metre squares of the odometry frame."""

    def __init__(self, cell=VISIT_CELL_M):
        self.cell, self.n, self.last = cell, {}, None

    def key(self, x, y):
        return (int(math.floor(x / self.cell)), int(math.floor(y / self.cell)))

    def here(self, x, y):
        k = self.key(x, y)
        if k != self.last:
            self.n[k] = self.n.get(k, 0) + 1
            self.last = k

    def __call__(self, x, y):
        return min(self.n.get(self.key(x, y), 0), 4) / 4.0


def leash_pull(d_start, d_end, leash):
    """0..1: how much the leash holds against an arc from d_start to d_end metres from where she
    started. Nothing inside LEASH_PULL of its length or on the way back in; 1 at its end."""
    if d_end <= d_start or d_end <= LEASH_PULL * leash:
        return 0.0
    return min(1.0, (d_end - LEASH_PULL * leash) / ((1.0 - LEASH_PULL) * leash))


def to_map(odom_pose, map_pose, x, y):
    """A point of the odometry frame on the map, from her pose in both."""
    ox, oy, oth = odom_pose
    mx, my, mth = map_pose
    d = mth - oth
    c, s = math.cos(d), math.sin(d)
    return mx + c * (x - ox) - s * (y - oy), my + s * (x - ox) + c * (y - oy)


class ExploreRun:
    """One explore, from the first costmap to the result line.

    The controller (mission.Mission) provides: explore_pub (Twist on cmd_vel_nav_raw),
    local_costmap_cli and house_cli (GetCostmap: the local costmap, the planner's house map),
    costmap_request(), odom_pose(), map_pose(), placed() and create_timer(); it calls start(), tick(now, lock, cmds), hold(), resume(), abandon() and
    reads .phase, .done, .outcome, .line, .feedback(), as for a route (route_run.RouteRun)."""

    def __init__(self, node, seconds, say, speed=V_MAX, leash=None, clock=time.monotonic):
        self.node, self.seconds, self.say, self.clock = node, float(seconds), say, clock
        self.v_max = max(V_MIN, min(float(speed), 0.44))
        self.leash = None if leash is None else float(leash)
        self.phase, self.done, self.outcome, self.line = 'starting', False, None, ''
        self.pending = []                    # a route's waypoints to go; the controller's resume line counts them
        self.doing = 'starting'              # forward | pausing | backing | waiting
        self.t0 = clock()
        self.costs, self.costs_at, self.poll_at, self.poll = None, None, 0.0, None
        self.house, self.house_ask, self.house_asked, self.fence = None, None, False, False
        self.home = None                     # where she started, odometry frame
        self.k, self.v = 0.0, 0.0            # the arc in hand and the speed asked
        self.visits = Visits()
        self.metres, self.backs, self.waits = 0.0, 0, 0
        self.last_pose = None
        self.until, self.then = 0.0, None    # a pause's end and what follows it
        self.back = None                     # ('arc', k, metres) or ('trail',): the back-out in hand
        self.back_m = 0.0                    # how far this back-out has gone
        self.failed_backs = 0                # back-outs in a row that went nowhere
        self.trail = []                      # her track going forward, odometry frame: the way back out
        self.wait_since, self.retry_at = None, 0.0
        self.stall = None                    # (since, pose) while she is asked to move
        self.timer = None
        self.bumped, self.force_back = False, False      # the motion check locked her: back out, do not push again
        self.blocks = []                     # (x, y, when): where she found nothing ahead
        self.frame = None                    # (odometry pose, map pose) of this cycle, for the map's fence

    # ------------------------------------------------------------------ the controller's calls --

    def start(self):
        self.node.tf_on()
        self.timer = self.node.create_timer(0.1, self._drive)
        self.say(f'explore for {self.seconds:.0f} s at up to {self.v_max:.2f} m/s: no goal, the local costmap decides')

    def tick(self, now, lock, cmds):
        """The controller's tick (4 times a second): only the ends that are not the drive loop's."""
        if lock and self.phase == 'driving':
            self.bumped = True                           # she pushed at something no sensor saw
        if not self.done and self.clock() - self.t0 > self.seconds and self.phase != 'held':
            self._finish('SUCCEEDED', 'time is up')

    def hold(self):
        """The safety gate stopped her: nothing is asked of the wheels until resume()."""
        if self.done:
            return
        self.phase, self.doing, self.back, self.stall = 'held', 'held', None, None
        self._stop()

    def resume(self):
        if self.done:
            return
        self.phase, self.doing, self.wait_since = 'driving', 'pausing', None
        self.until, self.then = self.clock() + PAUSE_S, 'forward'
        self.force_back, self.bumped = self.bumped, False

    def abandon(self, note):
        self._finish('CANCELED', note)

    def feedback(self):
        fb = {'doing': self.doing, 'metres': round(self.metres, 1), 'backs': self.backs,
              'left_s': round(max(0.0, self.seconds - (self.clock() - self.t0)))}
        if self.last_pose is not None and self.home is not None:
            fb['from_start_m'] = round(math.hypot(self.last_pose[0] - self.home[0], self.last_pose[1] - self.home[1]), 1)
        return fb

    # ---------------------------------------------------------------------------- the drive loop --

    def _drive(self):
        """Ten times a second: ask for the costmap, look where she is, choose, command."""
        if self.done:
            return
        now = self.clock()
        self._poll(now)
        pose = self.node.odom_pose()
        if self.phase == 'held':
            return
        if self.phase == 'starting':
            house_known = self.house is not None or (self.house_asked and self.house_ask is None) or now - self.t0 > 2.5
            if self.costs is not None and pose is not None and house_known:
                self._begin(pose)
            elif now - self.t0 > START_S:
                self._finish('REFUSED', 'no local costmap' if self.costs is None else 'no odometry pose')
            return
        if pose is None or self.costs is None or now - self.costs_at > STALE_S:
            self._stop()                                 # blind: nothing asked; the wait counts
            self._waiting(now, 'no fresh costmap or pose')
            return
        self._track(pose)
        mp = self.node.map_pose() if self.fence else None
        self.frame = (pose, mp) if mp is not None else None      # her pose in both frames, this cycle
        if self.doing == 'pausing':
            self._stop()
            if now >= self.until:
                self.doing = self.then
            return
        if self.doing == 'backing':
            self._backing(now, pose)
            return
        self._forward(now, pose)

    def _begin(self, pose):
        self.home, self.last_pose = pose, pose
        placed, mp = self.node.placed(), self.node.map_pose()
        if self.house is not None and placed and mp is not None and self._known_floor(mp[0], mp[1]):
            self.fence = True
        if self.leash is None:
            self.leash = LEASH_M if self.fence else LEASH_UNSURE_M
        self.say('fences: ' + ('the house map\'s known floor and ' if self.fence else
                               'not sure of the map, so only ') + f'a leash of {self.leash:.0f} m from here')
        self.phase, self.doing = 'driving', 'forward'

    def _forward(self, now, pose):
        shape = OUT_TIGHT if touching(self.costs, pose, OUT_PADDED) else OUT_PADDED      # leaving a tight spot
        self.blocks = [b for b in self.blocks if now - b[2] < BLOCK_KEEP_S]
        pick = None if self.force_back else self._pick(pose, self.k, shape)
        if pick is None or self._stalled(now, pose):
            self._stop()
            self.stall, self.force_back = None, False
            if self.failed_backs >= 2:                   # ahead no, behind no, twice: whoever it is must move
                self._waiting(now, 'nothing free ahead or behind')
                return
            if len(self.trail) * TRAIL_STEP_M >= 0.30:
                self.back, how = ('trail',), 'backing out along her track until there is a way off it'
            else:
                back = choose_reverse(self.costs, pose, lambda end: self._pick(end, 0.0, OUT_PADDED))
                if back is None:
                    self._waiting(now, 'nothing free ahead or behind')
                    return
                self.back, how = ('arc', back[0], back[1]), f'backing out {back[1]:.2f} m, which opens {back[2]:.1f} m'
            ahead = moved(pose, 0.0, 0.6)
            self.blocks.append((ahead[0], ahead[1], now))
            self.backs += 1
            self.back_m = 0.0
            self.doing, self.until, self.then = 'pausing', now + PAUSE_S, 'backing'
            self.say(f'  {now - self.t0:5.1f} s  nothing ahead at ({pose[0]:+.2f}, {pose[1]:+.2f}): {how}')
            return
        self.failed_backs = 0
        self.wait_since, self.doing = None, 'forward'
        self.k, free = pick[0], pick[1]
        self.v = speed_for(free, self.k, self.v_max if shape is OUT_PADDED else V_MIN)
        self._command(self.v, self.v * self.k)

    def _backing(self, now, pose):
        """Backwards, on an arc or along her own track, until there is a way off the line she was
        stopped on (or the back-out's length is done, or something is behind her)."""
        off = way_off(self.costs, pose, self.blocks, lambda x, y: self._allowed(pose, x, y)) if self.back_m >= 0.15 else None
        k, far = 0.0, RETREAT_MAX_M
        if self.back[0] == 'arc':
            k, far = self.back[1], self.back[2]
        else:
            while self.trail and math.hypot(self.trail[-1][0] - pose[0], self.trail[-1][1] - pose[1]) < AIM_BACK_M:
                x, y = self.trail.pop()
                if len(self.trail) % 10 == 0:            # every half metre of the way out: a dead end too
                    self.blocks.append((x, y, now))
            if self.trail:
                k = curvature_to(pose, *self.trail[-1])
            else:                                        # the track is used up: an arc back from here, if there is one
                back = None if off is not None else choose_reverse(self.costs, pose, lambda end: self._pick(end, 0.0, OUT_PADDED))
                if back is None:
                    far = 0.0
                else:
                    self.back, self.back_m = ('arc', back[0], back[1]), 0.0
                    k, far = back[0], back[1]
        free, _ = free_length(self.costs, pose, k, -0.25, OUT_TIGHT)
        if off is not None or self.back_m >= far or free < 0.10 or self._stalled(now, pose):
            self._stop()
            self.failed_backs = self.failed_backs + 1 if self.back_m < 0.05 else 0
            self.k = off[0] if off is not None else 0.0  # the way off is the arc she takes next
            self.back, self.stall = None, None
            self.doing, self.until, self.then = 'pausing', now + PAUSE_S, 'forward'
            return
        self._command(-V_BACK, -V_BACK * k)

    def _waiting(self, now, why):
        """Nothing she can do: stand, try a back-out again every RETRY_S, give up after WAIT_MAX_S
        (counted from the first wait until she drives forward again)."""
        if self.doing != 'waiting':
            self.doing, self.retry_at = 'waiting', now + RETRY_S
            if self.wait_since is None:
                self.wait_since = now
                self.waits += 1
                self.say(f'  {now - self.t0:5.1f} s  waiting: {why}')
        if now - self.wait_since > WAIT_MAX_S:
            self._finish('STUCK', f'{why} for {WAIT_MAX_S:.0f} s')
        elif now >= self.retry_at:
            self.failed_backs, self.retry_at = 0, now + RETRY_S

    def _stalled(self, now, pose):
        """Asked to move for STALL_S without moving 5 cm (a thing no sensor saw, or the monitor's stop)."""
        if self.stall is None:
            self.stall = (now, pose)
            return False
        since, at = self.stall
        if math.hypot(pose[0] - at[0], pose[1] - at[1]) > 0.05:
            self.stall = (now, pose)
            return False
        return now - since > STALL_S

    # ------------------------------------------------------------------------------ the fences --

    def _known_floor(self, mx, my):
        """Floor the house map knows and holds free: not unmapped, not a wall, not a keep-out box."""
        return int(self.house.at(mx, my, outside=UNKNOWN)) < LETHAL - 1

    def _from_home(self, x, y):
        return math.hypot(x - self.home[0], y - self.home[1])

    def _allowed(self, pose, x, y):
        """May an arc from pose end at (x, y)? Not past the leash (unless that is the way back
        in), not off the floor the house map knows."""
        if self._from_home(x, y) > self.leash and self._from_home(x, y) > self._from_home(pose[0], pose[1]):
            return False
        if self.fence and self.frame is not None:
            return self._known_floor(*to_map(self.frame[0], self.frame[1], x, y))
        return True

    def _dislike(self, pose, x, y):
        """How little she wants an arc from pose to end at (x, y): been there, far out, a dead end."""
        near_block = any(math.hypot(x - b[0], y - b[1]) < BLOCK_NEAR_M for b in self.blocks)
        return (0.35 * self.visits(x, y) + 0.8 * leash_pull(self._from_home(pose[0], pose[1]), self._from_home(x, y), self.leash)
                + (0.6 if near_block else 0.0))

    def _pick(self, pose, last_k, shape):
        """choose() from pose with this run's fences and dislikes."""
        return choose(self.costs, pose, last_k, lambda x, y: self._dislike(pose, x, y),
                      lambda x, y: self._allowed(pose, x, y), shape)

    # --------------------------------------------------------------------------------- plumbing --

    def _poll(self, now):
        """The local costmap a few times a second; the house map's known floor once."""
        if self.poll is not None and self.poll.done():
            res, self.poll = self.poll.result(), None
            if res is not None:
                self.costs, self.costs_at = Costs.from_msg(res.map), now
        if self.poll is None and now >= self.poll_at and self.node.local_costmap_cli.service_is_ready():
            self.poll = self.node.local_costmap_cli.call_async(self.node.costmap_request())
            self.poll_at = now + POLL_S
        if not self.house_asked and self.node.house_cli.service_is_ready():
            self.house_ask, self.house_asked = self.node.house_cli.call_async(self.node.costmap_request()), True   # once
        if self.house_ask is not None and self.house_ask.done():
            res, self.house_ask = self.house_ask.result(), None
            if res is not None:
                self.house = Costs.from_msg(res.map)

    def _track(self, pose):
        step = 0.0 if self.last_pose is None else math.hypot(pose[0] - self.last_pose[0], pose[1] - self.last_pose[1])
        self.metres += step
        self.last_pose = pose
        self.visits.here(pose[0], pose[1])
        if self.doing == 'backing':
            self.back_m += step
        elif self.doing == 'forward' and self.v > 0.0 and (
                not self.trail or math.hypot(pose[0] - self.trail[-1][0], pose[1] - self.trail[-1][1]) >= TRAIL_STEP_M):
            self.trail.append((pose[0], pose[1]))        # only what she drove forwards is a way back
            del self.trail[:-TRAIL_MAX]

    def _command(self, v, w):
        m = Twist()
        m.linear.x, m.angular.z = float(v), float(w)
        self.node.explore_pub.publish(m)

    def _stop(self):
        self.v = 0.0
        self._command(0.0, 0.0)

    def _finish(self, outcome, note):
        if self.done:
            return
        self._stop()
        if self.timer is not None:
            self.timer.cancel()
            self.node.destroy_timer(self.timer)
            self.timer = None
        self.node.tf_off()
        self.done, self.outcome, self.phase, self.doing = True, outcome, 'done', 'done'
        self.line = (f'result {outcome} after {self.clock() - self.t0:.1f} s; {note}; explored {self.metres:.1f} m, '
                     f'{self.backs} back-out(s), {self.waits} wait(s)')
        self.say(self.line)
