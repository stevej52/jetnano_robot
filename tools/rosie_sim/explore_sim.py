#!/usr/bin/env python3
"""Explore (jetnano_navigation/explore.py) in the simulator: what the mission controller gives an
ExploreRun, given here by a small node, with her track, the sim's bump count and the story saved.

    source env.sh
    python3 near_cap.py --ros-args -p use_sim_time:=true -r cmd_vel_nav_smoothed:=cmd_vel_smoothed &
    PYTHONPATH=<dir with jetnano_navigation/explore.py> python3 explore_sim.py SECONDS X Y HEADING_DEG OUT.json [--unsure]

The sim's Nav2 chain has no remaps: her commands go in on cmd_vel (the velocity smoother's input),
where Rosie's go in on cmd_vel_nav_raw. --unsure: as if where_am_i had not placed her (leash only).
"""
import json
import math
import sys
import time

import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.srv import GetCostmap
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import String

from jetnano_navigation.explore import ExploreRun


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Harness(Node):
    def __init__(self, unsure):
        super().__init__('explore_sim', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.explore_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.local_costmap_cli = self.create_client(GetCostmap, '/local_costmap/get_costmap')
        self.house_cli = self.create_client(GetCostmap, '/global_costmap/get_static_layer')
        self.tele = self.create_publisher(PoseStamped, '/sim/teleport', 10)
        self.tf_buf = tf2_ros.Buffer()
        self.tf_lis = tf2_ros.TransformListener(self.tf_buf, self)
        self.unsure, self.stats, self.lines, self.track = unsure, {}, [], []
        self.create_subscription(String, '/sim/stats', lambda m: setattr(self, 'stats', json.loads(m.data)), 10)
        self.steady = Clock(clock_type=ClockType.STEADY_TIME)

    def create_timer(self, period, callback, *a, **kw):          # the wall clock, as on Rosie
        return super().create_timer(period, callback, clock=self.steady)

    def tf_on(self):
        pass

    def tf_off(self):
        pass

    def costmap_request(self):
        return GetCostmap.Request()

    def placed(self):
        return not self.unsure

    def _pose(self, parent, child):
        try:
            if not self.tf_buf.can_transform(parent, child, rclpy.time.Time()):
                return None
            t = self.tf_buf.lookup_transform(parent, child, rclpy.time.Time()).transform
        except tf2_ros.TransformException:
            return None
        return (t.translation.x, t.translation.y, yaw(t.rotation))

    def odom_pose(self):
        return self._pose('odom', 'base_link') or self._pose('odom', 'base_footprint')

    def map_pose(self):
        return self._pose('map', 'base_footprint')

    def say(self, line):
        self.lines.append(line)
        print(line, flush=True)


def main():
    seconds, x, y, h = (float(v) for v in sys.argv[1:5])
    out = sys.argv[5]
    rclpy.init()
    n = Harness('--unsure' in sys.argv)
    end = time.monotonic() + 3.0
    while time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=0.1)
    p = PoseStamped()
    p.header.frame_id = 'map'
    p.pose.position.x, p.pose.position.y = x, y
    p.pose.orientation.z, p.pose.orientation.w = math.sin(math.radians(h) / 2), math.cos(math.radians(h) / 2)
    n.tele.publish(p)
    end = time.monotonic() + 3.0
    while time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=0.1)
    bumps0 = n.stats.get('bumps', 0)
    run = ExploreRun(n, seconds, n.say)
    run.start()
    last = 0.0
    while rclpy.ok() and not run.done:
        rclpy.spin_once(n, timeout_sec=0.05)
        now = time.monotonic()
        if now - last >= 0.25:
            last = now
            run.tick(now, False, [])
            mp = n.map_pose()
            if mp is not None:
                n.track.append([round(now - run.t0, 1), round(mp[0], 3), round(mp[1], 3), round(math.degrees(mp[2]), 0), run.doing])
    for _ in range(10):
        rclpy.spin_once(n, timeout_sec=0.1)
    res = {'outcome': run.outcome, 'line': run.line, 'metres': round(run.metres, 2), 'backs': run.backs, 'waits': run.waits,
           'bumps': n.stats.get('bumps', 0) - bumps0, 'last_bump': n.stats.get('last_bump'), 'fence': run.fence,
           'leash': run.leash, 'lines': n.lines, 'track': n.track}
    json.dump(res, open(out, 'w'))
    print(json.dumps({k: v for k, v in res.items() if k not in ('lines', 'track')}), flush=True)
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
