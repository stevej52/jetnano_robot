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

"""The mission controller: the one node that talks to Nav2.

    ros2 topic pub --once /mission/command std_msgs/String '{data: "{\\"do\\": \\"goal\\", \\"x\\": 2.0, \\"y\\": -2.0}"}'
    ros2 topic echo /mission/status      {"mission": "goal", "phase": "driving", "goal": "a1b2...", "since_s": 4.2,
                                          "feedback": {"dist_m": 3.1, "left": 1, "x": .., "y": .., "h_deg": ..},
                                          "held": null | {"since_s": 12, "why": "STOP on the page"}, "gate": "ok"}
    ros2 topic echo /mission/log         what nav_route printed: a line a second, waypoints passed, detours, pictures
    ros2 topic echo /mission/result      one line per finished mission, as nav_goal / nav_route printed it
    ros2 run jetnano_navigation mission_cmd goal X Y H [TIMEOUT]   (a client that waits and prints)
    ros2 run jetnano_navigation mission_cmd route X Y H  X Y H ... [--timeout S]

Commands (JSON on /mission/command):
    {"do": "goal", "x", "y", "heading_deg", "timeout_s": 45, "planner": "GridBased", "id": "abcd1234"}
        since 2026-10-05 a goal is run as a ONE-WAYPOINT ROUTE (any arrival heading on the "Through"
        planner, the route's rescue, the stall rule, 300 s) unless "exact": true or "planner":
        "GridBased" asks for the old exact-heading goal (house-tour sim: stuck 13-22 -> 2-3 of 199)
    {"do": "route", "waypoints": [[x, y, heading_deg], ...], "timeout_s": 300}     (route_run.RouteRun)
    {"do": "explore", "seconds": 180, "speed": 0.30, "leash_m": 6}     (explore.ExploreRun, 2026-11-26)
        no goal: she runs around on the local costmap and hits nothing; Nav2 plans nothing
    {"do": "cancel"}      {"do": "resume"}      {"do": "status"}

Until 2026-10-02 every script (nav_goal, nav_route, nav_park, meet, battery_home) opened its
own Nav2 connection; nobody held the list of accepted goals, a safety stop cancelled the one
action it knew about, and the parker could start on top of a lap. This node owns the Nav2
action clients and the goal ids, and it is the one the safety gate (safety_gate.py) talks to:
  gate stopped/inhibited while a mission runs -> cancel what it owns, wait for Nav2 to confirm,
      hold with the reason;
  gate ok/degraded again -> resume on its own if the hold lasted under resume_within_s (30),
      else stay held and say "resume to continue" (Steve's choice, 2026-10-02).
Step 1: goal, route, cancel, resume, status, the gate. Step 2 (route_run.py): nav_route's
stretches, detour guard and pictures run in here; drive.sh sends the lap through mission_cmd.
Step 3: nav_park's arcs move in next; until then the scripts keep working beside it.
"""

import json
import math
import sys
import time
import uuid

import rclpy
import tf2_ros
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PointStamped, PoseStamped, Twist
from nav2_msgs.action import NavigateThroughPoses, NavigateToPose
from action_msgs.srv import CancelGoal
from nav2_msgs.srv import ClearEntireCostmap, GetCostmap
from rcl_interfaces.msg import Parameter, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.action import ActionClient

from jetnano_bringup.quiet_node import QuietNode
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger

from jetnano_navigation.explore import ExploreRun
from jetnano_navigation.nav_goal import yaw
from jetnano_navigation.nav_route import pose_msg
from jetnano_navigation.route_run import RouteRun

STATUS_NAMES = {GoalStatus.STATUS_SUCCEEDED: 'SUCCEEDED', GoalStatus.STATUS_ABORTED: 'ABORTED',
                GoalStatus.STATUS_CANCELED: 'CANCELED'}
DRIVING = ('sending', 'driving', 'cancelling', 'rescue retrace', 'rescue ask', 'rescue wait')   # phases the gate can hold
PERMIT_MAX_AGE_S = 2.0     # a gate verdict older than this is no permission (the gate died, or stalled)
CMD_HISTORY_MAX = 4000     # driver commands kept for a route's result line (~40 s at 100 Hz)
PERSON_MIN_LIN = 0.02      # m/s: a page/joystick command at least this big is a person driving her
PERSON_MIN_ANG = 0.05      # rad/s


def resume_policy(held_s, resume_within_s=30.0):
    """After the gate permits again: 'resume' if the hold was short, else 'ask'."""
    return 'resume' if held_s <= resume_within_s else 'ask'


def remaining_route(waypoints, left):
    """The waypoints still to go, from Nav2's number_of_poses_remaining."""
    if left is None or left <= 0 or left > len(waypoints):
        return list(waypoints)
    return list(waypoints[len(waypoints) - left:])


class Mission(QuietNode):

    def __init__(self):
        super().__init__('mission')
        self.declare_parameter('resume_within_s', 30.0)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.to_pose = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.through = ActionClient(self, NavigateThroughPoses, 'navigate_through_poses')
        self.planner_pub = self.create_publisher(String, 'planner_selector', latched)
        self.goal_pub = self.create_publisher(PoseStamped, 'nav_helper/goal', 10)    # nav_helper watches the goal
        self.status_pub = self.create_publisher(String, 'mission/status', latched)
        self.log_pub = self.create_publisher(String, 'mission/log', 50)
        self.result_pub = self.create_publisher(String, 'mission/result', 10)
        self.create_subscription(String, 'mission/command', self._on_command, 10)
        self.create_subscription(String, 'safety/state', self._on_gate, latched)
        self.create_subscription(Twist, 'cmd_vel_nav', self._on_cmd, 20)
        self.create_subscription(Bool, 'e_stop_motion', lambda m: setattr(self, 'lock', m.data), 10)
        # a person driving her (the page's knob, the joystick) ends the mission: drive 41 (2026-10-06)
        # Steve drove her back to the start while the rescue waited on Claude, and when that wait
        # ran out the route carried on from there with nobody having said go
        for topic in ('cmd_vel_web', 'cmd_vel_teleop'):
            self.create_subscription(Twist, topic, lambda m, t=topic: self._on_person(t, m), 10)
        self.costmap_cli = self.create_client(GetCostmap, '/global_costmap/get_costmap')
        self.clear_clis = [self.create_client(ClearEntireCostmap, name) for name in
                           ('/global_costmap/clear_entirely_global_costmap', '/local_costmap/clear_entirely_local_costmap')]
        self.snap_cli = self.create_client(Trigger, '/nav_helper/snapshot')
        # explore (explore.ExploreRun): her own commands at the head of Nav2's chain, the local
        # costmap she steers by, and the planner's house map as a fence when she is sure of it
        self.explore_pub = self.create_publisher(Twist, 'cmd_vel_nav_raw', 10)
        self.local_costmap_cli = self.create_client(GetCostmap, '/local_costmap/get_costmap')
        self.house_cli = self.create_client(GetCostmap, '/global_costmap/get_static_layer')
        self.where = None                # where_am_i's verdict (dict)
        self.create_subscription(String, 'where_am_i/state', self._on_where, latched)
        # the rescue's helpers (route_run): back out along her track, ask the model upstairs, speak
        self.retrace_cli = self.create_client(Trigger, '/nav_helper/retrace')
        self.ask_cli = self.create_client(Trigger, '/nav_helper/ask')
        self.helper_params = self.create_client(SetParameters, '/nav_helper/set_parameters')
        self.speak_pub = self.create_publisher(String, 'speak', 10)
        self.mood_pub = self.create_publisher(String, 'say', 10)        # a mood for the sounds node
        # where she bumped into something (route_run): grid_to_points keeps it on the planner's map
        self.bump_pub = self.create_publisher(PointStamped, 'bump', 10)
        # the parking server (nav_park --serve): a lap's end is handed to it, rolling
        self.park_pub = self.create_publisher(String, 'park/command', 10)
        self.create_subscription(String, 'park/log', lambda m: self._park_msg('on_park_log', m), 50)
        self.create_subscription(String, 'park/result', lambda m: self._park_msg('on_park_result', m), 10)
        self.tf_buf = None               # a TF listener only while a route runs: /tf at 110 Hz
        self.tf_lis = None               # cost this idle controller 20 % of a core (2026-10-03)
        self.gate = None                 # the gate's latest verdict (dict)
        self.active = None               # the mission in hand (dict), or None
        self.held = None                 # {'since': monotonic, 'why': str, 'mission': dict} while stopped by the gate
        self.lock = None                 # the motion check's lock (e_stop_motion)
        self.gate_at = None              # when the gate's verdict arrived (monotonic)
        self.queued = None               # a goal/route that waits for the current mission's cancel to confirm
        # Nav2 may still hold a goal from a controller that died (review 2026-10-03): cancel
        # everything it has, once, when the servers are there
        self.cancel_all = [self.create_client(CancelGoal, '/navigate_to_pose/_action/cancel_goal'),
                           self.create_client(CancelGoal, '/navigate_through_poses/_action/cancel_goal')]
        self.cancel_all_timer = self.create_timer(2.0, self._cancel_leftovers)
        self.cmds = []                   # (throttle, steer) the driver got since the last tick
        self.create_timer(0.25, self._tick)
        self.get_logger().info('mission controller: goal / route / explore / cancel / resume on /mission/command; the safety gate is obeyed')

    # ------------------------------------------------------------- services --
    # what a route run (route_run.RouteRun) or an explore (explore.ExploreRun) asks of the node

    def _on_where(self, m):
        try:
            self.where = json.loads(m.data)
        except ValueError:
            self.where = None

    def placed(self):
        """Is she sure where she is on the house map (where_am_i)?"""
        return (self.where or {}).get('state') == 'placed'

    def costmap_request(self):
        return GetCostmap.Request()

    def odom_pose(self):
        """Where she is in the odometry frame (the local costmap's), or None."""
        if self.tf_buf is None:
            return None
        try:
            if not self.tf_buf.can_transform('odom', 'base_link', rclpy.time.Time()):
                return None
            t = self.tf_buf.lookup_transform('odom', 'base_link', rclpy.time.Time())
        except tf2_ros.TransformException:
            return None
        return (t.transform.translation.x, t.transform.translation.y, yaw(t.transform.rotation))

    def tf_on(self):
        if self.tf_buf is None:
            self.tf_buf = tf2_ros.Buffer()
            self.tf_lis = tf2_ros.TransformListener(self.tf_buf, self)

    def tf_off(self):
        if self.tf_lis is not None:
            try:
                self.tf_lis.unregister()
            except Exception:  # noqa: BLE001
                pass
        self.tf_lis, self.tf_buf = None, None

    def map_pose(self):
        """Where she is on the map now, or None (no spinning: the listener fills the buffer)."""
        if self.tf_buf is None:
            return None
        try:
            if not self.tf_buf.can_transform('map', 'base_footprint', rclpy.time.Time()):
                return None
            t = self.tf_buf.lookup_transform('map', 'base_footprint', rclpy.time.Time())
        except tf2_ros.TransformException:
            return None
        return (t.transform.translation.x, t.transform.translation.y, yaw(t.transform.rotation))

    def goal_watch(self, wp):
        """Tell nav_helper the goal (x, y, heading rad) so its pictures and rescue know the aim."""
        self.goal_pub.publish(pose_msg(*wp))

    def select_planner(self, name):
        self.planner_pub.publish(String(data=name))        # latched: the tree's PlannerSelector keeps it

    def clear_costmaps(self):
        for cli in self.clear_clis:
            if cli.service_is_ready():
                cli.call_async(ClearEntireCostmap.Request())

    def set_retrace(self, metres):
        """How far nav_helper's ~/retrace backs out (its retrace_m parameter), without waiting."""
        if not self.helper_params.service_is_ready():
            return
        req = SetParameters.Request()
        req.parameters = [Parameter(name='retrace_m', value=ParameterValue(type=3, double_value=float(metres)))]
        self.helper_params.call_async(req)

    def park(self, cmd):
        """Ask the parking server to park (cmd: x, y, heading_deg, rolling); its id is the mission's."""
        m = self.active or {}
        self.park_pub.publish(String(data=json.dumps(dict(cmd, id=m.get('id', '')))))

    def _park_msg(self, method, m):
        run = (self.active or {}).get('run')
        if run is None:
            return
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        if d.get('id') != self.active['id']:
            return
        getattr(run, method)(d.get('line', '') if method == 'on_park_log' else d)

    def mark_bump(self, x, y):
        """A spot on the map she bumped into: grid_to_points puts a box there for the planner."""
        m = PointStamped()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.point.x, m.point.y = float(x), float(y)
        self.bump_pub.publish(m)

    def speak(self, text):
        """Her voice, if the voice stack is loaded (load_voice() asks for it; ~15 s to come up)."""
        self.get_logger().info(f'says: {text}')
        self.speak_pub.publish(String(data=text))

    def mood(self, name):
        """One of her sounds (voice.MOODS), if the voice stack is loaded - nobody plays it otherwise,
        and the sounds node's quiet mode and mute still hold."""
        self.get_logger().info(f'sound: {name}')
        self.mood_pub.publish(String(data=name))

    def load_voice(self):
        """Load the voice stack for the rescue's words (as meet does), off the executor thread:
        a systemctl that hangs must not stop the controller (review 2026-10-03)."""
        import threading

        def go():
            try:
                from jetnano_bringup import voice_switch
                if not voice_switch.loaded():
                    self.get_logger().info('loading the voice stack so the rescue can speak')
                    voice_switch.switch(True, quiet=True)
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warning(f'voice stack: {exc}')
        threading.Thread(target=go, name='voice-load', daemon=True).start()

    def say(self, mission, line):
        """A line of the mission's story: the log, and /mission/log for the client."""
        self.get_logger().info(f'{mission["do"]} {mission["id"]}: {line}')
        self.log_pub.publish(String(data=json.dumps({'id': mission['id'], 'line': line})))

    # ---------------------------------------------------------------- inputs --

    def _on_gate(self, m):
        try:
            self.gate = json.loads(m.data)
        except ValueError:
            return
        self.gate_at = time.monotonic()

    def permitted(self):
        """(ok, why): the gate permits AND said so recently - a dead or stalled gate permits nothing."""
        gate = self.gate or {}
        if self.gate_at is None:
            return False, 'no verdict from the safety gate'
        age = time.monotonic() - self.gate_at
        if age > PERMIT_MAX_AGE_S:
            return False, f'the safety gate has not spoken for {age:.0f} s'
        if not gate.get('permit', False):
            return False, '; '.join(gate.get('reasons') or [gate.get('state', 'not permitted')])
        return True, ''

    def _cancel_leftovers(self):
        """Once: cancel every goal Nav2 holds (a zero goal id = all), from before this controller."""
        if any(not c.service_is_ready() for c in self.cancel_all):
            return                                   # Nav2 not there yet: next tick
        for c in self.cancel_all:
            c.call_async(CancelGoal.Request())       # goal_id all zeros, stamp zero: everything
        self.get_logger().info('cancelled whatever goals Nav2 still held from before this controller')
        self.cancel_all_timer.cancel()

    def _on_cmd(self, m):
        if self.active is None or self.active.get('run') is None:
            return                                   # only a route keeps the driver's commands (review 2026-10-03: this grew without bound)
        if len(self.cmds) < CMD_HISTORY_MAX:
            self.cmds.append((m.linear.x, m.angular.z))

    def _on_person(self, topic, m):
        """A real drive command from a person while a mission runs (or is held): cancel it."""
        if abs(m.linear.x) < PERSON_MIN_LIN and abs(m.angular.z) < PERSON_MIN_ANG:
            return                                   # the page's idle zeros are not a takeover
        mission = self.active
        if mission is None or mission.get('person'):
            return
        mission['person'] = True
        why = f'a person took the wheel ({topic})'
        self.say(mission, f'{why}: mission cancelled, nothing resumes')
        self.held = None                             # held by the gate or not: it must not resume on its own
        self.queued = None                           # nor does a command that was waiting to replace it
        if mission['run'] is not None:
            if getattr(mission['run'], 'phase', None) == 'parking':
                self._stop_parking(mission)
            mission['run'].abandon(why)              # finished; the next tick reports it
        else:
            self._cancel(why)

    def _on_command(self, m):
        try:
            cmd = json.loads(m.data)
        except ValueError:
            self.get_logger().warning(f'command is not JSON: {m.data[:80]}')
            return
        do = cmd.get('do')
        if do == 'status':
            self._publish_status()
        elif do == 'cancel':
            self.held = None
            self.queued = None                       # a replacement still waiting for the old cancel: dropped too
            self._cancel('cancelled on request')
        elif do == 'resume':
            self._resume('on request')
        elif do in ('goal', 'route', 'explore'):
            self.held = None
            if self.active is not None:
                self.queued = cmd                    # starts when the cancel is confirmed (one goal in play at a time)
                self._cancel('replaced by a new command')
            else:
                self._start(cmd)
        else:
            self.get_logger().warning(f'unknown command: {do}')

    # --------------------------------------------------------------- missions --

    def _new(self, cmd):
        return {'do': cmd.get('do'), 'id': str(cmd.get('id') or uuid.uuid4().hex[:8]), 't0': time.monotonic(), 'cmd': cmd,
                'timeout_s': float(cmd.get('timeout_s', 45.0 if cmd.get('do') == 'goal' else 300.0)),
                'feedback': {}, 'handle': None, 'goal_uuid': None, 'result_future': None, 'phase': 'sending', 'run': None}

    def _start(self, cmd):
        if cmd.get('do') == 'goal' and not cmd.get('exact') and cmd.get('planner', 'Through') != 'GridBased':
            cmd = dict(cmd, do='route', waypoints=[[float(cmd['x']), float(cmd['y']), float(cmd.get('heading_deg', 0.0))]],
                       timeout_s=float(cmd.get('timeout_s', 300.0)), as_goal=True)
        mission = self._new(cmd)
        permit, why = self.permitted()
        if not permit:
            self._finish(mission, 'REFUSED', f'the safety gate does not permit: {why}')
            return
        if cmd['do'] == 'explore':
            if not self.local_costmap_cli.service_is_ready():
                self._finish(mission, 'REFUSED', 'Nav2 is not there (no local costmap)')
                return
            mission['run'] = ExploreRun(self, float(cmd.get('seconds', 180.0)), lambda line: self.say(mission, line),
                                        speed=float(cmd.get('speed', 0.30)), leash=cmd.get('leash_m'))
            mission['phase'] = 'starting'
            self.active = mission
            mission['run'].start()
            return
        if cmd['do'] == 'route':
            if not self.through.server_is_ready():
                self._finish(mission, 'REFUSED', 'Nav2 is not there (no action server)')
                return
            mission['run'] = RouteRun(self, cmd['waypoints'], mission['timeout_s'], lambda line: self.say(mission, line),
                                      then_park=cmd.get('then_park'))
            mission['phase'] = 'checking'
            self.active = mission
            mission['run'].start()
            return
        mission['planner'] = cmd.get('planner', 'GridBased')
        mission['waypoints'] = [[float(cmd['x']), float(cmd['y']), float(cmd.get('heading_deg', 0.0))]]
        self.active = mission
        self.goal_watch((mission['waypoints'][0][0], mission['waypoints'][0][1], math.radians(mission['waypoints'][0][2])))
        self._send(mission, mission['waypoints'])

    def _send(self, mission, waypoints):
        self.select_planner(mission['planner'])
        stamp = self.get_clock().now().to_msg()
        poses = [pose_msg(x, y, math.radians(h), stamp) for x, y, h in waypoints]
        client, goal = self.to_pose, NavigateToPose.Goal()
        goal.pose = poses[0]
        if not client.server_is_ready():
            self._finish(mission, 'REFUSED', 'Nav2 is not there (no action server)')
            return
        mission['phase'] = 'sending'
        mission['sent'] = waypoints
        fut = client.send_goal_async(goal, feedback_callback=lambda f: self._on_feedback(mission, f))
        fut.add_done_callback(lambda f: self._on_accepted(mission, f))

    def _on_accepted(self, mission, fut):
        handle = fut.result()
        if self.active is not mission:
            if handle is not None and handle.accepted:
                handle.cancel_goal_async()           # accepted late, for a mission that is gone: not left running
            return
        if handle is None or not handle.accepted:
            self._finish(mission, 'REJECTED', 'Nav2 rejected the goal')
            return
        mission['handle'] = handle
        mission['goal_uuid'] = bytes(handle.goal_id.uuid).hex()[:8]
        mission['phase'] = 'driving'
        mission['result_future'] = handle.get_result_async()
        mission['result_future'].add_done_callback(lambda f: self._on_result(mission, f))
        self.get_logger().info(f'{mission["do"]} {mission["id"]}: Nav2 goal {mission["goal_uuid"]} accepted, '
                               f'{len(mission["sent"])} pose(s)')
        self._publish_status()

    def _on_feedback(self, mission, f):
        if self.active is not mission:
            return
        fb = f.feedback
        p = fb.current_pose.pose
        mission['feedback'] = {'dist_m': round(fb.distance_remaining, 2), 'x': round(p.position.x, 2),
                               'y': round(p.position.y, 2), 'h_deg': round(math.degrees(yaw(p.orientation))),
                               'left': getattr(fb, 'number_of_poses_remaining', 1)}

    def _on_result(self, mission, fut):
        if self.active is not mission:
            return
        status = fut.result().status
        if status == GoalStatus.STATUS_CANCELED and self.held is not None and self.held['mission'] is mission:
            mission['phase'] = 'held'            # our own cancel, for the gate: the mission waits
            self.get_logger().info(f'{mission["do"]} {mission["id"]}: Nav2 confirmed the cancel; held ({self.held["why"]})')
            self._publish_status()
            return
        # our own cancel's reason (a timeout, a request, a replacement) goes with the result (review 2026-10-13)
        note = mission.get('cancel_why', '') if status == GoalStatus.STATUS_CANCELED else ''
        self._finish(mission, STATUS_NAMES.get(status, str(status)), note)

    def _stop_parking(self, mission):
        """The lap has been handed to the parking server: stop it too (review 2026-10-13: a cancel
        or a new command during the final park ended the route while the parking carried on).
        The server treats it as its stop-for-good; its Nav2 leg (nav_goal) is cancelled here."""
        self.park_pub.publish(String(data=json.dumps({'do': 'cancel', 'id': mission.get('id', '')})))
        if self.cancel_all and self.cancel_all[0].service_is_ready():
            self.cancel_all[0].call_async(CancelGoal.Request())     # navigate_to_pose: the leg nav_park runs

    def _finish(self, mission, outcome, note, line=None):
        fb = mission.get('feedback') or {}
        if line is None:
            line = (f'result {outcome} after {time.monotonic() - mission["t0"]:.1f} s'
                    + (f'; {note}' if note else '')
                    + (f'; ended {fb["dist_m"]:.2f} m from the goal' if 'dist_m' in fb else ''))
            self.get_logger().info(f'{mission["do"]} {mission["id"]}: {line}')
        self.result_pub.publish(String(data=json.dumps({'id': mission['id'], 'do': mission['do'], 'outcome': outcome,
                                                        'note': note, 'line': line, 'feedback': fb})))
        if self.active is mission:
            self.active = None
        if self.held and self.held['mission'] is mission:
            self.held = None
        self._publish_status()
        if self.queued is not None and self.active is None:
            cmd, self.queued = self.queued, None
            self._start(cmd)

    def _cancel(self, why):
        mission = self.active
        if mission is None:
            return
        mission['cancel_why'] = why
        if mission['run'] is not None:
            if self.held is not None and self.held['mission'] is mission:
                mission['run'].hold()
                mission['phase'] = mission['run'].phase
            else:
                if getattr(mission['run'], 'phase', None) == 'parking':
                    self._stop_parking(mission)
                mission['run'].abandon(why)
            return
        if mission.get('handle') is None:
            self._finish(mission, 'CANCELED', why)
            return
        mission['phase'] = 'cancelling'
        self.get_logger().warning(f'{mission["do"]} {mission["id"]}: cancelling Nav2 goal {mission["goal_uuid"]}: {why}')
        mission['handle'].cancel_goal_async()          # Nav2's answer arrives as the goal's result (CANCELED)

    def _resume(self, why):
        if self.held is None:
            self.get_logger().info('nothing held: nothing to resume')
            return
        mission = self.held['mission']
        permit, why = self.permitted()
        if not permit:
            self.get_logger().warning(f'cannot resume: {why}')
            return
        held_s = time.monotonic() - self.held['since']
        self.held = None
        self.active = mission
        if mission['run'] is not None:
            self.say(mission, f'resuming {why} after {held_s:.0f} s held, {len(mission["run"].pending or [])} waypoint(s) to go')
            mission['run'].resume()
            return
        left = remaining_route(mission['waypoints'], (mission.get('feedback') or {}).get('left'))
        self.get_logger().warning(f'{mission["do"]} {mission["id"]}: resuming {why} after {held_s:.0f} s held, '
                                  f'{len(left)} pose(s) to go')
        mission['feedback'] = {}
        self._send(mission, left)

    # ------------------------------------------------------------------ gate --

    def _tick(self):
        now = time.monotonic()
        mission = self.active
        permit, why_not = self.permitted()
        run = mission['run'] if mission else None
        if run is not None:
            cmds, self.cmds = self.cmds, []
            run.tick(now, self.lock, cmds)
            if run.done:
                self._finish(mission, run.outcome, '', line=run.line)
                return
            mission['phase'] = run.phase
            mission['feedback'] = run.feedback()
        driving = mission is not None and (mission['phase'] == 'driving' if run is None else run.phase in DRIVING) \
            and self.held is None
        if driving and not permit:
            why = why_not
            self.held = {'since': now, 'why': why, 'mission': mission}
            self._cancel(f'the safety gate: {why}')
        elif self.held is not None and permit and self.active is not None and self.active['phase'] == 'held':
            held_s = now - self.held['since']
            if resume_policy(held_s, float(self.get_parameter('resume_within_s').value)) == 'resume':
                self._resume('on its own')
            # else: stays held, the status says "resume to continue"
        if mission is not None and run is None and mission['phase'] in ('driving', 'sending') \
                and now - mission['t0'] > mission['timeout_s']:
            self._cancel(f'timeout after {mission["timeout_s"]:.0f} s')
            mission['timed_out'] = True
        if now - getattr(self, '_status_at', 0.0) > 0.5:
            self._publish_status()

    def _publish_status(self):
        self._status_at = time.monotonic()
        m = self.active
        held = None
        if self.held is not None:
            held_s = round(time.monotonic() - self.held['since'], 1)
            policy = resume_policy(held_s, float(self.get_parameter('resume_within_s').value))
            held = {'since_s': held_s, 'why': self.held['why'],
                    'next': 'resumes on its own when permitted' if policy == 'resume' else 'held: send resume to continue'}
        status = {'mission': m['do'] if m else 'idle', 'phase': m['phase'] if m else 'idle',
                  'id': m['id'] if m else None, 'goal': m.get('goal_uuid') if m else None,
                  'since_s': round(time.monotonic() - m['t0'], 1) if m else None,
                  'feedback': (m.get('feedback') or {}) if m else {}, 'held': held,
                  'gate': (self.gate or {}).get('state', 'unknown')}
        self.status_pub.publish(String(data=json.dumps(status)))


def main(args=None):
    from rclpy.executors import ExternalShutdownException
    rclpy.init(args=args)
    node = Mission()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
        except (Exception, KeyboardInterrupt):  # noqa: BLE001
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
