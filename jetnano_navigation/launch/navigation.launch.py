"""Nav2, wired so it cannot go round the safety layer.

Three ways to run, matching the three mapping modes:

    # 1. Unknown space: map it as you go, and navigate in it at the same time
    ros2 launch jetnano_navigation navigation.launch.py mode:=mapping

    # 2. Known space: load the map and keep adding to it as you find new rooms
    ros2 launch jetnano_navigation navigation.launch.py \\
        mode:=continue map:=~/maps/home

    # 3. Known space, finished map: localise only, never modify it
    ros2 launch jetnano_navigation navigation.launch.py \\
        mode:=localization map:=~/maps/home

    # 4. She has already placed herself (where_am_i started
    #    jetnano-localize.service): use that slam_toolbox, start no other
    ros2 launch jetnano_navigation navigation.launch.py mode:=external

All three use slam_toolbox, so map -> odom always comes from the same place and
behaves the same way. AMCL is not used; it cannot extend a map, which is the
whole point of mode 2.

THE IMPORTANT BIT
~~~~~~~~~~~~~~~~~
Nav2's controller_server publishes to /cmd_vel, and /cmd_vel is exactly the
topic ros2_pca9685 listens to. Left alone, Nav2 would drive the servos
DIRECTLY - straight past twist_mux, which means past the joystick's priority
and past the e-stop lock. An autonomous robot you cannot override is not a
feature.

So Nav2's outputs are remapped away from /cmd_vel, and the chain inside Nav2 is

    controller  --cmd_vel_nav_raw-->  velocity_smoother  --cmd_vel_nav_smoothed-->
    near_cap  --cmd_vel_nav_capped-->  collision_monitor  --cmd_vel_nav_mps-->  nav_translator
    --cmd_vel_nav-->  twist_mux

(near_cap since 2026-10-07: holds her under the monitor's fast-zone speed while something is
near ahead, so the fast zone does not stop her while Nav2 keeps asking for cruise.)

The collision monitor (Jazzy's bringup always starts one) is last, so what
twist_mux sees has already been slowed or stopped for anything in the lidar
scan on a collision course. Its topics are parameters in nav2.yaml, not
remaps: with the stock names its output would have landed on cmd_vel_nav_raw
(a loop into the smoother) and twist_mux would have read the smoother's
unfiltered output. twist_mux then treats Nav2 as the low-priority input it
should be: teleop outranks it, and the e_stop lock stops it dead.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, GroupAction, IncludeLaunchDescription,
                            Shutdown)
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node, SetRemap
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
from nav2_common.launch import ReplaceString


def generate_launch_description():
    nav_pkg = get_package_share_directory('jetnano_navigation')
    nav2_params = os.path.join(nav_pkg, 'config', 'nav2.yaml')

    # nav2_bringup's navigation_launch.py minus the four servers she never uses
    # (2026-09-28: Nav2 idle was 74 % of a core, ~90 % of it ROS middleware)
    nav2_bringup = PathJoinSubstitution(
        [FindPackageShare('jetnano_navigation'), 'launch', 'nav2_servers.launch.py'])
    slam_launch = PathJoinSubstitution(
        [FindPackageShare('jetnano_navigation'), 'launch', 'slam.launch.py'])

    # The behaviour trees without Spin live in this package; nav2.yaml names
    # them with a placeholder for the install path.
    bt_params = ReplaceString(
        source_file=LaunchConfiguration('params_file'),
        replacements={'__BT_DIR__': os.path.join(nav_pkg, 'behavior_trees')})

    # nvblox:=true adds the camera's 3D obstacle layer to the local costmap, and has the
    # planner's global costmap read /planner_map - the house map with the camera's
    # obstacles on it, from grid_to_points - instead of /map (2026-09-29; before, a
    # second StaticLayer, which fought /map over the costmap's size: nav2.yaml), by
    # rewriting a copy of the params file. The layers' own parameters are always in
    # nav2.yaml, so the simulator (no nvblox there) is untouched.
    params_file = ReplaceString(
        source_file=bt_params,
        replacements={
            'plugins: ["obstacle_layer", "inflation_layer"]':
            'plugins: ["obstacle_layer", "nvblox_layer", "inflation_layer"]',
            'map_topic: /map                          # PLANNER_MAP':
            'map_topic: /planner_map                  # PLANNER_MAP',
            # and the collision monitor's approach check sees the camera too (nav2.yaml)
            'observation_sources: ["scan"]':
            'observation_sources: ["scan", "camera"]',
        },
        condition=IfCondition(LaunchConfiguration('nvblox')))

    # recent_map:=true: the planner reads the house map with her memory on it (recent_map.py,
    # 2026-11-26): furniture last seen gone is free, things last seen where the map has floor
    # are expensive but never forbidden. One more rewrite of the same line, whichever map the
    # planner read before; off by default until it has been driven on the floor.
    params_file = ReplaceString(
        source_file=params_file,
        replacements={
            'map_topic: /planner_map                  # PLANNER_MAP':
            'map_topic: /planner_map_recent           # PLANNER_MAP',
            'map_topic: /map                          # PLANNER_MAP':
            'map_topic: /planner_map_recent           # PLANNER_MAP',
        },
        condition=IfCondition(LaunchConfiguration('recent_map')))

    return LaunchDescription([
        DeclareLaunchArgument(
            'mode', default_value='mapping',
            description='mapping | continue | localization | external (slam_toolbox already running)'),
        DeclareLaunchArgument(
            'map', default_value='',
            description='Serialised pose-graph, no extension (continue/localization)'),
        DeclareLaunchArgument('params_file', default_value=nav2_params),
        DeclareLaunchArgument('autostart', default_value='true'),
        DeclareLaunchArgument(
            'use_sim_time', default_value='false',
            description='Take time from /clock. Must be true under Gazebo.'),
        DeclareLaunchArgument(
            'nvblox', default_value='false',
            description='Add the nvblox 3D-map layer to the local costmap (Jetson only: '
                        "Nav2's own StaticLayer reading /nvblox_node/static_occupancy_grid, "
                        'so the nvblox node must be running)'),

        # One container instead of 15 processes. Bench, no goal, 2 runs each
        # (2026-09-27): 113-115 -> 93-95 % of a core, 452 -> 317 MB of its own
        # memory, camera frame gaps during Nav2's start and stop 5-6 -> 0-1, the
        # same 599 topic endpoints; active after 32 s instead of 36.
        DeclareLaunchArgument(
            'recent_map', default_value='false',
            description='keep the recent map (what she last saw, over the house map) and have the '
                        'planner read the house map with it on (recent_map.py)'),

        DeclareLaunchArgument(
            'composition', default_value='true',
            description="load Nav2's servers into one container process (nav2_container) "
                        'instead of one process each (false: the old way)'),

        DeclareLaunchArgument(
            'translate', default_value='true',
            description="turn Nav2 m/s and rad/s into Rosie's throttle and steering "
                        '(nav_translator); false passes them through (the simulator)'),

        # When she is stuck: back out along her own track, and ask Claude with pictures of
        # the map, the obstacles and a camera sweep (nav_helper; nav_goal --rescue uses it).
        Node(
            package='jetnano_navigation',
            executable='nav_helper',
            name='nav_helper',
            output='screen',
            respawn=True,
            respawn_delay=2.0,
            parameters=[{'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)}],
        ),

        # The mission controller (mission.py): the one node that talks to Nav2 - goal / route /
        # cancel / resume on /mission/command, status on /mission/status - and the one the
        # safety gate talks to (architecture stage 2, 2026-10-02).
        Node(
            package='jetnano_navigation',
            executable='mission',
            name='mission',
            output='screen',
            respawn=True,
            respawn_delay=2.0,
            parameters=[{'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)}],
        ),

        # The recent map (recent_map.py, 2026-11-26): what she saw last, over the house map, kept in
        # <map>.recent.npz; the planner's map with it on goes out as /planner_map_recent.
        Node(
            package='jetnano_navigation',
            executable='recent_map',
            name='recent_map',
            output='screen',
            respawn=True,
            respawn_delay=5.0,
            parameters=[{
                'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool),
                'file': PythonExpression(["'", LaunchConfiguration('map'), "' + '.recent.npz' if '",
                                          LaunchConfiguration('map'), "' else '~/maps/home.recent.npz'"]),
                # with the camera's obstacles (nvblox:=true) the planner's map is grid_to_points'
                'planner_in': PythonExpression(["'/planner_map' if '", LaunchConfiguration('nvblox'),
                                                "' == 'true' else '/map'"]),
                'camera_topic': PythonExpression(["'/nvblox_node/map_grid' if '", LaunchConfiguration('nvblox'),
                                                  "' == 'true' else ''"]),
            }],
            condition=IfCondition(LaunchConfiguration('recent_map')),
        ),

        # The parking, warm and waiting (nav_park --serve, 2026-10-04): the mission controller hands
        # the lap's end to it while she still rolls - no stop, no start-up, at the arc's start.
        Node(
            package='jetnano_navigation',
            executable='nav_park',
            name='nav_park_server',
            arguments=['--serve'],
            output='screen',
            respawn=True,
            respawn_delay=2.0,
            parameters=[{'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)}],
        ),

        # A low battery (battery/level "low", the countdown) cancels her goal and parks her
        # (Steve, 2026-09-30: "go home when the countdown plays").
        Node(
            package='jetnano_navigation',
            executable='battery_home',
            name='battery_home',
            output='screen',
            respawn=True,
            respawn_delay=2.0,
            parameters=[{'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)}],
        ),

        # Between the smoother and the collision monitor: speed held under the monitor's fast-zone
        # threshold while the lidar sees something near ahead (near_cap.py). If it dies the monitor
        # hears nothing and she stops.
        Node(
            package='jetnano_navigation',
            executable='near_cap',
            name='near_cap',
            output='screen',
            respawn=True,
            respawn_delay=1.0,
            parameters=[{'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)}],
        ),

        # Nav2's collision monitor publishes cmd_vel_nav_mps (nav2.yaml); this turns it
        # into what the driver understands and hands it to twist_mux on cmd_vel_nav.
        Node(
            package='jetnano_navigation',
            executable='nav_translator',
            name='nav_translator',
            output='screen',
            respawn=True,
            respawn_delay=2.0,
            parameters=[{
                'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool),
                'passthrough': ParameterValue(
                    PythonExpression(["'", LaunchConfiguration('translate'), "' != 'true'"]), value_type=bool),
            }],
        ),

        GroupAction([
            # Keep Nav2 off the driver's topic. See the docstring above.
            SetRemap(src='/cmd_vel', dst='/cmd_vel_nav_raw'),
            SetRemap(src='/cmd_vel_smoothed', dst='/cmd_vel_nav_smoothed'),

            # Wake the sensors as Nav2 starts (2026-10-15): with the lidar resting, slam_toolbox's map->odom
            # is stamped at its last scan and the global costmap cannot activate ("extrapolation into the
            # past") - a Nav2 restarted while she slept (nav2_ctl, or the unit after a crash) stayed
            # inactive. Any drive command wakes them too; this needs no driver. Bounded: no sensor_sleep,
            # no hang.
            ExecuteProcess(
                condition=UnlessCondition(LaunchConfiguration('use_sim_time')),
                cmd=['timeout', '20', 'ros2', 'service', 'call', '/sensor_sleep/wake', 'std_srvs/srv/Trigger', '{}'],
                output='log',
            ),

            # composition:=true: the container nav2_bringup's own bringup_launch.py
            # would start; navigation_launch.py then loads every server into it (the
            # remaps above reach them through the load requests)
            Node(
                condition=IfCondition(LaunchConfiguration('composition')),
                name='nav2_container',
                package='rclcpp_components',
                executable='component_container_isolated',
                # A respawn of the container alone restarts an EMPTY container: the component
                # loads below are launch actions and do not run again (review 2026-10-03). So the
                # container's death ends this launch, and the unit that runs it (jetnano-nav2.service)
                # starts the whole thing again: container, components, lifecycle, helpers.
                on_exit=[Shutdown(reason='the Nav2 container exited')],
                parameters=[params_file, {'autostart': ParameterValue(
                    LaunchConfiguration('autostart'), value_type=bool)}],
                # 2026-10-15: while sensor_sleep rests the lidar, slam_toolbox's map->odom keeps the
                # stamp of its last scan, and 10 s later every map->base_link lookup fails - the
                # global costmap logged that once a second for as long as she slept (3600 lines an
                # hour). The callers report real failures themselves (the controller's "Failed to
                # transform end pose", the planner's start pose), so the helper's own line goes.
                arguments=['--ros-args', '--log-level', 'transformPoseInTargetFrame:=fatal'],
                output='screen',
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(nav2_bringup),
                launch_arguments={
                    'use_sim_time': LaunchConfiguration('use_sim_time'),
                    'params_file': params_file,
                    'autostart': LaunchConfiguration('autostart'),
                    'use_composition': PythonExpression(
                        ["'", LaunchConfiguration('composition'), "' == 'true'"]),
                    'container_name': 'nav2_container',
                }.items(),
            ),
        ]),

        # slam_toolbox supplies map -> odom in every mode.
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(slam_launch),
            launch_arguments={
                'mode': LaunchConfiguration('mode'),
                'map': LaunchConfiguration('map'),
                'use_sim_time': LaunchConfiguration('use_sim_time'),
            }.items(),
        ),
    ])
