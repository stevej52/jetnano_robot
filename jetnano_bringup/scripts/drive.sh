#!/usr/bin/env bash
# Copyright 2026 stevej52
# Licensed under the Apache License, Version 2.0. See LICENSE.
#
# One autonomous drive, the same way every time (Steve, 2026-10-01: "make it smoother and
# learn more from each one").
#
#     drive.sh N                       -> the house lap (kitchen island + dining table), then park
#     drive.sh N X Y H  X Y H ...      -> that route instead (map metres and degrees), then park
#     drive.sh N --no-park ...         -> route only
#     drive.sh N --park-at X Y H ...   -> park there instead of on her spot (0 0 0); the lap's end moves
#                                         with it, so the parking still takes over while she rolls
#     drive.sh N --from-here ...       -> start where she stands, not on her spot: only that check is waived
#                                         (2026-11-26; use with --no-park or --park-at)
#     drive.sh N --explore [MINUTES]   -> no route: she runs around on what she sees and hits nothing
#                                         (explore.py, 2026-11-26; 3 minutes unless told; no parking)
#     drive.sh N --force ...           -> drive on a NO-GO from predrive (you were warned)
#
# 2026-11-15: a box stood 5 cm behind her spot, so the laps were run with --no-park and the parking
# started by hand afterwards at (0.22, -0.10) - and she stood about 10 s at the lap's end before the
# parking had even started (Steve: "there's a huge delay... we fixed it, and now it's back").
# --park-at keeps the rolling hand-over for a spot that has moved.
#
# Steps: predrive (GO/NO-GO), rail_check (the head), record on, the route through the mission
# controller (mission_cmd route), nav_park,
# record off. Everything lands in ~/audit/<date>/driveN/ (console.log, route.log, park.log,
# drive.json) and drive.json is copied into the bag, so H2-Host's analysis can pair the
# bag with the run and the scorecard knows which drive it is scoring.
set +u
source /opt/ros/jazzy/setup.bash
source "$HOME/ros2_ws/install/setup.bash"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-7}
# no Fast-DDS shared memory (robot-environment/system/fastdds_udp_only.xml, 2026-10-02)
export FASTRTPS_DEFAULT_PROFILES_FILE=${FASTRTPS_DEFAULT_PROFILES_FILE:-/etc/jetnano/fastdds_udp_only.xml}
S="$HOME/ros2_ws/src/jetnano_robot/jetnano_bringup/scripts"

N=$1; shift
[ -n "$N" ] || { echo "usage: drive.sh N [--no-park] [--park-at X Y H] [--from-here] [--force] [X Y H ...]" >&2; exit 2; }
PARK=1; FORCE=0; RAIL=0; HERE=""; EXPLORE=""
PARK_AT="${PARK_AT:-0 0 0}"
while [ "${1#--}" != "$1" ]; do
    case "$1" in
        --no-park) PARK=0 ;;
        --park-at) [ $# -ge 4 ] || { echo "--park-at needs X Y H" >&2; exit 2; }
                   PARK_AT="$2 $3 $4"; shift 3 ;;
        --from-here) HERE="--from-here" ;;
        --explore) EXPLORE=3; PARK=0; HERE="--explore"
                   case "$2" in ''|*[!0-9.]*) ;; *) EXPLORE=$2; shift ;; esac ;;
        --force)   FORCE=1 ;;
        --rail)    RAIL=1 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
    shift
done
# the lap as driven 2026-09-30 (drives 11-14): down the hall, round the island, round the
# table, back up the hall to (2.0, -2.0) pointing at the parking spot
# ... and ends at nav_park's arc start for a lap coming down the hall (0.85, -0.81, 134), so the
# parking carries straight on: no 15 s stand at (2, -2) while nav_park starts and plans (drives 17/19)
# waypoints 1, 8 and 9 where the planner's costmap moved them on every run (drives 21-25: 15, 5 and 7-10 cm off the furniture margins)
# 2026-10-07 (drive 48 passed Steve's chair at 4.7 cm both ways and parked badly beside it): up the
# MIDDLE of the corridor between his chair (east edge x 2.45-2.65) and the wall (x 3.55), turning north
# of the chair both ways - (3.10, -2.45) out and back, waypoint 1 at x 3.05; sim 2/2 laps, chair 15-18 cm.
# Drive 49: back up the middle (x 2.97-3.0) but OUT she overshot the turn east to x 3.2, 5 cm from the
# curtain (it hangs at x ~3.45, 10 cm inside the mapped wall): the outgoing turn point moved 15 cm west.
# Drive 50: out 13 cm from the curtain, but BACK 2.3 cm from the chair: the tree drops a waypoint as passed
# 0.7 m before it (RemovePassedGoals radius), so (3.10, -2.45) went at y ~-3.15 and she cut for home across
# the chair. The return point is now past the corridor's end, (3.00, -1.95).
# 2026-10-14 (drives 59-60, Steve OK): waypoint 8 (7.05, -6.5) -> (6.92, -6.5), the cheapest line of the
# corridor north of the vacuum corner (costmap 0 at x 6.85-6.95). She ran up it at x 7.05-7.10, so turning
# north her right side lay on the vacuum block's padding at (6.91, -7.17), where waypoint 8 is dropped: the
# planner said "Start occupied" and Nav2 stopped her 0.6 s at the stretch swap.
# Drive 61: x 6.92 alone widened her line (vacuum 26 cm, was 15-17) but the drop circle (0.7 m) still met
# her path at (6.89, -7.17) - same "Start occupied". So waypoint 8 also goes north, -6.5 -> -6.10 (open floor
# north of y -5.9; she ran up to ~-6.1 before turning anyway): dropped at y ~-6.8, rear ~9 cm off the padding.
lap_end() {
    # The lap's last waypoint for a parking spot X Y H: that spot's arc start. (0.85, -0.81, 134) for
    # her spot (0 0 0) - test_nav_park.py - and the same offset, turned and moved with the spot.
    awk -v x="$1" -v y="$2" -v h="$3" 'BEGIN { r = h * 3.14159265358979 / 180
        printf "%.2f %.2f %.0f", x + 0.85 * cos(r) + 0.81 * sin(r), y + 0.85 * sin(r) - 0.81 * cos(r), 134 + h }'
}
LAP="2.95 -2.40 -90  3.00 -3.40 -90  1.2 -4.4 180  -0.45 -5.6 -90  1.5 -7.3 0  4.5 -7.5 0  6.5 -7.7 20  6.92 -6.10 90  5.54 -5.49 180  3.14 -4.33 110  3.00 -1.95 90  $(lap_end $PARK_AT)"
ROUTE="${*:-$LAP}"
[ -n "$EXPLORE" ] && ROUTE=""

D="$HOME/audit/$(date +%F)/drive$N"
mkdir -p "$D"
exec > >(tee -a "$D/console.log") 2>&1
echo "== drive $N  $(date '+%F %T')"
if [ -n "$EXPLORE" ]; then echo "   explore: $EXPLORE min, no route"; else echo "   route: $ROUTE"; fi
[ "$PARK" = 1 ] && [ "$PARK_AT" != "0 0 0" ] && echo "   parking at: $PARK_AT (not her spot 0 0 0)"

echo "== preflight  $(date +%T)"
# tests are driven with her voice and hearing unloaded (Steve, 2026-10-01: the microphone's USB
# audio stream panicked the kernel mid-lap). `voice on` brings them back.
ros2 run jetnano_bringup voice off 2>/dev/null | sed 's/^/   /'
# The ros2 CLI's daemon must know the graph before predrive asks it anything: cold, it
# reported "no /vo" and "not localised" on streams that were fine (drive 15, 2026-10-01).
ros2 daemon start > /dev/null 2>&1
for try in 1 2 3 4 5 6; do
    NODES=$(ros2 node list 2>/dev/null | wc -l)     # not N: that is the drive number (drive 17 was filed as "drive 42")
    [ "$NODES" -ge 20 ] && break
    sleep 3
done
echo "   ros2 graph: $NODES nodes known to the daemon  $(date +%T)"
# the lidar motor and the camera projector rest while she idles (sensor_sleep): wake them first
ros2 run jetnano_bringup sensors wake 2>/dev/null | sed 's/^/   /'
# Nav2 is not part of the robot service: start it (one instance, nav2_ctl.sh refuses a second)
if ! pgrep -f '^/opt/ros/jazzy/lib/rclcpp_components/component_container_isolated .*__node:=nav2_container' > /dev/null; then
    echo "   Nav2 not running: starting it"
    # not through a pipe: something Nav2's start spawns kept the pipe open and "| tail" waited
    # 72 s after "Nav2 active" (drive 21, 2026-10-02: the preflight was 99 s, 81 of them here)
    "$S/nav2_ctl.sh" start > "$D/nav2_start.log" 2>&1
    tail -2 "$D/nav2_start.log" | sed 's/^/   /'
    echo "   Nav2 up  $(date +%T)"
fi
echo "   predrive  $(date +%T)"
# the recorder's ~6 s of start-up overlap the checks; a NO-GO stops it again
"$S/drive_record.sh" start > "$D/record_start.log" 2>&1 &
REC=$!
# jetnano_bringup/predrive.py: the same checks as predrive.sh in one process, seconds not a minute
if ! ros2 run jetnano_bringup predrive $HERE; then
    if [ "$FORCE" = 1 ]; then echo "   NO-GO overridden (--force)"; else
        echo "   NO-GO: not driving"; wait $REC; "$S/drive_record.sh" stop > /dev/null 2>&1; exit 1; fi
fi
# the rail check (a head-camera pan, 2 s) is OFF by default since 2026-10-01 21:00: it starts and
# stops the head camera's pipeline, and that teardown is the known nvgpu kernel-panic trigger
# (2026-09-28); drive 20's reset came 2 s after it. --rail turns it on.
if [ "$RAIL" = 1 ]; then
    echo "   rail check  $(date +%T)"
    ros2 run jetnano_bringup rail_check 2>/dev/null | tail -1 | sed 's/^/   /'
fi
T0=$(date +%s)
wait $REC; cat "$D/record_start.log" | head -1
BAG=$(cat "$HOME/bags/current" 2>/dev/null)
python3 - "$D/drive.json" "$N" "$ROUTE" "$BAG" "$PARK" <<'EOF'
import json, sys, time
out, n, route, bag, park = sys.argv[1:6]
json.dump({'drive': int(n), 'date': time.strftime('%Y-%m-%d'), 'started': time.strftime('%Y-%m-%dT%H:%M:%S'),
           'route': [float(v) for v in route.split()], 'bag': bag, 'park': park == '1'}, open(out, 'w'), indent=1)
EOF

# nav_route's pictures (a stop, a detour) into this run's folder, so H2-Host's pull gets them
ros2 param set /nav_helper out_dir "$D/pictures" > /dev/null 2>&1 || echo "   (nav_helper not running: no pictures on a stop)"
echo "== route  $(date +%T)"
# shellcheck disable=SC2086
# the lap runs inside the mission controller (mission.py + route_run.py, 2026-10-02): the safety
# gate can stop and resume it there; this client only prints its story into route.log
# with parking, the lap's end is handed to the parking server while she still rolls (2026-10-04:
# she stood ~6 s at the arc's start while a separate nav_park started); its lines come back
# in route.log as "park: ..."
PARKARG=""
[ "$PARK" = 1 ] && PARKARG="--park $PARK_AT"
# the computer's view of the first 15 s (2026-10-15: Nav2's TF listener lags as a goal starts)
"$S/goal_start_profile.sh" "$D/start_profile" 15 > /dev/null 2>&1 &
if [ -n "$EXPLORE" ]; then
    # no route and no Nav2 goal: explore.ExploreRun inside the mission controller; its story lands in route.log too
    timeout "$(awk -v m="$EXPLORE" 'BEGIN { printf "%d", m * 60 + 120 }')" ros2 run jetnano_navigation mission_cmd explore "$EXPLORE" > "$D/route.log" 2>&1
else
    timeout 700 ros2 run jetnano_navigation mission_cmd route $ROUTE --timeout 300 $PARKARG > "$D/route.log" 2>&1
fi
RC=$?
grep -v "^\[WARN\]" "$D/route.log" | grep -E "^result|passed waypoint|stretches|moved|refus|clear|battery|timeout|nobody|handing over|fences|backing out|waiting" | sed 's/^/   /'
T1=$(date +%s)
echo "   route took $((T1 - T0)) s (exit $RC)"

if [ "$PARK" = 1 ]; then
    if grep -q "took the wheel" "$D/route.log"; then
        # a person drove her mid-route (mission.py): she is theirs now, no parking drive (drive 41)
        echo "== park  skipped: a person took the wheel"
    elif ! grep -q "^result SUCCEEDED" "$D/route.log"; then
        # the route failed or was cancelled: no drive home across the house on its own
        # (drive 46, 2026-10-06: a cancelled route, then this parking ran into the robot vacuum)
        echo "== park  skipped: the route did not succeed - she stays where she is"
    elif grep -q "^park: \(parked\|the last leg\)" "$D/route.log"; then
        echo "== park  (handed over rolling, inside the route)"
        grep "^park: " "$D/route.log" | grep -v "^park: took" | sed 's/^park: //' > "$D/park.log"
        sed 's/^/   /' "$D/park.log"
        echo "   park took $(grep -o "^park: took [0-9.]*" "$D/route.log" | grep -o "[0-9.]*$" | cut -d. -f1) s"
    else
        # no handover (an older controller, no parking server, a route that ended elsewhere): as before
        sleep 1
        echo "== park  $(date +%T)"
        timeout 600 ros2 run jetnano_navigation nav_park $PARK_AT > "$D/park.log" 2>&1
        grep -v "^\[WARN\]" "$D/park.log" | sed 's/^/   /'
        echo "   park took $(( $(date +%s) - T1 )) s"
    fi
fi
echo "== done  $(date +%T), $(( $(date +%s) - T0 )) s in all"
sleep 3
"$S/drive_record.sh" stop
# the run's own files into the bag, for the analysis on H2-Host
if [ -d "$BAG" ]; then
    python3 - "$D/drive.json" "$D" <<'EOF'
import json, sys, time
p, d = sys.argv[1:3]
j = json.load(open(p))
j['ended'] = time.strftime('%Y-%m-%dT%H:%M:%S')
j['logs'] = d
json.dump(j, open(p, 'w'), indent=1)
EOF
    # what crashed during the run: process deaths, tracebacks, watchdog downs (the scorecard's column)
    python3 "$S/drive_crashes.py" "$T0" "$(date +%s)" "$D/crashes.json" 2>/dev/null | sed 's/^/   /'
    cp "$D/drive.json" "$D/route.log" "$BAG/" 2>/dev/null
    [ -f "$D/park.log" ] && cp "$D/park.log" "$BAG/"
    [ -f "$D/crashes.json" ] && cp "$D/crashes.json" "$BAG/"
    echo "   bag: $BAG (+ drive.json, route.log, park.log, crashes.json)"
    # the lap's scorecard against the ground zero (2026-10-07): $D/report.txt and the bag's copy
    if [ -z "$EXPLORE" ]; then                       # an explore is no lap: nothing to score it against
        echo "== report"
        nice python3 "$S/lap_report.py" "$BAG" "$D" 2>/dev/null | sed 's/^/   /' || echo "   (report failed)"
    fi
fi
