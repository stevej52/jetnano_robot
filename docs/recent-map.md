# The recent map: what she saw last

Steve, 2026-11-26: the house map does not change; over it she keeps a "most recent" map of
what she last saw, updated all the time, and a difference is not an alarm.

Built 2026-11-26 (`jetnano_navigation/recent_map.py`). Unit tests and the simulator only: not
on Rosie yet, never driven on the floor, off by default.

## Two maps

| | What | Who writes it |
|---|---|---|
| House map | walls, counters, the island (SLAM's `/map` from the saved house) | nobody, after mapping day |
| Recent map | per cell of the house map: what the lidar and the camera last said, and when | the `recent_map` node |

From the recent map two things are read:

- **THERE**: something stands where the house map has open floor (a box, a bag, a chair in a
  new place). Written after three looks in a row; rubbed out after about six looks through it.
- **GONE**: a small piece of the house map's furniture (a chair leg, a box from mapping day)
  was last seen absent. Written after four looks; one look at any side of it brings it back.
  Walls and anything over 60 cm across are never GONE: seeing through a wall is doubt about
  where she is, not news about the wall.

What only the camera sees (things under the lidar's plane) is kept apart and counts as softer.

## Moving things are not written down

Steve, 2026-11-26: "anything that's moving, a leg, a cat, those wouldn't get put into the most
recent map if it can tell that it's moving. Anything stationary would be put in the map. But
you would still want to avoid those moving things."

- She tells movement by change: a return where she saw floor seconds ago, or floor where she had
  a return seconds ago, clear (15 cm) of surfaces she has just seen. Within 30 cm of that nothing
  new is written until it has been quiet for 8 s, and a count that had begun starts again.
- So legs walking through, a cat on its way and a person shifting from foot to foot never get
  in. A bag put down in front of her gets in after about a quarter of a minute of lying still.
  A thing she comes upon (no look at that floor just before) needs three looks, as before.
- Avoiding what moves is not this map's job and was already done: what she sees NOW, still or
  moving, is in Nav2's costmaps and in front of the collision monitor, and those are never
  saved. `/recent_map/moving` only shows where movement was seen in the last 8 s.

## What the planner does with it

`navigation.launch.py recent_map:=true` has Nav2's planner read `/planner_map_recent`: the
planner's map with GONE furniture free and THERE cells expensive (70 of 100), never forbidden.
Memory is advice about where she is not looking now; her live sensors keep the last word.

## When it is written

Only when where_am_i has placed her. A sweep in which more than 15 % of the rays run through
the house map's walls is left out and counted as doubt (`/recent_map/state`). A wrong pose that
slips through writes things that the next look from the right pose corrects.

## Using it

```
/recent_map            100 THERE (lidar), 60 THERE (camera only), 0 GONE, -1 no news
/recent_map/moving     100 where something moved in the last 8 s (never saved)
/recent_map/state      cells there / gone / moving, sweeps taken and left out, the file
~/maps/home.recent.npz the memory; it outlasts restarts
ros2 param set /recent_map forget true        rub all of it out
```

A new executable (`recent_map`), so the package needs one `colcon build --packages-select
jetnano_navigation` on Rosie (Python only, a few seconds; not while she drives).

## In the simulator (2026-11-26)

Four minutes of explore in a world whose furniture differs from the house map, five runs: every
THERE cell (128 to 177 a run) within one cell of a real obstacle, every GONE cell (27 to 57)
really empty; about 5 % of one H2-Host core at one sweep a second.

Known limits seen there:
- In a world where nothing moves she still calls "movement" in about a fifth of the sweeps while
  she turns (the sweep is not corrected for her own motion). That only delays writing; it has
  not written anything wrong. The proper cure is to de-skew the sweep with her odometry.
- Where a big piece of the house map (over 60 cm) is really gone, sweeps that look through its
  place are left out as doubt (up to 22 of 238 in one run): she neither marks it gone nor learns
  much there. That needs a new house map, or a person saying "that sofa moved".

## Not done

The page does not draw it; where_am_i does not use it (she can still be unsure in a room whose
furniture has moved a lot); the camera's part is tested on made-up grids only.
