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

"""where_am_i, 2026-11-15: a position she already has stands unless the scan clearly disagrees.

She had parked herself and knew her pose to a few cm. Waking from a rest she was asked "where
are you?", searched the whole house as if she knew nothing, found a look-alike 10 % weaker and
said "unsure" - and that replaced the position her localization still held; the next drive was
refused. Steve: "why wouldn't she know with 100 % certainty where she is at that point?"
"""

import math

from jetnano_navigation.global_locate import MapModel
from jetnano_navigation.where_am_i import standing_verdict, WhereAmI
import pytest

from test_global_locate import cast, RES, room
from test_where_am_i_parked import stand_in


@pytest.mark.parametrize('near, fit_here, whole, want', [
    ('placed', 0.66, 'unsure', 'confirmed'),        # that afternoon: 0.66 here, a look-alike at 0.59
    ('placed', 0.66, 'placed', 'confirmed'),
    ('unsure', 0.66, 'unsure', 'kept'),             # fits here, nothing else is clearly better
    ('unsure', 0.66, 'placed', 'elsewhere'),        # the whole map is sure of another place
    ('not_on_map', 0.20, 'placed', 'elsewhere'),    # carried to somewhere the map knows
    ('not_on_map', 0.20, 'unsure', 'lost'),         # carried, and the map cannot say where to
    ('not_on_map', 0.20, 'not_on_map', 'lost'),     # the bench
    ('unsure', 0.49, 'unsure', 'lost'),             # under the bar is not a fit
])
def test_what_becomes_of_a_position_she_has(near, fit_here, whole, want):
    assert standing_verdict(near, fit_here, whole, 0.50) == want


def test_asked_while_placed_she_stays_sure_where_the_whole_map_alone_is_not():
    occ, free = room('box')                         # (2, 2) facing 0 looks like (6, 4) facing 180
    model = MapModel(occ, free, RES, 0.0, 0.0)
    pts = cast(occ, 2.0, 2.0, 0.0)
    # knowing nothing, the whole map cannot tell the two places apart: what she said that afternoon
    lost = stand_in(model=model, done=False, _believed=lambda: None)
    assert WhereAmI._search(lost, 'asked', pts, None)[0] == 'unsure'
    # but she parked there herself and has not moved
    me = stand_in(model=model, done=True, _believed=lambda: (2.05, 1.95, math.radians(4)))
    verdict, why, cands, accept, _ = WhereAmI._search(me, 'asked', pts, None)
    assert verdict == 'placed' and why.startswith('still where she was'), why
    assert me._standing == 'confirmed' and accept == 0.50
    assert math.hypot(cands[0][1] - 2.0, cands[0][2] - 2.0) < 0.06


def test_asked_while_placed_but_carried_away_the_scan_wins():
    occ, free = room('L')
    model = MapModel(occ, free, RES, 0.0, 0.0)
    x, y, yaw = 2.37, 1.81, math.radians(37)
    me = stand_in(model=model, done=True, _believed=lambda: (6.5, 1.0, 0.0))     # where she was; she is not
    verdict, why, cands, accept, _ = WhereAmI._search(me, 'asked', cast(occ, x, y, yaw), None)
    assert verdict == 'placed' and why.startswith('not where she was'), why
    assert me._standing == 'elsewhere' and accept == 0.55
    assert math.hypot(cands[0][1] - x, cands[0][2] - y) < 0.06
    assert any('not where she was' in m for m in me.log.lines)


def test_only_a_robot_with_a_position_is_treated_so():
    occ, free = room('L')
    model = MapModel(occ, free, RES, 0.0, 0.0)
    pts = cast(occ, 2.37, 1.81, math.radians(37))
    # not placed yet: the whole map, at the full bar, as before
    me = stand_in(model=model, done=False, _believed=lambda: (2.3, 1.8, 0.6))
    verdict, why, _, accept, _ = WhereAmI._search(me, 'asked', pts, None)
    assert verdict == 'placed' and me._standing is None and accept == 0.55 and 'where she was' not in why
    # placed, but nothing to carry her position forward with: the same
    me = stand_in(model=model, done=True, _believed=lambda: None)
    assert WhereAmI._search(me, 'asked', pts, None)[3] == 0.55 and me._standing is None
