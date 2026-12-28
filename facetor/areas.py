# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Alanéo Houssart
#
# ***** BEGIN GPL LICENSE BLOCK *****
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
# ***** END GPL LICENSE BLOCK *****

"""Separate areas selected together: each one ends at the number asked for.

The modes read a selection as one part. Some change each surface they find (grids, strips), others take what
turns around one axis and leave the rest, or draw the lines of one surface on all of them. So the whole
selection is changed at once when every area gets its number that way, and else each area is changed on its
own, as if it were the only one selected. When one can't, nothing changes and the message says which."""

import math
from types import SimpleNamespace

import bmesh
from mathutils.bvhtree import BVHTree

from . import made, overlay_direction
from .safety import _restore
from .selection import Directions

MOST = 60                       # areas changed one after the other at most
BEND = math.radians(0.5)        # between two faces of a round surface
MOST_SURFACES = 24      # changed one after the other: ten seconds for these, a minute for a hundred
FEW = 6                 # surfaces large enough to try everything on each
NAME, SURF, ASIDE = "_facetor_area", "_facetor_surface", "_facetor_aside"
TOO_FEW = "follow the geometry that cuts it."       # the end of a refusal: no other way with that count


def separate(faces):
    """The faces in groups that share no vertex, in the order of `faces`."""
    left, out = dict.fromkeys(faces), []
    while left:
        f = next(iter(left))
        del left[f]
        area, stack = [], [f]
        while stack:
            x = stack.pop()
            area.append(x)
            for v in x.verts:
                for g in v.link_faces:
                    if g in left:
                        del left[g]
                        stack.append(g)
        out.append(area)
    return out


def bends(area):
    """False for flat faces only."""
    S = set(area)
    return any(len(fs) == 2 and fs[0].normal.angle(fs[1].normal, 0.0) > BEND
               for f in area for e in f.edges for fs in ([g for g in e.link_faces if g in S],))


def _own(op, obj, swap):
    """The count of what is selected, read alone."""
    was = op.swap, getattr(op, "_guessed", False)
    op.swap = swap
    try:
        n = op._current_count(SimpleNamespace(objects_in_mode_unique_data=[obj]))[0]
        return None if op._guessed else n
    finally:
        op.swap, op._guessed = was


def _across(op, obj, area):
    """True for a strip that has the number already, in its other direction. A round strip cut finely enough reads
    like a chamfer, from one side to the other (core.auto_direction): 6 x 1 changed to 16 x 1 then counts its 1.
    `area` is all that is selected."""
    n = op.segments
    if op.swap or n < 2 or len(area) != n or not _plain(op) or getattr(getattr(op, "_dirs", None), "follow", False):
        return False
    return _own(op, obj, False) == 1 and _own(op, obj, True) == n


def _plain(op):
    """True when only the number is asked for, no width and no other shape."""
    return getattr(op, "shape", "KEEP") == "KEEP" and abs(getattr(op, "width", 1.0) - 1.0) < 1e-6


def own_counts(op, obj, cut=None):
    """The count of each area in the operator's direction; None for one that has none. cut: gives the parts
    to read, in place of the areas."""
    bm = bmesh.from_edit_mesh(obj.data)
    sel = [f for f in bm.faces if f.select]
    act, parts = bm.faces.active, [p for p in (cut or separate)(sel) if bends(p)]
    out = []
    try:
        for p in parts:
            _select(sel, p)
            out.append(op.segments if _across(op, obj, p) else _own(op, obj, op.swap))
    finally:
        _select(sel, sel)
        bm.faces.active = act
    return out


def _select(faces, only):
    for f in faces:
        f.select = False
    for f in only:
        f.select = True


def _corners(f):
    return frozenset(tuple(round(x, 5) for x in v.co) for v in f.verts)


def _reached(op, obj, before, n):
    """True when each round area of `before` (its faces' corners) is still selected and has n segments."""
    bm = bmesh.from_edit_mesh(obj.data)
    sel = [f for f in bm.faces if f.select]
    trees = []
    for polys, _, _ in before:
        pts = [p for q in polys for p in q]
        ends = [0]
        for q in polys:
            ends.append(ends[-1] + len(q))
        trees.append(BVHTree.FromPolygons(pts, [range(a, b) for a, b in zip(ends, ends[1:])]))
    found = [[] for _ in before]
    for part in separate(sel):
        mids = [f.calc_center_median() for f in part[::max(1, len(part) // 5)]]
        far = [sum((t.find_nearest(c)[3] or 0.0) for c in mids) for t in trees]
        found[far.index(min(far))] += part
    act, dirs = bm.faces.active, getattr(op, "_dirs", None)
    op._dirs = Directions()     # (the directions of the part as it was aren't touched)
    try:
        for part, (_, was, round_one) in zip(found, before):
            if not round_one:
                continue
            if not part and op._gave_all and not was & {_corners(f) for f in bm.faces}:
                continue        # (with 4 sides an outline may lie nearer to the next surface inside)
            if not part:
                return False    # left out
            if op._gave_all and {_corners(f) for f in part} != was:
                continue        # the mode gave the number to all it changed: pieces of one ring are read badly alone
            _select(sel, part)
            if _own(op, obj, op.swap) != n and _own(op, obj, not op.swap) != n:
                return False
        return True
    finally:
        op._dirs = dirs
        _select(sel, sel)
        bm.faces.active = act


def _refusal(own, n, err):
    """Which area holds the change, and why."""
    first, _, why = err.partition(". ")
    if first.startswith("Several surfaces"):
        why = "It is made of several surfaces that don't change together."
    elif not why or not first.startswith("This "):
        return err              # what to do is said first
    which = "The surface with %d segments" % own if own and own != n else "One of the surfaces selected"
    return "%s can't have %d. %s" % (which, n, why)


def _shared(bm):
    """How many edges the selected surface shares with those already changed, whose faces are marked -1."""
    lay = bm.faces.layers.int[SURF]
    return sum(any(f[lay] == -1 for f in e.link_faces) and any(f.select for f in e.link_faces) for e in bm.edges)


def _beside(op, obj, alone):
    """The selected surface changed in its own direction. When that puts new vertices on the surfaces already done and the
    surface is round the other way too, like the corner of two fillets, that way if it leaves them alone."""
    bm = bmesh.from_edit_mesh(obj.data)
    snap, want = bm.copy(), _shared(bm)
    round_too = (_own(op, obj, not op.swap) or 1) > 1

    def back():
        _restore(bmesh.from_edit_mesh(obj.data), snap)
        bmesh.update_edit_mesh(obj.data)
    try:
        res = alone()
        if not round_too or not res[0] and _shared(bmesh.from_edit_mesh(obj.data)) == want:
            return res
        back()
        op.swap = not op.swap
        try:
            other = alone()
        finally:
            op.swap = not op.swap
        if not other[0] and _shared(bmesh.from_edit_mesh(obj.data)) == want:
            return other
        back()
        return res if res[0] else alone()
    finally:
        snap.free()


def _each(op, context, obj, alone, cut, start=0, split=None):
    """Each area changed as if it were the only one selected, from the area `start` on, or none: (error, did,
    infos), and the area that can't. split: surfaces that touch, in place of the areas."""
    name = SURF if split else NAME          # (an area may be a group of surfaces)
    bm = bmesh.from_edit_mesh(obj.data)
    parts = split(bm) if split else separate([f for f in bm.faces if f.select])
    if len(parts) > MOST:
        return ("Select fewer surfaces. More than %d at once can't be changed one by one." % MOST, False, []), 0
    flat = [not bends(p) for p in parts]
    if all(flat):
        flat = [False] * len(parts)
    # a new layer moves the faces' data: they are found again by index
    bm.faces.index_update()
    parts = [[f.index for f in p] for p in parts]
    lay = bm.faces.layers.int.new(name)
    bm.faces.ensure_lookup_table()
    for k, p in enumerate(parts):
        for i in p:
            bm.faces[i][lay] = k + 1
    plain = _plain(op)
    if getattr(op, "_dirs", None) is None:
        op._dirs = Directions()
    dirs, was, infos, seen, done = op._dirs, getattr(op, "_was", None), [], [], False
    uneven, tells = getattr(op, "_uneven_run", False), getattr(op, "_tells", False)
    first, known = dirs.samples.get(obj.name), set(dirs.known)
    try:
        for k in [start] + [k for k in range(len(parts)) if k != start]:
            bm = bmesh.from_edit_mesh(obj.data)
            lay = bm.faces.layers.int[name]
            _select(bm.faces, [f for f in bm.faces if f[lay] == k + 1])
            if not dirs.follow:
                dirs.samples.pop(obj.name, None)
                made.seed(op, obj)
            own = _own(op, obj, op.swap)
            op._was = {op.swap: own}
            has = plain and own == op.segments
            kept, op._uneven_run, op._tells = bm.copy() if has else None, False, has or tells
            if split and flat[k]:
                err, did, info = None, True, []         # a flat face between the round ones has nothing to count
            else:
                err, did, info = _beside(op, obj, alone) if split else alone()
            # its number may be one stretch's, or one surface's, the others have less
            has = has and not op._uneven_run and not (err and any(n not in (None, own) for n in own_counts(op, obj, cut)))
            uneven = uneven or op._uneven_run or not has
            if has:
                bm = bmesh.from_edit_mesh(obj.data)
                _restore(bm, kept)                  # it has the number: left as it is
                err, info = None, []
            if kept is not None:
                kept.free()
            if err or not (did or has):
                if not flat[k]:
                    return (_refusal(own, op.segments, err or "This surface can't be changed."), False, []), k
                info = ["flat faces kept"]
            infos += info
            seen += dirs.samples.get(obj.name, ()) if not dirs.follow else ()
            bm = bmesh.from_edit_mesh(obj.data)
            lay = bm.faces.layers.int[name]
            for f in bm.faces:
                if f.select:
                    f[lay] = -1
                elif f[lay] == k + 1:
                    f[lay] = -1 if split else 0         # (left as it was: still a part of the selection)
            bm.normal_update()
        _select(bm.faces, [f for f in bm.faces if f[lay] == -1])
        done = True
        return (None, True, list(dict.fromkeys(infos))), None
    finally:
        op._uneven_run, op._tells = uneven, tells
        # which way each area counts, for the change of the other direction on top of this one
        seen, dirs.known = seen if done else first, known
        if seen and not dirs.follow:
            dirs.samples[obj.name] = seen
        if was is None:
            if hasattr(op, "_was"):
                del op._was
        else:
            op._was = was
        bm = bmesh.from_edit_mesh(obj.data)
        lay = bm.faces.layers.int.get(name)
        if lay is not None:
            bm.faces.layers.int.remove(lay)
        bmesh.update_edit_mesh(obj.data)


def _set_aside(op, obj, parts, rest):
    """Runs rest() with the strips that have the number already left out of the selection, then selects them
    again. None when there are none."""
    bm = bmesh.from_edit_mesh(obj.data)
    if not any(len(p) == op.segments for p in parts):
        return None
    sel, act, dirs = [f for p in parts for f in p], bm.faces.active, getattr(op, "_dirs", None)
    first, known = (dirs.samples.get(obj.name), set(dirs.known)) if dirs else (None, None)
    have = []
    for p in parts:
        _select(sel, p)
        if _across(op, obj, p):
            have.append(p)
    _select(sel, sel)
    bm.faces.active = act
    if dirs:
        dirs.known = known
        if first is not None:
            dirs.samples[obj.name] = first
    if not have:
        return None
    if len(have) == len(parts):
        return None, True, []
    # a new layer moves the faces' data: they are found again by index
    bm.faces.index_update()
    have = [f.index for p in have for f in p]
    lay = bm.faces.layers.int.new(ASIDE)
    bm.faces.ensure_lookup_table()
    for i in have:
        bm.faces[i][lay] = 1
        bm.faces[i].select = False
    try:
        return rest()
    finally:
        bm = bmesh.from_edit_mesh(obj.data)
        lay = bm.faces.layers.int.get(ASIDE)
        if lay is not None:
            for f in bm.faces:
                if f[lay]:
                    f.select = True
            bm.faces.layers.int.remove(lay)


def change(op, context, obj, modes, whole, cut):
    """Several areas: `modes()` on all of them at once, else each one alone, as cleanly as when it is the only
    one selected, else `whole()`, the general methods too on all of them. None when there is only one area.
    cut: the surfaces of an area, where it is creased."""
    bm = bmesh.from_edit_mesh(obj.data)
    parts = separate([f for f in bm.faces if f.select])
    if len(parts) < 2 or getattr(op, "_as_is", False) or getattr(op, "width", 1.0) < 1e-4:
        return None
    res = _set_aside(op, obj, parts, lambda: change(op, context, obj, modes, whole, cut) or whole())
    if res is not None:
        return res
    before = [([[v.co.copy() for v in f.verts] for f in p], {_corners(f) for f in p}, bends(p)) for p in parts]
    snap = bm.copy()

    def back():
        bm = bmesh.from_edit_mesh(obj.data)
        _restore(bm, snap)
        bmesh.update_edit_mesh(obj.data)
        overlay_direction.clear(op)
    try:
        res = modes()
        if res[0].endswith(TOO_FEW) and not op._set_aside if res[0] else _reached(op, obj, before, op.segments):
            return res
        back()
        # (each surface of an area after the other only when no order of the areas does without)
        for op._chains in (False, True)[:1 + (op.segments > 2)]:
            res, k = _each(op, context, obj, whole, cut)
            if k:
                # an area that no longer can once the ones before it are changed: this one first
                back()
                again, _ = _each(op, context, obj, whole, cut, k)
                res = res if again[0] else again
            if not res[0]:
                return res
            back()
        other = whole()
        if not other[0] and _reached(op, obj, before, op.segments):
            return other
        back()
        return res
    finally:
        op._chains = True
        snap.free()


def surfaces(op, context, obj, alone, cut, split):
    """Surfaces that touch and that no method changes together: one after the other, each with the number, or none.
    The one that can't goes first."""
    bm = bmesh.from_edit_mesh(obj.data)
    parts = split(bm)
    # (under 3 segments a large group would be long for nothing: the 1 of a 16 being typed)
    if not parts or len(parts) > (MOST_SURFACES if op.segments > 2 else FEW) or sum(bends(p) for p in parts) < 2:
        return "One surface.", False, []
    snap, k, tried = bm.copy(), 0, []
    try:
        while k not in tried and len(tried) < 3:
            tried.append(k)
            res, k = _each(op, context, obj, lambda: alone(len(parts) <= FEW), cut, k, split)
            if not res[0]:
                return res
            bm = bmesh.from_edit_mesh(obj.data)
            _restore(bm, snap)
            bmesh.update_edit_mesh(obj.data)
            overlay_direction.clear(op)
        return res
    finally:
        snap.free()
