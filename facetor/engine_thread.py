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

"""A whole thread changed to a number of sides per turn.

A CAD export cuts each surface of a thread its own way: the crest, the root and the two flanks are
strips of a hundred faces per turn whose lines don't meet, the heaviest part of a screw. One of them
alone can't be made lighter, the next ones hold both its borders. Together they all slide along the same
motion, a turn around the axis with an advance: lines at even angles around that axis cut them all, and
meet from one to the next. The edges that run along the thread stay, straight from one line to the next.
"""

import math
import traceback
from collections import deque

import numpy as np
from mathutils import Vector

from .attributes import F_ID
from .core import ordered
from .engine_field import (DEBUG, SLIP, TAU, Refuse, _clear, _cut, _direction, _motions, _place, _read, _segments, _surface,
                           _tree, _wrap, across_axis, corner_normals, finish, ids, keep_edges, start)
from .memo import cached

MAX_FACES = 20000
ALONE_ERR = ("Select the whole thread, its flanks with its crest and its root. "
             "One surface of a thread is held on both sides by the next ones.")
FAILED_ERR = "This thread can't be rebuilt with this number of segments per turn. Its ends would fold."


def _slips(P, N, motion):
    """How far each point is from sliding along the surface in this motion."""
    w, d = motion
    V = np.cross(w, P) + d
    return np.abs((V * N).sum(1)) / np.maximum(np.sqrt((V ** 2).sum(1)), 1e-12)


def _span(f, c, a):
    """The angle around the axis a face covers."""
    x = a.orthogonal().normalized()
    y = a.cross(x)
    t = [math.atan2((v.co - c).dot(y), (v.co - c).dot(x)) for v in f.verts]
    d = [_wrap(u - t[0]) for u in t]
    return max(d) - min(d)


def _read_thread(sel, normals=None):
    """(point, axis, advance per radian, faces of the thread, faces turned around its axis), or Refuse.
    normals: the corners' ones, for the faces whose middle says less (a triangle at an end)."""
    P = np.array([f.calc_center_median_weighted()[:] for f in sel])
    N = np.array([f.normal[:] for f in sel])
    n = len(sel)
    on = np.ones(n, bool)
    for _ in range(12):
        _, moves, _, size = _motions(P[on], N[on])
        motion = moves[0]
        slip = _slips(P, N, motion)
        # the faces that slide worst go: the ends of the thread, a screw's head
        limit = max(2 * SLIP, 0.6 * slip[on].max())
        new = slip < limit
        if new.sum() < max(24, 0.3 * n):
            raise Refuse("no thread")
        if limit <= 2 * SLIP and (new == on).all():
            break
        on = new
    if normals is not None:
        # once more from the corners, exact on a face shaded smooth, with the faces that slide best
        own = np.repeat(np.arange(n), [len(f.verts) for f in sel])
        Q = np.array([v.co[:] for f in sel for v in f.verts])
        M = np.array([normals[f.index, v.index][:] for f in sel for v in f.verts])
        for _ in range(4):
            mean = np.sqrt(np.bincount(own, _slips(Q, M, motion) ** 2, n) / np.bincount(own, minlength=n))
            best = (mean < min(SLIP, 3 * np.median(mean[on])))[own]
            if best.sum() < 100:
                break
            motion = _motions(Q[best], M[best])[1][0]
        slip = _slips(P, N, motion)
    w, d = motion
    ww = float(w @ w)
    if ww < 1e-18:
        raise Refuse("no thread")
    step = float(w @ d) / ww
    if abs(step) * TAU < 0.02 * size:
        raise Refuse("no advance along the axis")
    around = (w, d - w * step)
    turned = _slips(P, N, around)
    c, a = Vector(np.cross(w, d) / ww), Vector(w / math.sqrt(ww))
    if normals is not None:
        # a face shaded smooth is told by its corners. By its middle only when it is no wider than the
        # others: the wall of a slot has its middle turned around the axis too
        spans = np.array([_span(f, c, a) for f in sel])
        wide = spans > 1.5 * np.median(spans[slip < 2 * SLIP])
        for old, m in ((slip, motion), (turned, around)):
            mean = np.sqrt(np.bincount(own, _slips(Q, M, m) ** 2, n) / np.bincount(own, minlength=n))
            old[:] = np.where(wide, mean, np.minimum(old, mean))
    good = slip < 2 * SLIP
    if (good & (turned > 2 * SLIP)).sum() < 24:
        raise Refuse("no advance along the axis")
    return c, a, step, [f for f, g in zip(sel, good) if g], \
        [f for f, g, t in zip(sel, good, turned) if not g and t < 2 * SLIP and not across_axis(f, a)]


def _winding(faces, c, a):
    """How far the faces go around the axis, followed from one to the next: a strip that winds goes on past
    a whole turn, a ring comes back to its start."""
    x = a.orthogonal().normalized()
    y = a.cross(x)

    def angle(f):
        d = f.calc_center_median() - c
        return math.atan2(d.dot(y), d.dot(x))
    left, most = set(faces), 0.0
    for first in faces:
        if first not in left:
            continue
        left.discard(first)
        at, todo = {first: angle(first)}, deque([first])
        while todo:
            f = todo.popleft()
            for e in f.edges:
                for g in e.link_faces:
                    if g in left:
                        left.discard(g)
                        at[g] = at[f] + _wrap(angle(g) - at[f])
                        todo.append(g)
        most = max(most, max(at.values()) - min(at.values()))
    return most


@cached
def is_thread(bm, faces):
    """"whole" when a thread is selected, alone or with the part it is cut in, "one" for one of its surfaces,
    a strip that winds around a cylinder or a cone, else ""."""
    if not 24 <= len(faces) <= MAX_FACES or all(len(f.verts) == 4 for f in faces):
        return ""               # (quads all along are a grid: its two ways are changed there)
    faces = ordered(faces)
    try:
        c, a, step, thread, _ = _read_thread(faces)
        along = [f.calc_center_median().dot(a) for f in thread]
        # (a bent fillet slides along a screw motion too, but never goes all the way around)
        x = a.orthogonal().normalized()
        y = a.cross(x)
        turn = sorted(math.atan2(d.dot(y), d.dot(x)) for d in (f.calc_center_median() - c for f in thread))
        gap = max((t - s) % TAU for s, t in zip(turn, turn[1:] + turn[:1]))
        # (nor does a ring's face stop before the next turn: a ring hardly advances)
        tall = sorted(max(h) - min(h) for h in ([v.co.dot(a) for v in f.verts] for f in thread))
        if gap < TAU / 6 and max(along) - min(along) > 1.5 * TAU * abs(step) and tall[len(tall) // 2] < TAU * abs(step):
            return "whole"
    except Refuse:
        pass
    try:
        kind, c, a = _surface(np.array([f.calc_center_median_weighted()[:] for f in faces]),
                              np.array([f.normal[:] for f in faces]))
    except Refuse:
        return ""
    return "one" if kind == "turn" and _winding(faces, c, a) > 1.5 * TAU else ""


def _field(sel, normals, count, uv, shift=0.0):
    """The thread's field, one line at each even angle around its axis, with its edges to keep."""
    c, a, step, thread, turned = _read_thread(sel, normals)
    s = _read(ordered(thread + turned), normals, count, uv, surface=("turn", c, a))
    if not s["full"]:
        raise Refuse("not all the way around")
    keep_edges(s, normals, count, shift, step, set(thread))
    # what runs along the thread on its border: the next surfaces weren't selected
    picked = set(sel)
    held = sum(e.calc_length() for e in s["border"] if e in s["along"] and
               any(g not in picked and not across_axis(g, a) for g in e.link_faces))
    s["alone"] = held > 0.15 * sum(e.calc_length() for e in s["along"])
    return s


def _guarded(fn):
    try:
        return fn()
    except Refuse as why:
        if DEBUG:
            print("engine_thread:", why)
    except Exception:
        if DEBUG:
            traceback.print_exc()
    return None


def thread_count(bm, obj):
    """The sides per turn now, None when they can't be read."""
    sel = [f for f in bm.faces if f.select]
    bm.faces.index_update()
    bm.verts.index_update()

    def read():
        normals = corner_normals(obj, sel)
        if is_thread(bm, sel) == "one":
            P, N = (np.array(x) for x in zip(*((v.co[:], normals[f.index, v.index][:]) for f in sel for v in f.verts)))
            return _segments(_read(sel, normals, 3, None, surface=_surface(P, N)))
        return _segments(_field(sel, normals, 3, None))
    return _guarded(read)


def thread_change(bm, obj, count, shift=0.0):
    """The selected thread changed to `count` sides per turn. Returns (error or None, direction to draw)
    (the mesh is left changed on an error: restore it). shift: the lines turned by a part of a segment."""
    if count < 3:
        return "Three segments per turn is the minimum. This is a thread.", None
    sel, normals, before = start(bm, obj, MAX_FACES)
    alone = []

    def change():
        s = _field(sel, normals, count, bm.loops.layers.uv.active, shift)
        if s["alone"]:
            alone.append(True)
            raise Refuse("one surface of a thread")
        inside, fl = set(s["sel"]), bm.faces.layers.int[F_ID]
        rest = set()
        for f in sel:
            if f not in inside:
                f[fl] = f.index + 1         # its id again: not part of the change
                rest.add(f.index + 1)
        before["tree"] = _tree(s["sel"])
        before["sag"] = s["sag"]
        s["ids"] = ids(bm)
        s["rail ids"] = {e[s["ids"][1]] for e in s["rails"]}
        _place(s)
        drawn = [_direction(s, before["tree"][0])]
        _clear(bm, s, _cut(bm, s))
        return drawn, rest
    done = _guarded(change)
    if alone:
        return ALONE_ERR, None
    if done is None or not finish(bm, before):
        return FAILED_ERR, None
    fl = bm.faces.layers.int[F_ID]
    for f in bm.faces:
        if f[fl] in done[1]:
            f.select = True
    return None, done[0]
