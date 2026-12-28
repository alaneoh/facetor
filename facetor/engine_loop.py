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

"""Lines of edges selected on a surface, without any face: only these lines change. The faces that touch
a line are built again between it and the next lines, which stay as they are, so they become n-gons
where the numbers differ. A line can be open or go around, on any surface; its straight stretches and
its sharp corners stay (grid.resample_bands). Select the faces to change the whole surface.
"""
import math
from types import SimpleNamespace

import bmesh
from mathutils import Vector

from .core import Grid, _cr_point, edge_between, fit_circle, keep_closed, keep_open, ordered
from .engine_curves import read_chain, row_links
from .grid import NOT_ROUND, _uv_split, curved_runs, resample_bands
from .holes import tube_loop
from .outline import outline_arc_points
from .safety import guarded

READ_ERR = "These edges can't change on their own. Select the faces around them to change the surface."
TEAR_ERR = "These edges can't have this number of segments. The faces around them would tear."
OTHER_WAY = "Only the selected edges change. Select the faces around them to change the other direction."
CORNER = math.radians(80)
CLOSED_SHAPE = "Set the shape back to Keep. A line that goes all around has no corner."


def lines(bm):
    """The selected edges as lines: [(vertices in order, closed)], or None when they aren't lines on a
    surface (faces selected, a crossing, a single edge, the rim of a hole)."""
    if any(f.select for f in bm.faces):
        return None
    adj = {}
    for e in bm.edges:
        if e.select:
            for v in e.verts:
                adj.setdefault(v, []).append(e)
    if not adj or any(len(es) > 2 for es in adj.values()):
        return None
    out, seen = [], set()
    ends = [v for v in ordered(adj) if len(adj[v]) == 1]
    for v0 in ends + ordered(adj):
        if v0 in seen:
            continue
        line, prev = [v0], None
        seen.add(v0)
        while True:
            e = next((x for x in adj[line[-1]] if x is not prev), None)
            v = e.other_vert(line[-1]) if e else None
            if v is None or v in seen:
                break
            line.append(v)
            seen.add(v)
            prev = e
        closed = len(adj[v0]) == 2
        if len(line) < 3 or closed and not tube_loop(bm, line):
            return None
        out.append((line, closed))
    return out


def arcs(line, closed):
    """The stretches of a line that take the number: [(first, last)], [None] for all of it, [] when
    nothing is round."""
    if len(line) == 3 and not closed:
        return [None]
    g = Grid()
    g.n, g.cyclic = (len(line), 1), (closed, False)
    g.V = {(a, 0): v for a, v in enumerate(line)}
    runs = resample_bands(g, 0)
    if runs == [None] and not closed and not curved_runs(g, 0):
        # no arc was found in it: a flat side between two chamfers isn't one
        steps = [b.co - a.co for a, b in zip(line, line[1:])]
        if max(d.length for d in steps) > 2.5 * min(d.length for d in steps) or \
                any(a.angle(b, 0.0) > CORNER for a, b in zip(steps, steps[1:])):
            return []
    return runs


def columns(bm, found):
    """True if S has something to change: one line across a stretch that hardly bends, whose columns between the two
    lines next to it can be cut again (engine_curves.chain_columns_change)."""
    info = read_chain(bm) if len(found) == 1 else None
    return bool(info) and all(abs(f.normal.dot(info["nrm"])) < 0.2 for faces, _, _ in info["sides"] for f in faces)


def count(line, closed):
    """The number shown for a line."""
    runs = arcs(line, closed)
    if not runs or runs == [None]:
        return len(line) - (0 if closed else 1)
    return max(b - a for a, b in runs)


def _side(line, first, uv_layers):
    """What lies on one side of a line (its first vertex again at the end when it is closed): (faces,
    their other border in order, {border vertex: positions on the line it is joined to}, the positions
    where the UVs are cut across the line). None if it can't be read, () at the border of the mesh."""
    n = len(line) - 1
    closed = line[0] is line[-1]
    edges = [edge_between(a, b) for a, b in zip(line, line[1:])]
    own = []
    for i, e in enumerate(edges):
        own.append(next((l.face for l in e.link_loops if (l.vert is line[i]) == first), None))
    if not any(own):
        return ()
    if not all(own):
        return None
    faces, rungs, cuts = dict.fromkeys(own), {}, set()
    for i in range(0 if closed else 1, n):
        # from one edge of the line to the next, around the vertex between them
        v, f, e = line[i], own[i - 1], edges[i - 1]
        for _ in range(64):
            e = next(x for x in f.edges if x is not e and v in x.verts)
            if e is edges[i]:
                break
            if len(e.link_faces) != 2:
                return None
            rungs.setdefault(e.other_vert(v), []).append(i)
            if e.seam or _uv_split(e, uv_layers):
                cuts.add(i)
            f = e.link_faces[0] if e.link_faces[1] is f else e.link_faces[1]
            faces[f] = None
        else:
            return None
    drawn, nxt = set(edges), {}
    for f in faces:
        for l in f.loops:
            if l.edge in drawn or any(g is not f and g in faces for g in l.edge.link_faces):
                continue
            a, b = (l.link_loop_next.vert, l.vert) if first else (l.vert, l.link_loop_next.vert)
            if a in nxt:
                return None
            nxt[a] = b
    start = line[0] if not closed else next((v for v, at in rungs.items() if 0 in at and v in nxt), None)
    if start is None or start not in nxt:
        return None
    path = [start]
    while len(path) <= len(nxt):
        path.append(nxt[path[-1]])
        if path[-1] is (start if closed else line[-1]):
            break
        if path[-1] not in nxt:
            return None
    if len(path) != len(nxt) + 1:
        return None
    on, inner = set(path), {e for f in faces for e in f.edges if e not in drawn and all(g in faces for g in e.link_faces)}
    ends = {}
    for v, at in rungs.items():
        # a line across with a vertex in its middle: followed up to the border
        seen = {line[i] for i in at}
        while v not in on:
            seen.add(v)
            v = next((e.other_vert(v) for e in v.link_edges if e in inner and e.other_vert(v) not in seen), None)
            if v is None:
                return None
        ends.setdefault(v, []).extend(at)
    return list(faces), path, ends, cuts


def _row(line, path, rungs, at, closed):
    """The part of the border across from the line: (its first and last position in path, the place along
    the line of each of its vertices). What comes before and after are the sides at the line's ends."""
    lo, hi = 0, len(path) - 1
    met = [k for k in range(1, hi) if path[k] in rungs]
    if not closed and len(met) == 1 and hi == 2:
        lo = hi = 1                 # the faces close on one vertex, like the pole of a dome
    elif not closed and met:
        # the corners: where the ends of the line would be, moved like the vertices next to them
        def corner(end, k, those):
            to = path[k].co - line[(min if end is line[0] else max)(rungs[path[k]])].co + end.co
            return min(those, key=lambda j: (path[j].co - to).length)
        lo = corner(line[0], met[0], range(0, met[0] + 1))
        hi = corner(line[-1], met[-1], range(max(met[-1], lo), hi + 1))
    elif not closed:
        def leaves(a, b, t):
            d = b.co - a.co
            return d.length < 1e-12 or abs(d.normalized().dot(t)) < 0.7
        t0, t1 = (line[1].co - line[0].co).normalized(), (line[-1].co - line[-2].co).normalized()
        while lo < hi and leaves(path[lo], path[lo + 1], t0):
            lo += 1
        while hi > lo and leaves(path[hi - 1], path[hi], t1):
            hi -= 1
        if lo >= hi:
            a, b = line[0].co, line[-1].co
            lo = hi = max(range(1, len(path) - 1), key=lambda k: (path[k].co - a).length + (path[k].co - b).length)
    known = {lo: at[0], hi: at[-1]} if hi > lo else {lo: at[0]}
    for k in range(lo + 1, hi):
        if path[k] in rungs:
            ks = rungs[path[k]]
            known[k] = sum(at[i] for i in ks) / len(ks)
    place, ks = [], sorted(known)
    for a, b in zip(ks, ks[1:]):
        seg = [(path[k + 1].co - path[k].co).length for k in range(a, b)]
        done, total = 0.0, sum(seg) or 1.0
        for s in seg:
            place.append(known[a] + (known[b] - known[a]) * done / total)
            done += s
    place.append(known[ks[-1]])
    for k in range(1, len(place)):
        place[k] = max(place[k], place[k - 1])
    return lo, hi, place


def _tangent(pts):
    """The direction of a curve at its first point."""
    fit = fit_circle(pts) if len(pts) > 2 else None
    d = pts[1] - pts[0]
    if fit and fit[3] < 0.01 * fit[2]:
        t = fit[1].cross(pts[0] - fit[0]).normalized()
        return t if t.dot(d) > 0 else -t
    return d.normalized()


def _kept(pts, number):
    """The points of an open curve cut into `number` segments."""
    fit = fit_circle(pts) if len(pts) > 3 else None
    if fit is None or fit[3] < 0.01 * fit[2]:
        return keep_open(pts, number)
    # a curve that bends more in places keeps its points closer there, like the lines beside it
    ext, m, out = [pts[0] * 2 - pts[1]] + pts + [pts[-1] * 2 - pts[-2]], len(pts) - 1, []
    for i in range(number + 1):
        k = min(i * m // number, m - 1)
        out.append(_cr_point(*ext[k:k + 4], i * m / number - k))
    return out


def _arc_points(vs, number, op, profile):
    pts = [v.co.copy() for v in vs]
    if op.shape == "KEEP":
        return _kept(pts, number), None
    far = 10.0 * sum((b - a).length for a, b in zip(pts, pts[1:]))
    arc = {"chain": vs, "pa": SimpleNamespace(co=pts[0] - _tangent(pts) * far),
           "pb": SimpleNamespace(co=pts[-1] - _tangent(pts[::-1]) * far)}
    return outline_arc_points(arc, number, op.shape, op.profile_shape, 1.0, profile)


def _points(line, closed, number, op, profile):
    """(error, the line's new points, the first one again at the end when it is closed)."""
    if not closed:
        pts, err = _arc_points(line, number, op, profile)
        return err, pts
    if op.shape != "KEEP":
        return CLOSED_SHAPE, None
    pts = keep_closed([v.co.copy() for v in line[:-1]], number, None, 0)
    return None, pts + pts[:1]


def _lengths(pts):
    out = [0.0]
    for a, b in zip(pts, pts[1:]):
        out.append(out[-1] + (b - a).length)
    return out


def _read(line, closed, uv_layers=()):
    """(line, the two sides), a closed line turned so that it starts, and ends, on a vertex joined to the
    next lines on both sides, on a cut of the UVs if there is one. None if it can't be read."""
    best = None
    for s in range(len(line)) if closed else (0,):
        turned = line[s:] + line[:s + 1] if closed else line
        sides = [_side(turned, first, uv_layers) for first in (True, False)]
        if None not in sides and any(sides) and not (
                sides[0] and sides[1] and set(sides[0][0]) & set(sides[1][0])):
            if not closed or any(side and 0 in side[3] for side in sides):
                return turned, sides
            best = best or (turned, sides)
    return best


def _on_cuts(line, closed, pts, cuts):
    """The points with one on each cut of the UVs, the others spread evenly between them (a face across a
    cut has no UVs that fit)."""
    n, at, old_at = len(pts) - 1, _lengths(pts), _lengths([v.co for v in line])
    pins = {0: 0.0, n: old_at[-1]}
    last = 0
    for i in sorted(cuts):
        # the nearest point still free, never an end of the line; further than that the line would lose
        # its shape, and the face across the cut is mostly on one side
        u = old_at[i] / old_at[-1] * n
        k = min(max(last + 1, round(u)), n - 1)
        if k > last and abs(k - u) < 0.6:
            pins[k], last = old_at[i], k
    if len(pins) == 2:
        return pts
    fine = keep_closed([v.co.copy() for v in line[:-1]], 64 * n, None, 0) if closed else _kept([v.co.copy() for v in line], 64 * n)
    fine += fine[:1] if closed else []
    fine_at, ks, out = _lengths(fine), sorted(pins), []
    for a, b in zip(ks, ks[1:]):
        out += [pins[a] + (pins[b] - pins[a]) * (k - a) / (b - a) for k in range(a, b)]
    new, j = [], 0
    for k, u in enumerate(out):
        u *= fine_at[-1] / old_at[-1]
        while j < len(fine) - 2 and fine_at[j + 1] < u:
            j += 1
        step = fine_at[j + 1] - fine_at[j]
        new.append(fine[j].lerp(fine[j + 1], (u - fine_at[j]) / step if step else 0.0))
    for k, u in pins.items():
        if 0 < k < n:
            new[k] = line[old_at.index(u)].co.copy()
    return [pts[0]] + new[1:] + [pts[-1]]


def change(bm, line, closed, number, op, profile=None):
    """One line with `number` segments on each of its arcs. Returns (error, the pairs of vertices of its
    edges)."""
    runs = arcs(line, closed)
    if not runs:
        return NOT_ROUND, None
    n = len(line)
    if runs == [None]:
        err, new = _change(bm, line, closed, number, op, profile)
        return err, None if err else list(zip(new, new[1:]))
    out, taken = [], set()
    for a, b in runs:
        err, new = _change(bm, [line[k % n] for k in range(a, b + 1)], False, number, op, profile)
        if err:
            return err, None
        out += zip(new, new[1:])
        taken |= {k % n for k in range(a, b)}
    return None, out + [(line[k], line[(k + 1) % n]) for k in range(n if closed else n - 1) if k not in taken]


def _change(bm, line, closed, number, op, profile):
    """One arc, or a whole line that goes around: (error, its vertices)."""
    if closed and number < 3:
        return "Use 3 segments or more. These edges go all around.", None
    found = _read(line, closed, bm.loops.layers.uv.values())
    if found is None:
        return READ_ERR, None
    line, sides = found
    err, pts = _points(line, closed, number, op, profile)
    if err:
        return err, None
    cuts = {i for side in sides if side for i in side[3] if 0 < i < len(line) - 1}
    if cuts and op.shape == "KEEP":
        pts = _on_cuts(line, closed, pts, cuts)
    old_at, at = _lengths([v.co for v in line]), _lengths(pts)
    at = [a * old_at[-1] / (at[-1] or 1.0) for a in at]
    plans = []
    for first, side in zip((True, False), sides):
        if not side:
            continue
        faces, path, rungs, _ = side
        lo, hi, place = _row(line, path, rungs, old_at, closed)
        m = hi - lo
        if len(faces) == 1 and _flat(faces[0]):
            links = [(0, 0), (number, m)]       # a flat face beside the line only follows it
        else:
            links = row_links(at, place, m == 0 or number < m)
        plans.append((first, faces[0].material_index, faces[0].smooth, path, lo, hi, links))
    old = ordered({f for side in sides if side for f in side[0]})
    around = ordered({e for f in old for e in f.edges})

    def do():
        bmesh.ops.delete(bm, geom=old, context="FACES_ONLY")
        for a, b in zip(line, line[1:]):
            e = edge_between(a, b)
            if e is not None and not e.link_faces:
                bm.edges.remove(e)
        bmesh.ops.delete(bm, geom=line[1:-1], context="VERTS")
        N = [line[0]] + [bm.verts.new(p) for p in pts[1:-1]] + [line[-1]]
        for first, mat, smooth, path, lo, hi, links in plans:
            for (i0, k0), (i1, k1) in zip(links, links[1:]):
                vs = N[i0:i1 + 1]
                if not closed and i1 == number:
                    vs += path[hi + 1:-1][::-1]
                vs += path[lo + k0:lo + k1 + 1][::-1]
                if not closed and i0 == 0:
                    vs += path[1:lo][::-1]
                vs = [v for v, w in zip(vs, vs[1:] + vs[:1]) if v is not w]
                if len(vs) < 3:
                    continue
                f = bm.faces.new(vs if first else vs[::-1])
                f.material_index, f.smooth = mat, smooth
        bmesh.ops.delete(bm, geom=[e for e in around if e.is_valid and not e.link_faces], context="EDGES")
        return N

    ok, N = guarded(bm, do)
    return (None, N) if ok else (TEAR_ERR, None)


def _flat(f):
    size = f.calc_perimeter()
    c = f.calc_center_median()
    return all(abs((v.co - c).dot(f.normal)) < 1e-4 * size for v in f.verts)
