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

"""General engine, fixed borders: a piece of a part of revolution bounded by one border loop
that doesn't go round the axis (a cylinder cut through both ends by a slanted plane: a sheet).
In the unrolled picture (angle, height) the regular grid of new columns and the old rows is
clipped by the border: the border stays where it is (its vertices kept, new ones on its edges
where a column or a row meets it), except stretches lying along a row, which are open ends of
rings and get the new columns like any ring."""

import math
import bmesh
import mathutils.kdtree
from mathutils import Vector

from .core import TAU, fit_circle, ordered
from .engine import Look
from .ragged import _area, _convex_pieces
from .revolution import _axis_candidates, _angles_frame, turns_around
from .safety import guarded
from .strips import selection_boundary

SNAP = 0.05         # of a step: a column closer than this to a border vertex goes through it
SHEET_ERR = "This piece of a part of revolution can't be rebuilt with this number of sides. Try another number."


def read_sheet(bm, faces):
    """The piece: axis, rows (h, r) and its border loop in the unrolled picture, or None."""
    loops = selection_boundary(faces)
    if not loops or len(loops) != 1 or len(loops[0]) < 6:
        return None
    loop = loops[0]
    allv = ordered({v for f in faces for v in f.verts})
    turned = turns_around(faces)
    for c, a in _line_axes(faces) + _axis_candidates(bm, faces):
        a = a.normalized()
        if not turned(c, a):
            continue
        s = _sheet_on_axis(faces, loop, allv, c, a)
        if s is not None:
            return s
    return None


def _line_axes(faces, most=6):
    """Axis candidates from the circles through the mesh's edge lines (a line of edges going
    straight on through vertices of 4 edges): on a piece of a part of revolution the rows are
    arcs of circles around the axis (a piece of a sheet gives PCA nothing to go on)."""
    fset = set(faces)
    edges = ordered({e for f in faces for e in f.edges})
    seen, lines = set(), []

    def onward(e, v):
        if len(v.link_edges) != 4:
            return None
        fs = set(e.link_faces)
        nxt = [x for x in v.link_edges if x is not e and not (set(x.link_faces) & fs)]
        return nxt[0] if len(nxt) == 1 and any(f in fset for f in nxt[0].link_faces) else None
    for e0 in edges:
        if e0 in seen:
            continue
        line = [e0]
        seen.add(e0)
        for v0 in e0.verts:
            e, v = e0, v0
            while True:
                e = onward(e, v)
                if e is None or e in seen:
                    break
                seen.add(e)
                line.append(e)
                v = e.other_vert(v)
        vs = {v for e in line for v in e.verts}
        if len(vs) >= 4:
            lines.append(ordered(vs))
    lines.sort(key=len, reverse=True)
    out = []
    for vs in lines:
        fit = fit_circle([v.co for v in vs])
        if fit is None:
            continue
        centre, normal, r, err = fit
        if err > 1e-3 * r:
            continue
        if any(abs(normal.dot(a)) > 1 - 1e-6 and ((centre - c) - a * (centre - c).dot(a)).length < 1e-4 * r
               for c, a in out):
            continue
        out.append((centre, normal))
        if len(out) >= most:
            break
    return out


def _sheet_on_axis(faces, loop, allv, c, a):
    u, w = _angles_frame(a)

    def hr(v):
        d = v.co - c
        h = d.dot(a)
        return h, (d - a * h).length
    rmax = max(hr(v)[1] for v in allv)
    if rmax < 1e-12:
        return None
    size = max(rmax, max(abs(hr(v)[0]) for v in allv))
    htol, rtol = size * 2e-4, rmax * 0.01
    # rows: clusters (h, r) of 3 vertices or more; every vertex off the border is on one
    rows, low = [], 0
    for v in sorted(allv, key=hr):
        h, r = hr(v)
        while low < len(rows) and h - rows[low]["h"] >= htol:
            low += 1            # too low for this vertex and every one after it
        for row in rows[low:]:
            if abs(row["h"] - h) < htol and abs(row["r"] - r) < rtol:
                row["verts"].append(v)
                break
        else:
            rows.append({"h": h, "r": r, "verts": [v]})
    rows = [row for row in rows if len(row["verts"]) >= 3]
    if len(rows) < 2 or min(row["r"] for row in rows) < 0.2 * rmax:
        return None
    rows.sort(key=lambda row: row["h"])
    if any(b["h"] - a2["h"] < 4 * htol for a2, b in zip(rows, rows[1:])):
        return None
    on_row = {v for row in rows for v in row["verts"]}
    lset = set(loop)
    if any(v not in on_row and v not in lset for v in allv):
        return None
    hs = [row["h"] for row in rows]

    def radius(h):
        """The profile's radius at height h (between rows), None off it."""
        if h < hs[0] - htol or h > hs[-1] + htol:
            return None
        k = max(0, min(len(hs) - 2, next((i for i in range(len(hs) - 1) if h <= hs[i + 1]), len(hs) - 2)))
        f = (h - hs[k]) / (hs[k + 1] - hs[k])
        return rows[k]["r"] + (rows[k + 1]["r"] - rows[k]["r"]) * min(max(f, 0.0), 1.0)
    for v in loop:
        h, r = hr(v)
        rr = radius(h)
        if rr is None or abs(rr - r) > max(rtol, 0.02 * rmax):
            return None
    # the loop unrolled: angle continuous along it; it must not go round the axis
    def ang(p):
        d = p - c
        return math.atan2(d.dot(w), d.dot(u))
    x = [ang(loop[0].co)]
    for v0, v1 in zip(loop, loop[1:]):
        x.append(x[-1] + ((ang(v1.co) - ang(v0.co) + math.pi) % TAU) - math.pi)
    back = x[-1] + ((ang(loop[0].co) - ang(loop[-1].co) + math.pi) % TAU) - math.pi
    if abs(back - x[0]) > 0.1 or max(x) - min(x) > TAU - 0.05:
        return None
    pts = [(x[i], hr(v)[0]) for i, v in enumerate(loop)]
    if abs(_area(pts)) < 1e-9:
        return None
    # the old columns: angles of the vertices of the fullest row
    full = max(rows, key=lambda row: len(row["verts"]))
    angs = sorted(ang(v.co) for v in full["verts"])
    gaps = [b - x0 for x0, b in zip(angs, angs[1:])]
    step_old = sorted(gaps)[len(gaps) // 2] if gaps else TAU / 8
    return dict(c=c, a=a, u=u, w=w, rows=rows, loop=loop, pts=pts, htol=htol, rtol=rtol,
                radius=radius, step_old=step_old, base_old=angs[0], faces=faces, fset=set(faces))


def sheet_count(s):
    """The piece's own number of sides (whole turn)."""
    return max(3, int(round(TAU / s["step_old"])))


def plan_sheet(s, count):
    """Border points kept / added, grid points and the cells. Returns an error or None."""
    loop, pts, rows, fset = s["loop"], s["pts"], s["rows"], s["fset"]
    n = len(loop)
    ys = [row["h"] for row in rows]
    step = TAU / count
    # phase: an old column stays when the count doesn't change, else the middle of the piece
    xs = [p[0] for p in pts]
    lo, hi = min(xs), max(xs)
    if count == sheet_count(s):
        base = s["base_old"]
    else:
        base = (lo + hi) / 2 - step / 2
    k0 = math.floor((lo - base) / step) + 1
    cols = []
    while base + k0 * step < hi:
        cols.append(base + k0 * step)
        k0 += 1
    # a column a hair beside a border vertex would cross the border next to it and leave a
    # needle between them: it goes through that vertex instead. Where the border turns back
    # across it there (the tip of the piece, a notch) it would cut it twice: it goes, the cell
    # beside it widens.
    n0 = len(pts)
    snapped = []
    for X in cols:
        near = [i for i in range(n0) if abs(pts[i][0] - X) < SNAP * step]
        if not near:
            snapped.append(X)
            continue
        i = min(near, key=lambda i: abs(pts[i][0] - X))
        if (pts[i][0] - pts[i - 1][0]) * (pts[(i + 1) % n0][0] - pts[i][0]) < 0:
            continue
        snapped.append(pts[i][0])
    cols = snapped
    if not cols:
        return "Use more sides. This piece is narrower than one side at this number."
    ytol = s["htol"]
    xtol = 1e-6

    def on_row(y):
        return next((r for r, yr in enumerate(ys) if abs(y - yr) < ytol), None)

    def held(v):
        return any(f not in fset for f in v.link_faces) or \
            any(not any(f in fset for f in e.link_faces) for e in v.link_edges)
    # border vertices: a vertex inside a stretch lying along one row (an open ring end) goes
    # unless something else holds it; the others stay
    keep = []
    for i, v in enumerate(loop):
        r0, r1, r2 = on_row(pts[i - 1][1]), on_row(pts[i][1]), on_row(pts[(i + 1) % n][1])
        keep.append(not (r1 is not None and r0 == r1 == r2) or held(v))
    # the border with its crossings: [(x, y, key, where)], where = ("old", v) / ("edge", a, b, f)
    # (on an old border edge) / ("ring", row) (on an open ring end: on the profile)
    border = []
    idx = [i for i in range(n) if keep[i]]
    if len(idx) < 3:
        return "Select a larger piece. This one has too few fixed points on its border."
    for j, i in enumerate(idx):
        i1 = idx[(j + 1) % len(idx)]
        p, q = pts[i], pts[i1]
        border.append((p[0], p[1], ("v", loop[i]), ("old", loop[i])))
        along = (i1 - i) % n != 1          # free vertices skipped: a stretch along a row
        row = on_row(p[1]) if along else None
        cuts = []
        for X in cols:
            if (p[0] - X) * (q[0] - X) < 0 and abs(q[0] - X) > xtol and abs(p[0] - X) > xtol:
                cuts.append((X - p[0]) / (q[0] - p[0]))
        for Y in ys:
            if (p[1] - Y) * (q[1] - Y) < 0 and abs(q[1] - Y) > ytol and abs(p[1] - Y) > ytol:
                cuts.append((Y - p[1]) / (q[1] - p[1]))
        for f in sorted(set(round(t, 12) for t in cuts)):
            X, Y = p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f
            if row is not None:
                where = ("ring", row, X)
            else:
                where = ("edge", loop[i], loop[i1], f)
            border.append((X, Y, ("b", i, f), where))
    # grid points inside the piece
    grid = {}
    for k, X in enumerate(cols):
        for r, Y in enumerate(ys):
            if _inside((X, Y), border, xtol, ytol):
                grid[(k, r)] = (X, Y)
    # known points for the clipping: every intersection must be one of them
    known = [(b[0], b[1], b[2]) for b in border] + [(X, Y, ("g", k, r)) for (k, r), (X, Y) in grid.items()]
    tree = mathutils.kdtree.KDTree(len(known))
    sx = 1.0 / max(hi - lo, 1e-9)
    sy = 1.0 / max(ys[-1] - ys[0], 1e-9)
    for i, (X, Y, _) in enumerate(known):
        tree.insert((X * sx, Y * sy, 0.0), i)
    tree.balance()

    def lookup(X, Y):
        co, i, d = tree.find((X * sx, Y * sy, 0.0))
        if d > 1e-5:
            raise ValueError("a cell's corner isn't a known point")
        return known[i]
    P = [(b[0], b[1], b[2]) for b in border]
    if _area(P) < 0:
        P = P[::-1]
    xs_lines = [-1e9] + cols + [1e9]
    ys_lines = [-1e9] + ys + [1e9]
    cells = []
    for kx in range(len(xs_lines) - 1):
        strip = _clip_side(P, 0, xs_lines[kx], True, lookup, xtol)
        strip = [q for piece in strip for q in _clip_side(piece, 0, xs_lines[kx + 1], False, lookup, xtol)]
        for ky in range(len(ys_lines) - 1):
            for piece in strip:
                part = _clip_side(piece, 1, ys_lines[ky], True, lookup, ytol)
                part = [q for pc in part for q in _clip_side(pc, 1, ys_lines[ky + 1], False, lookup, ytol)]
                for q in part:
                    if len(q) >= 3 and abs(_area(q)) > 1e-12:
                        cells += _convex_pieces(q)
    s.update(cols=cols, border=border, grid=grid, cells=cells, ys=ys, keep=keep)
    return None


def _inside(p, border, xtol, ytol):
    """Point strictly inside the border polygon (even-odd), not on it."""
    x, y = p
    n = len(border)
    inside = False
    for i in range(n):
        x0, y0 = border[i - 1][:2]
        x1, y1 = border[i][:2]
        # on an edge: not inside
        dx, dy = x1 - x0, y1 - y0
        ln = math.hypot(dx, dy)
        if ln > 1e-15:
            t = ((x - x0) * dx + (y - y0) * dy) / (ln * ln)
            if -1e-9 <= t <= 1 + 1e-9 and abs((x - x0) * dy - (y - y0) * dx) / ln < 1e-7:
                return False
        if (y0 > y) != (y1 > y):
            xc = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            if xc > x:
                inside = not inside
    return inside


def _clip_side(P, axis, val, keep_ge, lookup, tol):
    """The polygon P [(x, y, key)] on one side of the line coordinate[axis] = val, as a list of
    polygons (a polygon touching the line at several stretches comes out in pieces). New points
    where an edge crosses the line are known points (lookup)."""
    if abs(val) > 1e8:
        return [P]

    def side(p):
        d = p[axis] - val
        return 0 if abs(d) <= tol else (1 if d > 0 else -1) * (1 if keep_ge else -1)
    out = []
    for i in range(len(P)):
        p, q = P[i - 1], P[i]
        sp, sq = side(p), side(q)
        if sp * sq < 0:
            t = (val - p[axis]) / (q[axis] - p[axis])
            X, Y = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
            out.append(lookup(X, Y))
        if sq >= 0:
            out.append(q)
    if len(out) < 3:
        return []
    return _split_repeats(out)


def _split_repeats(P):
    """A clipped polygon whose pieces are joined along the line (a key met twice) cut into its
    pieces; consecutive repeats dropped."""
    Q = [p for i, p in enumerate(P) if p[2] != P[i - 1][2]] if len(P) > 1 else P
    seen = {}
    for i, p in enumerate(Q):
        if p[2] in seen:
            j = seen[p[2]]
            a, b = Q[j:i], Q[i:] + Q[:j]
            return [x for part in (a, b) if len(part) >= 3 for x in _split_repeats(part)]
        seen[p[2]] = i
    return [Q] if len(Q) >= 3 else []


def build_sheet(bm, s, look):
    """The change (inside guarded): border edges split, old faces and inner vertices removed,
    the cells made. True if done."""
    c, a, u, w, rows, radius = s["c"], s["a"], s["u"], s["w"], s["rows"], s["radius"]
    verts = {}
    # new border vertices on old border edges: split the edge (an outside face using it, a cap,
    # takes the vertex too)
    by_edge = {}
    for X, Y, key, where in s["border"]:
        if where[0] == "old":
            verts[key] = where[1]
        elif where[0] == "edge":
            by_edge.setdefault((where[1], where[2]), []).append((where[3], key))
    for (v0, v1), cuts in by_edge.items():
        e = bm.edges.get((v0, v1))
        if e is None:
            return False
        prev, done = v0, 0.0
        for f, key in sorted(cuts):
            e = bm.edges.get((prev, v1))
            if e is None:
                return False
            fr = (f - done) / (1.0 - done)
            ne, nv = bmesh.utils.edge_split(e, prev, fr)
            nv.co = v0.co.lerp(v1.co, f)
            verts[key] = nv
            prev, done = nv, f

    def point(X, Y, r=None):
        rad = radius(Y) if r is None else r
        return c + a * Y + rad * (math.cos(X) * u + math.sin(X) * w)
    for X, Y, key, where in s["border"]:
        if where[0] == "ring":
            verts[key] = bm.verts.new(point(X, Y, rows[where[1]]["r"]))
    for (k, r), (X, Y) in s["grid"].items():
        verts[("g", k, r)] = bm.verts.new(point(X, Y, rows[r]["r"]))
    old_faces = [f for f in s["faces"] if f.is_valid]
    old_verts = {v for f in old_faces for v in f.verts}
    bmesh.ops.delete(bm, geom=old_faces, context="FACES_ONLY")
    kept = {v for v in verts.values()}
    loose = [v for v in old_verts if v.is_valid and v not in kept and not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    for e in [e for v in kept for e in v.link_edges if e.is_valid and not e.link_faces]:
        if e.is_valid:
            bm.edges.remove(e)
    new_faces = []
    for cell in s["cells"]:
        vs = [verts[p[2]] for p in cell]
        if len(set(vs)) < 3:
            continue
        f = bm.faces.get(vs)
        new_faces.append(f if f is not None else bm.faces.new(vs))
    look.apply(bm, new_faces)
    return True


def sheet_change(bm, faces, count, s=None):
    """The piece with `count` sides (for a whole turn). Error or None."""
    if count < 3:
        return "Needs at least 3 sides."
    if s is None:
        s = read_sheet(bm, faces)
        if s is None:
            return "No part of revolution found in this piece."
    try:
        err = plan_sheet(s, count)
    except ValueError:
        return SHEET_ERR            # a cell the border cuts in a way that has no clean pieces
    if err:
        return err
    look = Look(faces)
    ok, _ = guarded(bm, lambda: build_sheet(bm, s, look))
    return None if ok else SHEET_ERR
