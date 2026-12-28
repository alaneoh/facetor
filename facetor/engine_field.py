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

"""General engine, last resort: the lines of a round surface moved, whatever its border looks like.

Every other mode reads the rows and columns of the faces. This one reads the surface itself, from its
normals: a rigid motion that slides it along itself (a turn around an axis, a straight slide) gives a
field on it, the angle around the axis or the position along the profile. The new lines, where the
field takes regular values, are cut into the faces, then the old ones are dissolved.

Phases, like the other surfaces of the engine:
  read      the motion, the field at each vertex, the border: held vertices stay (several outside
            faces, a corner), the others follow the one flat face next to them
  place     the regular values, in phase with the held vertices; a held vertex near a line takes it
  cut       the edges split and the faces cut along each line
  clear     the old lines and their vertices dissolved, or welded where an outside line ends

Used only when no other mode could do the change (process.process); `_flaw` then decides if the
result is kept: no thin triangle, fold, tear, nor distance from the old surface.
"""

import bisect
import math
import os
import traceback

import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .attributes import E_ID, F_ID, FOLD_DOT, V_ID, crosses_itself
from .core import TAU, _cr_point, edge_between, ordered
from .safety import _boundary_edges, _torn_edges

SLIP = 0.012        # a motion slides the surface along itself: mean speed across it, over its speed
READ = False        # the last field_change could read the surface (another placing may do)
TRIED = False       # a surface was read and cut, whatever came out
HELD = False        # it could, but some of the new lines had no room: the border is held there
SPLIT = 0.0         # a new line may end in the middle of an edge of a held border, no longer on its vertices only,
                    # those nearer than this share of a segment
DEBUG = bool(os.environ.get("FACETOR_DEBUG"))
MAX_FACES = 4000    # selected faces: more is slow, and no single round part
UNROLL = 3.0        # a line's length seen as this angle: under half a turn, one face may go all along it


class Refuse(Exception):
    """This surface or this border isn't one this method can do."""


def _wrap(a):
    return (a + math.pi) % TAU - math.pi


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------

def _motions(P, N):
    """The rigid motions (w, d), point p moving at d + w x p, from the one that slides the surface
    along itself best: (slips, motions, centre, size)."""
    c = P.mean(0)
    s = float(np.sqrt(((P - c) ** 2).sum(1).mean())) or 1.0
    X = (P - c) / s
    A = np.hstack([np.cross(X, N), N])
    M = A.T @ A / len(X)
    B = np.zeros((6, 6))        # mean square speed of a motion
    xx = X.T @ X / len(X)
    B[:3, :3] = np.trace(xx) * np.eye(3) - xx
    m = X.mean(0)
    K = np.array([[0, -m[2], m[1]], [m[2], 0, -m[0]], [-m[1], m[0], 0]])
    B[:3, 3:], B[3:, :3], B[3:, 3:] = K, K.T, np.eye(3)
    Li = np.linalg.inv(np.linalg.cholesky(B + 1e-9 * np.eye(6)))
    lam, U = np.linalg.eigh(Li @ M @ Li.T)
    V = Li.T @ U
    out = [(V[:3, k] / s, V[3:, k] - np.cross(V[:3, k], c) / s) for k in range(6)]
    return np.sqrt(np.maximum(lam, 0)), out, c, s


def _ways(lam, V, s):
    """In how many ways a surface slides along itself, from _motions."""
    k = int((lam < SLIP).sum())
    if k == 1 and lam[1] < 4 * SLIP:
        w, d = V[0]
        if np.linalg.norm(w) > 1e-9 and abs((w @ d) / (w @ w)) > 0.02 * s:
            k = 2               # not a thread: a short cylinder, its two motions mixed
    return k


def _surface(P, N):
    """(kind, point, axis): "turn", "slide" or "sphere" (axis None)."""
    if (N @ N[0]).min() > math.cos(math.radians(2)):
        raise Refuse("flat")
    lam, V, c, s = _motions(P, N)
    k = _ways(lam, V, s)
    if k == 0:
        raise Refuse("not a surface of one motion")
    if k >= 3:
        A = np.vstack([np.eye(3) - np.outer(n, n) for n in N])
        b = np.hstack([p - n * (n @ p) for p, n in zip(P, N)])
        return "sphere", Vector(np.linalg.lstsq(A, b, rcond=None)[0]), None
    if k == 2:
        # a cylinder: its turn, the axis through the normals' lines
        w = max((V[0][0], V[1][0]), key=np.linalg.norm)
        a = w / np.linalg.norm(w)
        Q = np.eye(3) - np.outer(a, a)
        n2 = N @ Q
        ln = np.linalg.norm(n2, axis=1)
        M, b = np.outer(a, a), np.zeros(3)
        for p, n, x in zip(P, n2, ln):
            if x > 0.5:
                R = Q - np.outer(n, n) / x ** 2
                M = M + R
                b = b + R @ p
        return "turn", Vector(np.linalg.lstsq(M, b, rcond=None)[0]), Vector(a)
    w, d = V[0]
    if np.linalg.norm(w) * s < 0.02 * np.linalg.norm(d + np.cross(w, c)):
        return "slide", Vector(c), Vector(d).normalized()
    if abs((w @ d) / (w @ w)) > 0.02 * s:
        # a thread, unless turning without going forward slides it along itself nearly as well
        flat = np.cross(w, P) + d - w * ((w @ d) / (w @ w))
        if np.sqrt(((flat * N).sum(1) ** 2).mean()) > 1.5 * SLIP * np.sqrt((flat ** 2).sum(1).mean()):
            raise Refuse("a thread")
    return "turn", Vector(np.cross(w, d) / (w @ w)), Vector(w / np.linalg.norm(w))


def _profile(sel, c, a, size):
    """An extrusion's profile: its vertices seen along the direction, in order along the curve.
    Returns ({vertex: (position, point in the plane)}, length)."""
    try:
        return _curve_of(sel, c, a, size, None)
    except Refuse:
        # a border cut across the lines has points a hair off the curve: the lines give the curve,
        # the other points their nearest place on it
        lines = {v for f in sel for e in f.edges for v in e.verts
                 if abs((e.verts[0].co - e.verts[1].co).normalized().dot(a)) > 0.99999}
        return _curve_of(sel, c, a, size, lines)


def _curve_of(sel, c, a, size, only):
    """_profile's work; only: the vertices the curve goes through (None: all)."""
    x = a.orthogonal().normalized()
    y = a.cross(x)
    near = 2e-4 * size
    pts, at = [], {}
    allv = {v for f in sel for v in f.verts}
    for v in sorted(allv if only is None else only, key=lambda v: ((v.co - c).dot(x), (v.co - c).dot(y))):
        q = ((v.co - c).dot(x), (v.co - c).dot(y))
        k = None
        for i in range(len(pts) - 1, -1, -1):
            if q[0] - pts[i][0] > near * 4:
                break
            if abs(pts[i][0] - q[0]) < near and abs(pts[i][1] - q[1]) < near:
                k = i
                break
        if k is None:
            pts.append(q)
            k = len(pts) - 1
        at[v] = k
    # each face covers a piece of the curve: its points linked in order, the short links first
    links = set()
    for f in sel:
        ks = sorted({at[v] for v in f.verts if v in at})
        if len(ks) < 2:
            continue
        i, j = max(((i, j) for i in ks for j in ks if i < j), key=lambda ij: math.dist(pts[ij[0]], pts[ij[1]]))
        dx, dy = pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]
        o = sorted(ks, key=lambda i: pts[i][0] * dx + pts[i][1] * dy)
        links |= {(min(i, j), max(i, j)) for i, j in zip(o, o[1:])}
    group = list(range(len(pts)))

    def root(i):
        while group[i] != i:
            i = group[i]
        return i
    nb = [[] for _ in pts]
    for i, j in sorted(links, key=lambda e: (math.dist(pts[e[0]], pts[e[1]]), e)):
        if root(i) != root(j) and len(nb[i]) < 2 and len(nb[j]) < 2:
            group[root(i)] = root(j)
            nb[i].append(j)
            nb[j].append(i)
    ends = [i for i in range(len(pts)) if len(nb[i]) == 1]
    if len(ends) != 2:
        raise Refuse("the profile isn't one open curve")
    path = [ends[0]]
    while True:
        more = [j for j in nb[path[-1]] if j not in path[-2:]]
        if not more:
            break
        path.append(more[0])
    if len(path) != len(pts):
        raise Refuse("the profile isn't one open curve")
    s, u = 0.0, {path[0]: 0.0}
    for i, j in zip(path, path[1:]):
        s += math.dist(pts[i], pts[j])
        u[j] = s
    out = {v: (u[k], x * pts[k][0] + y * pts[k][1]) for v, k in at.items()}
    first, last = 0.0, s
    for v in allv - set(at):
        q = Vector(((v.co - c).dot(x), (v.co - c).dot(y)))
        best = None
        for n, (i, j) in enumerate(zip(path, path[1:])):
            p, d = Vector(pts[i]), Vector(pts[j]) - Vector(pts[i])
            t = (q - p).dot(d) / d.length_squared
            # past an end of the curve: along its last segment
            if n:
                t = max(t, 0.0)
            if n < len(path) - 2:
                t = min(t, 1.0)
            far = (p + d * t - q).length
            if best is None or far < best[0]:
                best = (far, u[i] + d.length * t, p + d * t)
        if best[0] > 5e-3 * size:
            raise Refuse("a point off the profile")
        out[v] = (best[1], x * best[2].x + y * best[2].y)
        first, last = min(first, best[1]), max(last, best[1])
    return {v: (w - first, p) for v, (w, p) in out.items()}, last - first


def _smooth(upos):
    """The profile's curve through its points, by position along it."""
    knots = sorted({round(u, 9): p for u, p in upos.values()}.items())
    us, ps = [u for u, _ in knots], [p for _, p in knots]

    def at(u):
        i = min(max(bisect.bisect_right(us, u) - 1, 0), len(us) - 2)
        t = (u - us[i]) / ((us[i + 1] - us[i]) or 1.0)
        p1, p2 = ps[i], ps[i + 1]
        p0 = ps[i - 1] if i else p1 * 2 - p2
        p3 = ps[i + 2] if i + 2 < len(ps) else p2 * 2 - p1
        return _cr_point(p0, p1, p2, p3, t)
    return at


def _ring_axis(border, inside, verts, size, c):
    """A sphere's axis: across a flat outside face around it, the one its lines go around (or towards)
    most, then the one that holds the most border vertices."""
    bv = {v for e in border for v in e.verts}
    best = None
    inner = [e for e in ordered({e for f in inside for e in f.edges}) if e not in border]
    inner = [(e.verts[0].co - c, e.verts[1].co - c) for e in inner[::max(1, len(inner) // 200)]]

    def lines(n):
        """Share of the lines that are circles around n or go through its pole."""
        k = 0
        for p, q in inner:
            d = (q - p).normalized()
            k += abs(d.dot(n)) < 0.02 or abs(p.cross(q).normalized().dot(n)) < 0.02
        return round(4 * k / len(inner)) if inner else 0
    seen = []

    def by_lines():
        """The axis two of its lines give, that the others agree with best."""
        pick = inner[::max(1, len(inner) // 14)]
        ways = [w for p, q in pick for w in ((q - p).normalized(), p.cross(q).normalized())]
        cand = [x.cross(y).normalized() for i, x in enumerate(ways) for y in ways[i + 1:] if x.cross(y).length > 0.2]
        return max(((sum(abs((q - p).normalized().dot(n)) < 0.02 or abs(p.cross(q).normalized().dot(n)) < 0.02
                         for p, q in inner), n) for n in cand), key=lambda x: x[0], default=(0, None))
    for e in ordered(border):
        for g in e.link_faces:
            if g not in inside:
                if any(g.normal.dot(n) > 0.99999 and abs(g.normal.dot(e.verts[0].co) - x) < 1e-5 * size for n, x in seen):
                    continue
                h = g.normal.dot(e.verts[0].co)
                seen.append((g.normal.copy(), h))
                k = (lines(g.normal), sum(1 for v in bv if abs(g.normal.dot(v.co) - h) < 1e-4 * size))
                if best is None or k > best[0]:
                    best = (k, g.normal.copy())
    if inner and (best is None or best[0][0] < 4):
        k, n = by_lines()
        if n is not None and k > 0.85 * len(inner):
            return n
    if best is None:
        raise Refuse("a sphere with no flat border")
    return best[1]


def _uv_seams(sel, inside, uv):
    """Edges inside the selection where the UVs are cut, or marked as a seam."""
    out = []
    for e in ordered({e for f in sel for e in f.edges}):
        ls = [l for l in e.link_loops if l.face in inside]
        if len(ls) == 2 and (e.seam or uv and any(
                (a[uv].uv - b[uv].uv).length > 1e-4
                for a, b in ((ls[0], ls[1].link_loop_next), (ls[0].link_loop_next, ls[1])))):
            out.append(e)
    return out


def _arc_profile(verts, c, a):
    """The profile of a surface turned around an axis, or slid along it: an arc or a straight line of
    (distance to the axis, height). Returns (position of a point on it, point at a position, where
    the positions are an angle: a line's are its length seen as UNROLL), or raises Refuse."""
    rh = np.array([(((v.co - c) - a * (v.co - c).dot(a)).length, (v.co - c).dot(a)) for v in verts])
    m = rh.mean(0)
    _, sv, Vt = np.linalg.svd(rh - m, full_matrices=False)
    size = float(np.abs(rh - m).max()) or 1.0
    if np.abs((rh - m) @ Vt[1]).max() < 1e-3 * size:
        t = (rh - m) @ Vt[0]
        lo, length = float(t.min()), float(t.max() - t.min())

        def pos(r, h):
            return (((r - m[0]) * Vt[0][0] + (h - m[1]) * Vt[0][1]) - lo) / length * UNROLL - UNROLL / 2

        def point(u):
            t = (u + UNROLL / 2) / UNROLL * length + lo
            return m[0] + Vt[0][0] * t, m[1] + Vt[0][1] * t
        return pos, point, False
    A = np.c_[2 * rh, np.ones(len(rh))]
    cr, ch, k = np.linalg.lstsq(A, (rh ** 2).sum(1), rcond=None)[0]
    r0 = math.sqrt(max(k + cr * cr + ch * ch, 0.0))
    if np.abs(np.hypot(rh[:, 0] - cr, rh[:, 1] - ch) - r0).max() > 5e-3 * size:
        raise Refuse("the profile isn't an arc")
    return (lambda r, h: math.atan2(h - ch, r - cr)), \
        (lambda u: (cr + r0 * math.cos(u), ch + r0 * math.sin(u))), True


FOLLOWS = 0.08      # UV area for a face's area, the lowest over the highest: 0.12 to 0.6 on CAD patches, 0.04 projected


def _by_uv(sel, normals, uv, across, size):
    """A CAD patch that neither turns nor slides, read from its UVs: a modeller gives them the surface's
    own two parameters. Returns ({vertex: (field, 1, place along it)}, point of the surface at those)."""
    at = {}
    for f in sel:
        for l in f.loops:
            q = l[uv].uv
            if (at.setdefault(l.vert, q.copy()) - q).length > 1e-4:
                raise Refuse("more than one patch")
    ratio = []
    for f in sel:
        q, area = [l[uv].uv for l in f.loops], f.calc_area()
        if area > 1e-12 * size * size:
            ratio.append(abs(sum(a.x * b.y - a.y * b.x for a, b in zip(q, q[1:] + q[:1]))) / area)
    if not ratio or np.percentile(ratio, 10) < FOLLOWS * np.percentile(ratio, 90):
        raise Refuse("UVs that don't follow the surface")     # (a projection, an unwrap)
    k, j = (1, 0) if across else (0, 1)
    lo = [min(q[i] for q in at.values()) for i in (0, 1)]
    ext = [max(q[i] for q in at.values()) - lo[i] for i in (0, 1)]
    if min(ext) < 1e-6:
        raise Refuse("no UVs")
    flat = {v: Vector(((q[0] - lo[0]) / ext[0], (q[1] - lo[1]) / ext[1], 0.0)) for v, q in at.items()}
    pts, tris, own = [], [], []
    for f in sel:
        for a, b, c in ((ls[0], ls[i], ls[i + 1]) for ls in [list(f.loops)] for i in range(1, len(ls) - 1)):
            q = [flat[l.vert] for l in (a, b, c)]
            if abs((q[1] - q[0]).cross(q[2] - q[0]).z) > 1e-10:
                tris.append([len(pts), len(pts) + 1, len(pts) + 2])
                pts += q
                own.append([(l.vert.co.copy(), normals[f.index, l.vert.index]) for l in (a, b, c)])
    if not tris:
        raise Refuse("no UVs")
    tree = BVHTree.FromPolygons(pts, tris)

    def surface(x, y):
        """The point at these parameters: on the facets, then towards the corners' tangent planes."""
        q, _, i, off = tree.find_nearest(Vector((x, y, 0.0)))
        a, b, c = (pts[n] for n in tris[i])
        whole = (b - a).cross(c - a).z
        w = [(b - q).cross(c - q).z / whole, (c - q).cross(a - q).z / whole]
        w.append(1.0 - w[0] - w[1])
        p = sum((v * t for t, (v, _) in zip(w, own[i])), Vector())
        round_ = sum(((p - n * (p - v).dot(n)) * t for t, (v, n) in zip(w, own[i])), Vector())
        return p.lerp(round_, 0.75), off
    # even places on the surface, not in the UVs
    n, speed = 48, []
    for x in range(n):
        d = []
        for y in (0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95):
            (p, o), (q, o2) = (surface(*((t, y) if k == 0 else (y, t))) for t in (x / n, (x + 1) / n))
            if o < 1e-3 and o2 < 1e-3:
                d.append((q - p).length)
        speed.append(sum(d) / len(d) if d else math.nan)
    known = [x for x in range(n) if speed[x] > 1e-12]
    if not known:
        raise Refuse("no even places in the UVs")
    go = np.concatenate(([0.0], np.cumsum(np.interp(range(n), known, [speed[x] for x in known]))))
    ts = [x / n for x in range(n + 1)]
    us = [g / go[-1] * UNROLL - UNROLL / 2 for g in go]
    long = max((v.co - w.co).length for v in list(at)[:1] for w in at)
    out = {v: (float(np.interp(q[k], ts, us)), 1.0, q[j] * long) for v, q in flat.items()}

    def pos(u, r, h):
        t = float(np.interp(u, us, ts))
        return surface(*((t, h / long) if k == 0 else (h / long, t)))[0]
    return out, pos


def _read(sel, normals, count, uv=None, surface=None, across=False, selection=()):
    """The field and the border of the selected faces: a dict for the next phases. uv: the active
    UV layer. surface: (kind, point, axis) when already known. across: the field that goes across
    the usual one, along the profile. selection: faces changed too, not a held border."""
    if surface is None:
        P = np.array([v.co[:] for f in sel for v in f.verts])
        N = np.array([normals[f.index, v.index][:] for f in sel for v in f.verts])
        surface = _surface(P, N)
    kind, c, a = surface
    inside = set(sel)
    verts = ordered({v for f in sel for v in f.verts})
    if kind == "turn":
        c = c + a * (sum((v.co - c).dot(a) for v in verts) / len(verts))     # level with the faces
    size = max((v.co - c).length for v in verts)
    border = {e for f in sel for e in f.edges if sum(g in inside for g in e.link_faces) == 1}
    if kind == "sphere":
        a = _ring_axis(border, inside, verts, size, c)
    # each vertex: (field, distance to the axis, height)
    pos = None
    round_across = False
    if kind == "uv":
        at, pos = _by_uv(sel, normals, uv, across, size)
        curve = None
    elif across:
        x = a.orthogonal().normalized()
        y = a.cross(x)
        if kind == "slide":
            hs = [(v.co - c).dot(a) for v in verts]
            lo, length = min(hs), max(hs) - min(hs)
            at = {v: (((v.co - c).dot(a) - lo) / length * UNROLL - UNROLL / 2, (v.co - c).dot(x), (v.co - c).dot(y))
                  for v in verts}

            def pos(u, r, h):
                return c + a * ((u + UNROLL / 2) / UNROLL * length + lo) + x * r + y * h
        else:
            where, point, round_across = _arc_profile(verts, c, a)
            at, far = {}, max(((v.co - c) - a * (v.co - c).dot(a)).length for v in verts)
            turn = sorted(math.atan2((v.co - c).dot(y), (v.co - c).dot(x)) for v in verts)
            hole = max(range(len(turn)), key=lambda i: (turn[(i + 1) % len(turn)] - turn[i]) % TAU)
            start = turn[(hole + 1) % len(turn)] - 1e-6
            for v in verts:
                d = v.co - c
                h = d.dot(a)
                r = (d - a * h).length
                ang = (math.atan2(d.dot(y), d.dot(x)) - start) % TAU
                at[v] = (where(r, h), 0.0, ang * far)

            def pos(u, r, h):
                rr, hh = point(u)
                ang = h / far + start
                return c + a * hh + (x * math.cos(ang) + y * math.sin(ang)) * rr
        curve = None
    elif kind == "slide":
        upos, length = _profile(sel, c, a, size)
        smooth = _smooth(upos)
        at = {v: (upos[v][0] / length * UNROLL - UNROLL / 2, 1.0, (v.co - c).dot(a)) for v in verts}

        def curve(u, r):
            return smooth((u + UNROLL / 2) / UNROLL * length)
    else:
        x = a.orthogonal().normalized()
        y = a.cross(x)
        at = {}
        for v in verts:
            d = v.co - c
            h = d.dot(a)
            q = d - a * h
            at[v] = (math.atan2(q.dot(y), q.dot(x)), q.length, h)

        def curve(u, r):
            return (x * math.cos(u) + y * math.sin(u)) * r
    rmax = max(r for _, r, _ in at.values())
    poles = set() if across else {v for v in verts if at[v][1] < 1e-4 * rmax}
    angles = sorted(at[v][0] for v in verts if v not in poles)
    gaps = [(angles[(i + 1) % len(angles)] - angles[i]) % TAU for i in range(len(angles))]
    # all the way around: the faces cover every angle
    cover = np.zeros(1440, bool)
    for f in sel:
        t = [at[v][0] for v in f.verts if v not in poles]
        if not t:
            continue
        d = [_wrap(z - t[0]) for z in t]
        i0 = math.floor((t[0] + min(d)) / TAU * 1440 + 0.5)
        i1 = math.floor((t[0] + max(d)) / TAU * 1440 - 0.5)
        cover[np.arange(i0, i1 + 1) % 1440] = True
    # the way left open: a gap no face covers (an arc of two segments has gaps as wide)
    gaps = [0.0 if g < 1e-9 or cover[int(((x + g / 2) % TAU) / TAU * 1440) % 1440] else g
            for x, g in zip(angles, gaps)]
    full = (round_across if across else kind in ("turn", "sphere")) and cover.mean() > 0.995
    if full and count < 3:
        raise Refuse("a closed ring needs 3 sides")
    # the border: vertices next to one flat outside are free
    mine = inside | set(selection)
    outside = {v: [g for g in v.link_faces if g not in mine] for e in border for v in e.verts}
    free = {v for v, fs in outside.items() if not fs or all(g.normal.dot(fs[0].normal) > 0.99999 for g in fs[1:])}
    joints = {v for v in free if any(e not in border and not any(g in mine for g in e.link_faces)
                                     for e in v.link_edges)}
    corners = set()
    ends = {}
    for e in ordered(border):
        for v in e.verts:
            ends.setdefault(v, []).append(e)
    for v, es in ends.items():
        if len(es) != 2:
            corners.add(v)
            continue
        q = []
        for e in es:
            o = e.other_vert(v)
            du = 0.0 if o in poles or v in poles else _wrap(at[o][0] - at[v][0])
            d = Vector((du * at[v][1], at[o][2] - at[v][2], at[o][1] - at[v][1]))
            q.append(d.normalized() if d.length > 1e-12 else Vector((1, 0, 0)))
        if q[0].dot(q[1]) > -math.cos(math.radians(30)):
            corners.add(v)
    # a cut in the UVs along a line of the surface: one of the new lines stays on it
    seams = []
    for e in _uv_seams(sel, inside, uv):
        p, q = e.verts
        if p not in poles and q not in poles and abs(_wrap(at[p][0] - at[q][0])) < 1e-3:
            u = at[p][0]
            if all(abs(_wrap(u - x)) > 1e-3 for x in seams):
                seams.append(u)
    return {"seams": seams, "late": set(), "round": round_across, "pos": pos, "mine": mine, "sel": sel, "count": count, "kind": kind, "c": c, "a": a, "at": at, "curve": curve, "size": size,
            "verts": verts, "poles": poles, "angles": angles, "gaps": gaps, "full": full, "border": border,
            "inside": inside, "outside": outside, "free": free, "joints": joints, "corners": corners,
            "held": corners | (set(outside) - free)}


# ---------------------------------------------------------------------------
# Place
# ---------------------------------------------------------------------------

def _to_corners(s, lines, step, reach):
    """Lines moved onto the corners of the border near them (a notch's side running along the
    surface): a line beside one would leave a sliver between them. reach: share of a step."""
    marks = sorted({round(s["at"][v][0], 9) for v in s["corners"] if v not in s["poles"]})
    taken = {}
    for u in marks:
        k = min(range(len(lines)), key=lambda k: abs(_wrap(lines[k] - u)), default=None)
        if k is not None:
            d = abs(_wrap(lines[k] - u))
            if d < reach * step and (k not in taken or d < taken[k][0]):
                taken[k] = (d, u)
    for k, (_, u) in taken.items():
        lines[k] = u


def _on_seams(s, lines, step, near):
    """One line on each cut of the UVs, the others spread evenly between them; the lines as they were
    when that would make segments of too different sizes."""
    taken = {}
    for u in s["seams"]:
        ks = [k for k in near(u) if k not in taken]
        k = min(ks, key=lambda k: abs(_wrap(lines[k] - u)), default=None)
        if k is not None and abs(_wrap(lines[k] - u)) < 0.75 * step:
            taken[k] = u
    if not taken:
        return lines
    n = len(lines)
    if s["full"]:
        k0 = min(taken)
        lo = taken[k0]
        fixed = sorted((k, lo + (u - lo) % TAU) for k, u in taken.items())
        fixed.append((k0 + n, lo + TAU))
    else:
        lo = lines[0] - step
        fixed = [(-1, lo)] + sorted((k, lo + (u - lo) % TAU) for k, u in taken.items()) + [(n, lo + step * (n + 1))]
    out = list(lines)
    for (i, a), (j, b) in zip(fixed, fixed[1:]):
        if not 0.65 * step < (b - a) / (j - i) < 1.5 * step:
            return lines
        for k in range(i, j):
            if 0 <= k:
                out[k % n] = a + (b - a) * (k - i) / (j - i)
    return out


def _place(s, reach=0.0):
    """The field's value of each new line, and the vertices already on one ("on"). reach: how far a
    line may move to a corner of the border (_to_corners)."""
    at, count, angles, poles = s["at"], s["count"], s["angles"], s["poles"]
    if s["full"]:
        step = TAU / count
        pins = [at[v][0] for v in s["verts"] if v in s["held"] and v not in poles] \
            or [at[v][0] for v in s["verts"] if v in s["joints"]] or [angles[0]]
        z = sum(complex(math.cos(p * count), math.sin(p * count)) for p in pins)
        base = math.atan2(z.imag, z.real) / count if abs(z) > 0.2 * len(pins) else angles[0]
        if s["seams"]:
            base = s["seams"][0]
        base += s.get("shift", 0.0) * step
        lines = [base + step * k for k in range(count)]
    else:
        gi = max(range(len(s["gaps"])), key=lambda i: s["gaps"][i])
        lo = angles[(gi + 1) % len(angles)]
        step = (TAU - s["gaps"][gi]) / count
        lines = [lo + step * k for k in range(1, count)]
    first = lines[0] if lines else 0.0

    def near(u):
        """The lines around the value u."""
        k = int(round(((u - first) % TAU) / step))
        ks = {(k + i) % count for i in (-1, 0, 1)} if s["full"] else {k - 1, k, k + 1, 0, len(lines) - 1}
        return sorted(i for i in ks if 0 <= i < len(lines))
    if reach and len(lines) > (2 if s["full"] else 0):
        _to_corners(s, lines, step, reach)
    if s["seams"] and lines:
        lines = _on_seams(s, lines, step, near)
    on = {}
    for v in s["verts"]:
        for k in near(at[v][0]) if v not in poles else ():
            # (a vertex the next fillet's lines left on the border they share: the same line)
            if abs(_wrap(at[v][0] - lines[k])) < (0.05 if v in s["late"] else 1e-4) * step:
                on.setdefault(v, set()).add(k)
    # a held vertex near a line takes it: one for each line and place on the border
    snap = {}
    meets = s.get("meets", ())
    for v in s["verts"] if lines else ():
        if v not in s["held"] and v not in meets or v in poles or v in on:
            continue
        for k in near(at[v][0]):
            d = abs(_wrap(at[v][0] - lines[k]))
            if d < (0.35 if v in s["held"] and not SPLIT else min(SPLIT or 0.2, 0.2)) * step:
                key = (k, round(at[v][2] / s["size"] * 50), round(at[v][1] / s["size"] * 50))
                if key not in snap or d < snap[key][0]:
                    snap[key] = (d, v)
    s["field"] = {v: at[v][0] for v in s["verts"]}
    for (k, _, _), (_, v) in snap.items():
        s["field"][v] = lines[k]
        on.setdefault(v, set()).add(k)
    s["lines"], s["on"] = lines, on


# ---------------------------------------------------------------------------
# Cut and clear
# ---------------------------------------------------------------------------

def _cut_edge(s, e, k, t):
    """The edge `e` split where line k crosses it, the vertex put on the surface (and in the plane
    of the outside face along the border)."""
    at, c, a, border = s["at"], s["c"], s["a"], s["border"]
    p, q = e.verts
    u = s["lines"][k]
    r = at[p][1] + (at[q][1] - at[p][1]) * t
    h = at[p][2] + (at[q][2] - at[p][2]) * t
    ne, w = bmesh.utils.edge_split(e, p, t)
    pos = s["pos"](u, r, h) if s["pos"] else c + a * h + s["curve"](u, r)
    if (e in border or ne in border) and not (p in s["free"] and q in s["free"]):
        border |= {e, ne}           # a held border: the new vertex stays on the edge, nothing around moves
        s["planes"][e] = s["planes"][ne] = None
        pos = w.co.copy()
        s["outside"][w] = True
    elif e in border or ne in border:
        border |= {e, ne}
        plane = s["planes"].get(e) or s["planes"].get(ne)
        s["planes"][e] = s["planes"][ne] = plane
        if plane:
            # along the line, onto the plane of the face next to it
            n, d0 = plane
            way = a if not s["pos"] else a.cross(pos - c).normalized() if s["kind"] in ("turn", "sphere") else Vector()
            den = n.dot(way)
            move = (d0 - n.dot(pos)) / den if abs(den) > 0.05 else math.inf
            pos = pos + way * move if abs(move) < 0.2 * (e.calc_length() + ne.calc_length()) else w.co.copy()
        s["free"].add(w)
        s["outside"][w] = True
    w.co = pos
    w[s["ids"][0]] = 0
    at[w] = (u, r, h if s["pos"] else (pos - c).dot(a))
    s["field"][w] = u
    s["on"].setdefault(w, set()).add(k)


def _cut(bm, s):
    """Every new line cut into the region, one after the other."""
    at, on, field, poles, border = s["at"], s["on"], s["field"], s["poles"], s["border"]
    region, inside = list(s["sel"]), s["inside"]
    # the faces each line may cross, and the pieces each one was cut into
    lines, near, pieces = np.array(s["lines"]), [[] for _ in s["lines"]], {f: [f] for f in region}
    for f in region if len(lines) else ():
        t = [field[v] for v in f.verts if v not in poles]
        if t:
            d = [_wrap(x - t[0]) for x in t]
            mid, half = t[0] + (min(d) + max(d)) / 2, (max(d) - min(d)) / 2 + 1e-9
            for k in np.nonzero(np.abs((lines - mid + math.pi) % TAU - math.pi) <= half)[0]:
                near[k].append(f)
    s["planes"] = {e: next(((g.normal.copy(), g.normal.dot(e.verts[0].co)) for g in e.link_faces
                            if g not in s["mine"]), None) for e in border}
    for k, u in enumerate(s["lines"]):
        crossed = []
        origin = {}
        for g in near[k]:
            origin.update((f, g) for f in pieces[g])
        for f in origin:
            t = [_wrap(field[v] - u) for v in f.verts if v not in poles]
            if t and min(t) < 0 < max(t) and max(t) - min(t) < math.pi:
                crossed.append(f)
        for f in crossed:
            for e in list(f.edges):
                p, q = e.verts
                if p in poles or q in poles or k in on.get(p, ()) or k in on.get(q, ()):
                    continue
                dp, dq = _wrap(field[p] - u), _wrap(field[q] - u)
                if dp * dq >= 0 or abs(dp - dq) >= math.pi:
                    continue
                if e in border and not SPLIT and not (p in s["free"] and q in s["free"]):
                    # a held border: the line ends on its nearest vertex
                    on.setdefault(p if abs(dp) < abs(dq) else q, set()).add(k)
                else:
                    _cut_edge(s, e, k, dp / (dp - dq))
        for f in crossed:
            hits = sorted((v for v in f.verts if k in on.get(v, ()) or v in poles),
                          key=lambda v: (at[v][2], at[v][1]))
            for p, q in zip(hits, hits[1:]):
                g = next((g for g in p.link_faces if g in inside and q in g.verts), None)
                whole = origin.get(g)
                if g is None or edge_between(p, q) or not _over(g, (p.co + q.co) / 2):
                    continue
                try:
                    ng, _ = bmesh.utils.face_split(g, p, q)
                except ValueError:
                    continue
                if edge_between(p, q):
                    edge_between(p, q)[s["ids"][1]] = 0
                if ng:
                    region.append(ng)
                    inside.add(ng)
                    if whole:
                        origin[ng] = whole
                        pieces[whole].append(ng)
    return region


def _over(f, p):
    """True when the point p of the face's plane is on it: between two corners of a face cut around a hole or
    a notch, a line may cross the hole."""
    if len(f.verts) < 5:
        return True
    n = f.normal if f.normal.length > 0.5 else f.verts[0].normal
    i, j = sorted(range(3), key=lambda k: abs(n[k]))[:2]
    x, y, pts, odd = p[i], p[j], [(v.co[i], v.co[j]) for v in f.verts], False
    size = max(max(abs(a - x), abs(b - y)) for a, b in pts)
    for (a, b), (c, d) in zip(pts, pts[1:] + pts[:1]):
        # on an edge: as good as inside
        ex, ey = c - a, d - b
        w = ex * ex + ey * ey
        t = min(1.0, max(0.0, ((x - a) * ex + (y - b) * ey) / w)) if w else 0.0
        if math.hypot(a + ex * t - x, b + ey * t - y) < 1e-5 * size:
            return True
        if (b > y) != (d > y) and x < a + ex * (y - b) / ey:
            odd = not odd
    return odd


def _clear(bm, s, region):
    """The old lines and their vertices out: what is left are the new lines, the rows and the
    held border."""
    _clear_points(bm, s, _clear_lines(bm, s, region))


def _clear_lines(bm, s, region):
    """The old lines out. Returns the old vertices to take out."""
    at, on, poles, size = s["at"], s["on"], s["poles"], s["size"]
    inside, mark = s["inside"], s["ids"][1]
    rails = {e for x in region for e in x.edges if e[mark] in s["rail ids"]} if s.get("rail ids") else ()

    def keep(e):
        p, q = e.verts
        if e in rails:
            return True
        if p in poles or q in poles:
            return bool(on.get(p if q in poles else q))
        if on.get(p) and on.get(q) and on[p] & on[q]:
            return True
        return abs(at[p][2] - at[q][2]) < 2e-3 * size and abs(at[p][1] - at[q][1]) < 2e-3 * size
    inner = {e for f in region for e in f.edges if len(e.link_faces) == 2 and all(g in inside for g in e.link_faces)}
    out = [e for e in ordered(inner) if not keep(e)]
    if rails:
        meet = _where_rails_meet(s, inner, out)
    # a row that ends on the border (a dome's ring on the slot that cuts it) keeps its end there
    gone = set(out)
    ends = {v for v in s["outside"] if any(e in inner and e not in gone for e in v.link_edges)}
    if rails:
        ends = meet
    old = [v for v in s["verts"] if v not in s["held"] and v not in on and v not in poles and v not in ends]
    if out:
        bmesh.ops.dissolve_edges(bm, edges=out, use_verts=False, use_face_split=False)
    return old


def _where_rails_meet(s, inner, out):
    """The vertices between two lines where the edges to keep (s["rails"]) meet or end on the border,
    put on the flat faces those lines make. An edge that stops inside a face goes with the others: `out`
    gets it."""
    at, gone = s["at"], set(out)
    left = {}
    for e in inner:
        if e not in gone:
            for v in e.verts:
                left.setdefault(v, set()).add(e)
    todo = [v for v, es in left.items() if len(es) == 1 and v not in s["outside"]]
    # two rows that don't meet exactly, a tiny edge apart: the edge between them stays
    kept = set()
    for v in ordered(todo):
        near = [e for e in v.link_edges if e in gone and e.other_vert(v) in left and
                e.calc_length() < min(0.02 * s["size"], 0.5 * next(iter(left[v])).calc_length())]
        if near and len(left[v]) == 1:
            e = min(near, key=lambda e: e.calc_length())
            kept.add(e)
            for w in e.verts:
                left[w].add(e)
    out[:] = [e for e in out if e not in kept]
    todo = [v for v in todo if len(left[v]) == 1]
    while todo:
        for e in left.pop(todo.pop(), ()):
            out.append(e)
            for v in e.verts:
                if v in left:
                    left[v].discard(e)
                    if len(left[v]) == 1 and v not in s["outside"]:
                        todo.append(v)
    meet = {v for v, es in left.items() if es and (len(es) > 2 or v in s["outside"])}
    meet |= {v for v in s["corners"] if v.is_valid}
    lines = sorted(u % TAU for u in s["lines"])
    for v in ordered(meet):
        if v in s["held"] or v in s["on"]:
            continue
        if any(g.is_valid and abs(g.normal.dot(s["a"])) < 0.9999 for g in s["outside"].get(v, ())):
            continue            # (a flat face along the axis cuts the part there: it stays in it)
        u, r, h = at[v]
        k = bisect.bisect(lines, u % TAU)
        lo, hi = lines[k - 1], lines[k % len(lines)]
        half = ((hi - lo) % TAU) / 2
        r *= math.cos(half) / math.cos((u - lo) % TAU - half)
        v.co = s["c"] + s["a"] * h + s["curve"](u, r)
    return meet


def _clear_points(bm, s, old):
    """The old vertices out, or joined to a new one when an outside line ends there."""
    on = s["on"]
    loose = [v for v in old if v.is_valid and v not in s["joints"]]
    if loose:
        bmesh.ops.dissolve_verts(bm, verts=loose, use_face_split=False, use_boundary_tear=False)
    # an outside line ends there: the vertex goes to the nearest new one along the border
    weld = {}
    for v in old:
        if v.is_valid and v in s["joints"]:
            cand = [e.other_vert(v) for e in v.link_edges if e.other_vert(v) in on and
                    any(g in s["inside"] for g in e.link_faces)]
            if cand:
                weld[v] = min(cand, key=lambda q: (q.co - v.co).length)
    for v, t in weld.items():
        v.co = t.co
    if weld:
        bmesh.ops.weld_verts(bm, targetmap=weld)


def _crossed(s):
    """The new lines the surface reaches as it is, before they are cut: not those that fall in a gap."""
    at, poles, out = s["at"], s["poles"], set()
    for f in s["sel"]:
        t = [at[v][0] for v in f.verts if v not in poles]
        d = [_wrap(x - t[0]) for x in t]
        if t and max(d) - min(d) < math.pi:
            out |= {k for k, u in enumerate(s["lines"]) if min(d) < _wrap(u - t[0]) < max(d)}
    return out


def _lines_lost(bm, s, crossed):
    """How many of the lines the surface has to get aren't there, or lie on the next one: their ends had no
    place of their own on a border held by the faces around."""
    on, poles, made = s["on"], s["poles"], {k: set() for k in crossed}
    fl = bm.faces.layers.int[F_ID]
    for v, ks in on.items():
        for e in v.link_edges if v.is_valid else ():
            w = e.other_vert(v)
            for k in ks if w in poles else ks & on.get(w, set()):
                # (from one end to the other, a line on the end itself makes no segment)
                if k in made and (s["full"] or sum(f[fl] == -1 for f in e.link_faces) == 2):
                    made[k].add(e)
    n, taken = 0, set()
    for k in sorted(made):
        n += not made[k] - taken
        taken |= made[k]
    return n


def _direction(s, tree):
    """The new points along the surface, half way up it, for the overlay: (points, normals, closed)."""
    v = sorted((v for v in s["verts"] if v not in s["poles"]), key=lambda v: (s["at"][v][2], s["at"][v][1]))
    r, h = s["at"][v[len(v) // 2]][1:]
    us = list(s["lines"])
    if not s["full"]:
        gi = max(range(len(s["gaps"])), key=lambda i: s["gaps"][i])
        lo = s["angles"][(gi + 1) % len(s["angles"])]
        us = [lo] + us + [lo + TAU - s["gaps"][gi]]
    pts = [s["pos"](u, r, h) if s["pos"] else s["c"] + s["a"] * h + s["curve"](u, r) for u in us]
    return pts, [tree.find_nearest(p)[1] for p in pts], s["full"]


def _pieces(sel):
    """The selected faces, by connected piece."""
    todo, out = set(sel), []
    for f in sel:
        if f not in todo:
            continue
        todo.discard(f)
        piece, stack = [], [f]
        while stack:
            x = stack.pop()
            piece.append(x)
            for e in x.edges:
                for g in e.link_faces:
                    if g in todo:
                        todo.discard(g)
                        stack.append(g)
        out.append(sorted(piece, key=lambda g: g.index))
    return out


def corner_normals(obj, sel):
    """{(face index, vertex index): normal} of the selected faces: the mesh's own, custom ones
    included. The edit mesh must be up to date."""
    obj.update_from_editmode()
    me = obj.data
    cn, loops = me.corner_normals, me.loops
    return {(f.index, loops[i].vertex_index): cn[i].vector.copy() for f in sel
            for i in me.polygons[f.index].loop_indices}


def _face_normals(sel):
    """The same from the selected faces only, for a mesh shaded flat."""
    sums = {}
    for f in sel:
        for l in f.loops:
            sums[l.vert] = sums.get(l.vert, Vector()) + f.normal * l.calc_angle()
    return {(f.index, v.index): sums[v].normalized() for f in sel for v in f.verts}


def _gradients(s):
    """[(point, vector along which the field grows)] at some of the faces."""
    out, c, a = [], s["c"], s["a"]
    if s["pos"]:
        at = s["at"]
        for f in s["sel"][::max(1, len(s["sel"]) // 60)]:
            vs = sorted(f.verts, key=lambda v: at[v][0])
            u, r, h = at[vs[0]]
            du = (at[vs[-1]][0] - u) or 1e-3
            g = s["pos"](u + du, r, h) - s["pos"](u, r, h)
            if g.length > 1e-12:
                out.append((f.calc_center_median(), g.normalized()))
        return out
    for f in s["sel"][::max(1, len(s["sel"]) // 60)]:
        p = f.calc_center_median()
        g = a.cross(f.normal if s["kind"] == "slide" else p - c)
        if g.length > 1e-9:
            out.append((p, g.normalized()))
    return out


def _segments(s):
    """How many segments the surface has along its field now. Its patches may be cut differently: at
    each place along the field, one over the usual width of the faces there, added up."""
    at, poles = s["at"], s["poles"]
    gi = max(range(len(s["gaps"])), key=lambda i: s["gaps"][i])
    first = s["angles"][(gi + 1) % len(s["angles"])] - 1e-6
    span = TAU if s["full"] else TAU - s["gaps"][gi]
    steps = 1440
    widths = [[] for _ in range(steps)]
    for f in s["sel"]:
        vs = [v for v in f.verts if v not in poles]
        t = [_wrap(at[v][0] - at[vs[0]][0]) for v in vs]
        w = max(t) - min(t)
        if w < 1e-3:
            continue
        lo = (at[vs[0]][0] + min(t) - first) % TAU / span * steps
        for k in range(round(lo), round(lo + w / span * steps)):
            if k < steps or s["full"]:
                widths[k % steps].append(w)
    seen = [sorted(w)[len(w) // 2] for w in widths if w]
    if len(seen) < 0.5 * steps:
        return 0
    counts = [span / w for w in seen]
    if s["full"]:
        # the commonest: beside a detail the faces are cut narrower
        counts = [round(n) for n in counts]
        return max(sorted(set(counts)), key=counts.count)
    return max(1, int(round(sum(counts) / len(counts))))


def _one_sheet(pieces):
    """True for one surface with one border: around a ring or on several parts at once, UVs don't tell what
    turns, and the modes' own refusal says more."""
    faces = pieces[0]
    return len(pieces) == 1 and \
        len({v for f in faces for v in f.verts}) - len({e for f in faces for e in f.edges}) + len(faces) == 1


def own_count(obj, bm, sel, across=False):
    """What a round surface no mode reads has along its field: {"count", "full", "along"}, or None.
    across: along the other one, when its profile is round."""
    if not 3 <= len(sel) <= MAX_FACES:
        return None
    bm.faces.index_update()
    bm.verts.index_update()
    try:
        piece = max(_pieces(sel), key=len)
        try:
            s = _read(piece, corner_normals(obj, piece), 3)
        except (Refuse, IndexError):
            if len(piece) < 8:
                return None
            s = _read(piece, _face_normals(piece), 3)
        if across:
            s = _read(piece, None, 3, surface=(s["kind"], s["c"], s["a"]), across=True)
            if not s["round"]:
                return None
        n = _segments(s)
        return {"count": n, "full": bool(s["full"]), "along": _gradients(s)} if n else None
    except Refuse:
        return None
    except Exception:
        if DEBUG:
            traceback.print_exc()
        return None


def uv_count(obj, bm, sel, swap, main, by_uv=True):
    """The segments of one CAD patch that neither turns nor slides, read from its UVs, or None. by_uv False: of
    one surface that does, in the direction field_change gives the number."""
    uv = bm.loops.layers.uv.active
    if uv is None and by_uv or not 3 <= len(sel) <= MAX_FACES or not _one_sheet(_pieces(sel)):
        return None
    bm.faces.index_update()
    bm.verts.index_update()
    try:
        return _segments(_read_along(sel, corner_normals(obj, sel), 3, uv, swap, main, by_uv)) or None
    except Refuse:
        return None
    except Exception:
        if DEBUG:
            traceback.print_exc()
        return None


def other_count(obj, bm, sel, count):
    """The surface's own count when a mode reads `count` on it from something else, like the points
    of a long border that also goes round a window: a dict of own_count, else None."""
    own = own_count(obj, bm, sel)
    return own if own and own["count"] != count else None


def along_main(along, main):
    """True when a surface's field goes along the direction its grids count in by default
    (selection.main_direction), or when no grid was read."""
    if main is None or not along:
        return True
    return sum(abs(main(p).dot(g)) for p, g in along) > 0.7 * len(along)


def _corner(faces):
    return min((l.calc_angle() for f in faces for l in f.loops), default=0.0)


def _fold(faces):
    return min((e.link_faces[0].normal.dot(e.link_faces[1].normal) for f in faces for e in f.edges
                if len(e.link_faces) == 2), default=1.0)


def _tree(faces):
    pts, at = [], {}
    for f in faces:
        for v in f.verts:
            if v not in at:
                at[v] = len(pts)
                pts.append(v.co.copy())
    return BVHTree.FromPolygons(pts, [[at[v] for v in f.verts] for f in faces]), pts


def _join_slivers(new, before):
    """A piece left between a new line and a border that runs beside it is a sliver whose normal means
    nothing: joined to the new face next to it. Returns the new faces."""
    limit = min(FOLD_DOT, before["fold"] - 1e-3) + 0.1
    left = set(new)
    for _ in range(3):
        todo = []
        for f in left:
            a = f.calc_area()
            thin = min(l.calc_angle() for l in f.loops) < math.radians(1.5)
            for e in f.edges:
                g = next((g for g in e.link_faces if g is not f and g in left), None)
                if g is None:
                    continue
                b = g.calc_area()
                if a < 0.05 * b and (thin or f.normal.dot(g.normal) < limit):
                    todo.append((a, -e.calc_length(), e, f, g))
        if not todo:
            break
        n = 0
        for a, _, e, f, g in sorted(todo, key=lambda t: t[:2]):
            if not (f.is_valid and g.is_valid and e.is_valid) or f is g:
                continue
            try:
                h = bmesh.utils.face_join([f, g])
            except ValueError:
                h = None
            if h is not None:
                left = {x for x in left if x.is_valid} | {h}
                h.normal_update()
                n += 1
        if not n:
            break
    return [f for f in left if f.is_valid]


def _flaw(bm, before, new):
    """What makes the new faces worse than the other modes' ones, or None."""
    if not new or _torn_edges(bm) > before["torn"]:
        return "torn"
    if _boundary_edges(bm) > before["open"]:
        return "open"
    if any(len(f.verts) < 3 or f.calc_area() < 1e-14 for f in new):
        return "no area"
    # (lines ending anywhere on a border make their own slivers: what the part had before is no excuse)
    if _corner(new) < min(math.radians(before.get("thin", 0.5 if SPLIT else 1.0)), math.pi if SPLIT else before["corner"]):
        return "thin"
    if _fold(new) < min(FOLD_DOT, before["fold"] - 1e-3):
        return "fold"
    if any(crosses_itself(f) for f in {g for f in new for v in f.verts for g in v.link_faces}):
        return "crossing"
    tree, pts = _tree(new)
    size = max((p - pts[0]).length for p in pts) or 1.0
    old, was = before["tree"]
    sag = before.get("sag", 0.0)
    if max(old.find_nearest(p)[3] for p in pts) > 0.02 * size + sag or \
            max(tree.find_nearest(p)[3] for p in was) > 0.05 * size + sag:
        return "far"
    # facing the same way as the old surface under them
    for f in new:
        c = f.calc_center_median()
        if old.find_nearest(c)[1].dot(f.normal) <= 0 and not (
                sag and any(q[1].dot(f.normal) > 0 for q in old.find_nearest_range(c, 1.5 * sag))):
            return "turned over"
    return None


def across_axis(f, a):
    """A flat face across the axis: it has no side to change, it follows the ones around it."""
    return abs(f.normal.dot(a)) > 0.9999


def _along(s, e, step):
    """The edge runs along the thread (step: its advance per radian) more than across it."""
    (u, r, h), (u2, r2, h2) = (s["at"][v] for v in e.verts)
    du = _wrap(u2 - u)
    return math.hypot(h2 - h - step * du, r2 - r) < 0.25 * abs(du) * (r + r2) / 2


def _crease(e, normals):
    """The normals of the export turn from one face to the other along the edge."""
    if len(e.link_faces) != 2:
        return False
    f, g = (x.index for x in e.link_faces)
    return all((f, v.index) in normals and (g, v.index) in normals and
               normals[f, v.index].dot(normals[g, v.index]) < 0.97 for v in e.verts)


def _tips(s):
    """The vertices at the tip of a part whose end is a little off the thread's axis: their faces go all
    the way around it."""
    far = max(r for _, r, _ in s["at"].values())
    out = set()
    for v in s["verts"]:
        if s["at"][v][1] < 0.05 * far and all(g in s["inside"] for g in v.link_faces):
            turn = 0.0
            for f in v.link_faces:
                a, b = (l.edge.other_vert(v) for l in f.loops if v in l.edge.verts)
                turn += abs(_wrap(s["at"][a][0] - s["at"][b][0]))
            if turn > 0.95 * TAU:
                out.add(v)
    return out


def keep_edges(s, normals, count, shift=0.0, step=0.0, thread=()):
    """The edges of a part turned around an axis that must stay whatever the number of sides: those that
    run around it, or along its thread (`thread`: its faces, step: its advance per radian), and those where
    two surfaces meet. Where they meet between two new lines, they are put on the flat faces of a coarser
    part. shift: the lines turned by a part of a segment."""
    a = s["a"]
    s["seams"], s["shift"] = [], shift
    s["poles"] |= _tips(s)
    # a corner of the border beside one flat face across the axis follows the new faces
    s["held"] -= {v for v in s["corners"] & s["free"] if all(across_axis(g, a) for g in s["outside"][v])}
    s["along"] = {e for f in s["sel"] for e in f.edges if _along(s, e, step if f in thread else 0.0)}
    s["rails"] = s["along"] | {e for f in s["sel"] for e in f.edges if _crease(e, normals)}
    # where they meet, or end on the border: a new line close to one goes through it
    ends = {}
    for e in s["rails"] - s["border"]:
        for v in e.verts:
            ends[v] = ends.get(v, 0) + 1
    s["meets"] = {v for v, n in ends.items() if n > 2 or v in s["outside"]} | s["corners"]
    # how far from the round surface the middle of a side is, now and then
    coarse = min(count, _segments(s) or count)
    s["sag"] = max(r for _, r, _ in s["at"].values()) * (1 - math.cos(math.pi / max(3, coarse)))


def speck(f, size):
    return f.calc_perimeter() < 0.1 * size and f.calc_area() < 1e-3 * size * size


def _specks(sel):
    """Faces with no size the selection goes around, left by a CAD export where several surfaces meet: they are
    joined to a new face when their corners go, and are part of the change."""
    S = set(sel)
    size = math.sqrt(math.fsum(f.calc_area() for f in sel) / len(sel))
    near = ordered({g for f in sel for e in f.edges for g in e.link_faces if g not in S})
    return [f for f in near if speck(f, size) and
            all(g in S for e in f.edges for g in e.link_faces if g is not f)]


def start(bm, obj, most=MAX_FACES):
    """What the change is compared with: (selected faces, their corners' normals, measures)."""
    bm.faces.index_update()
    bm.verts.index_update()
    sel = [f for f in bm.faces if f.select]
    if not 3 <= len(sel) <= most:
        return None, None, None
    sel += _specks(sel)
    before = {"torn": _torn_edges(bm), "open": _boundary_edges(bm), "corner": _corner(sel), "fold": _fold(sel),
              "tree": _tree(sel)}
    normals = corner_normals(obj, sel)
    # the ids follow the faces through the cuts: the region's own one, then "new" for the Keeper
    fl = bm.faces.layers.int[F_ID]
    for f in sel:
        f[fl] = -1
    return sel, normals, before


def finish(bm, before):
    """The new faces cleaned, selected and judged: True when they are good enough."""
    fl = bm.faces.layers.int[F_ID]
    bm.normal_update()
    new = ordered(_join_slivers([f for f in bm.faces if f[fl] == -1], before))
    for f in bm.faces:
        f.select = False
    for f in new:
        f[fl] = 0
        f.select = True
    bm.select_flush_mode()
    flaw = _flaw(bm, before, new)
    if DEBUG and flaw:
        print("engine_field:", flaw)
    return not flaw


def ids(bm):
    return bm.verts.layers.int[V_ID], bm.edges.layers.int[E_ID]


def _read_along(piece, normals, count, uv, swap, main, by_uv=False):
    """The field of a piece in the direction asked for: the surface's own one, or the one across it."""
    if by_uv:
        if uv is None:
            raise Refuse("no UVs")
        flat = (sum((v.co for f in piece for v in f.verts), Vector()) / sum(len(f.verts) for f in piece), Vector((0, 0, 1)))
        both = [_read(piece, normals, count, uv, surface=("uv", *flat), across=x) for x in (False, True)]
        if main is None or along_main(_gradients(both[0]), main) == along_main(_gradients(both[1]), main):
            # no grid was read: around the rounder way
            both.sort(key=lambda s: -_turn_along(s, normals))
            return both[swap]
        return next(s for s in both if along_main(_gradients(s), main) != swap)
    try:
        s = _read(piece, normals, count, uv)
    except Refuse:
        if len(piece) < 8:
            raise               # too few to know a surface from the faces alone
        normals = _face_normals(piece)
        s = _read(piece, normals, count, uv)
    if along_main(_gradients(s), main) == swap:
        s = _read(piece, normals, count, uv, surface=(s["kind"], s["c"], s["a"]), across=True)
        if main is not None and along_main(_gradients(s), main) == swap:
            raise Refuse("no field that way")
    return s


def _turn_along(s, normals):
    """How much the surface turns along its field, from edge to edge."""
    out = [0.0]
    for f in s["sel"]:
        vs = sorted(f.verts, key=lambda v: s["at"][v][0])
        du = s["at"][vs[-1]][0] - s["at"][vs[0]][0]
        if du > 1e-6:
            out.append(normals[f.index, vs[0].index].angle(normals[f.index, vs[-1].index], 0.0) / du)
    return sorted(out)[len(out) // 2]


def field_change(bm, obj, count, keep=True, swap=False, main=None, reach=0.0, by_uv=False):
    """The selected round surfaces rebuilt with `count` segments. Returns the direction to draw on
    each, as overlay_direction's "wall", or None (the mesh is then left changed: restore it).
    keep: the profile's own shape is asked for. swap / main: the direction asked for (along_main).
    by_uv: read from the UVs of a CAD patch, for a surface that neither turns nor slides."""
    global READ, HELD, TRIED
    if count < 1:
        return None
    sel, normals, before = start(bm, obj)
    if sel is None:
        return None
    if by_uv:
        before["thin"] = 5.0    # (lines nothing in the shape asks for: no sliver for them)
    drawn = []
    try:
        pieces = _pieces(sel)
        if min(len(p) for p in pieces) < 3:
            return None         # a loose face or two say nothing about a surface
        if by_uv and not _one_sheet(pieces):
            return None
        # all read first: cutting one renumbers the others
        read, uv = [], bm.loops.layers.uv.active
        for piece in pieces:
            s = _read_along(piece, normals, count, uv, swap, main, by_uv)
            if s["kind"] in ("slide", "uv") and not keep:
                return None
            read.append(s)
        READ = TRIED = True
        for s in read:
            s["ids"] = ids(bm)
            _place(s, reach)
            drawn.append(_direction(s, before["tree"][0]))
            crossed = _crossed(s)
            _clear(bm, s, _cut(bm, s))
            lost = _lines_lost(bm, s, crossed)
            if lost:
                HELD = True
                raise Refuse("%d lines of %d have no room" % (lost, len(s["lines"])))
    except Refuse as why:
        if DEBUG:
            print("engine_field:", why)
        return None
    except Exception:
        # a border or a mesh this last resort wasn't made for: the modes' refusal stands
        if DEBUG:
            traceback.print_exc()
        return None
    return drawn if finish(bm, before) else None
