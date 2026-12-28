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

"""General engine, round part with details: a straight extrusion around the axis of its big round
face (slotted screw head), the columns its details hold kept as they are.

Phases, like the other surfaces of the engine:
  read      axis, radius, frame, columns of the side wall, the held ones (pins), wall faces
  place     the regular angles of the new columns (same symmetry as the old ones), those a
            pin or an old column already stands on
  border    every cut planned on the wall faces before the mesh is touched: the points where
            the line at each new angle crosses their edges, paired along the line
  build     wall faces cut at the new angles (the faces held around them get the new vertices),
            then the old free columns dissolved

Same faces as core.profile_reduce / apply_profile (kept as fallback) on the parts tried, the new
columns made exactly on their angles instead of old columns moved there. A pin that runs the
whole height of the wall takes the place of a new column within a quarter step of it (no sliver).
"""

import math

import bmesh
from mathutils import Vector

from .core import TAU, edge_between, ordered


def _wrap(a):
    return (a + math.pi) % TAU - math.pi


def read_round(bm, faces, n, prefer_axes):
    """The wall around the big round face. Returns (surface dict, None) or (None, err)."""
    ref_face = max(faces, key=lambda f: len(f.verts))
    m = len(ref_face.verts)
    if m < 5:
        return None, "No round face found in the selection."
    if n < 3:
        return None, "Needs at least 3 sides."
    axis = ref_face.normal.copy()
    c = sum((v.co for v in ref_face.verts), Vector()) / m

    def radial(co):
        d = co - c
        return d - axis * d.dot(axis)

    R = sum(radial(v.co).length for v in ref_face.verts) / m
    tol = R * 0.01
    verts = {v for f in faces for v in f.verts}
    circle = {v for v in verts if abs(radial(v.co).length - R) < tol}
    if len([v for v in ref_face.verts if v in circle]) < m * 0.6:
        return None, "This round part can't be read. Its largest face isn't round enough to be a cylinder."

    # frame: the local axis across the cylinder where the old part has a vertex
    cands = sorted(prefer_axes, key=lambda a: abs(a.dot(axis)))
    cands = [a for a in cands if abs(a.dot(axis)) < abs(cands[0].dot(axis)) + 1e-3]
    step_old = TAU / m

    def ang_in(u, w, co):
        d = radial(co)
        return math.atan2(d.dot(w), d.dot(u))

    best = None
    for a in cands:
        u = a - axis * a.dot(axis)
        u.normalize()
        w = axis.cross(u)
        delta = min((ang_in(u, w, v.co) for v in ref_face.verts), key=abs)
        if best is None or abs(delta) < abs(best[2]) - 1e-6:
            best = (u, w, delta)
    u, w, delta = best

    def ang(co):
        return ang_in(u, w, co)

    def is_axial(e):
        d = e.verts[1].co - e.verts[0].co
        return d.length > 0 and abs(d.normalized().dot(axis)) > 0.999

    # columns: circle vertices joined by edges along the axis
    col_of, columns = {}, []
    for v in ordered(circle):
        if v in col_of:
            continue
        comp, stack = [], [v]
        col_of[v] = len(columns)
        while stack:
            x = stack.pop()
            comp.append(x)
            for e in x.link_edges:
                o = e.other_vert(x)
                if o in circle and o not in col_of and is_axial(e):
                    col_of[o] = len(columns)
                    stack.append(o)
        columns.append(comp)
    col_ang = [math.atan2(sum(math.sin(ang(v.co)) for v in comp), sum(math.cos(ang(v.co)) for v in comp))
               for comp in columns]

    ref_set = set(ref_face.verts)
    rim_cols = [ci for ci, comp in enumerate(columns) if any(v in ref_set for v in comp)]
    if rim_cols and sum(1 for ci in rim_cols if len(columns[ci]) >= 2) < 0.5 * len(rim_cols):
        return None, "This round part is left as it is. It isn't a straight extrusion, its rim is domed or chamfered."

    pinned, spokes = set(), set()
    for ci, comp in enumerate(columns):
        for v in comp:
            for e in v.link_edges:
                o = e.other_vert(v)
                if is_axial(e) and o in circle:
                    continue
                if o in circle and abs(_wrap(ang(o.co) - ang(v.co))) < 3 * step_old:
                    continue  # neighbour on the arc
                if radial(o.co).length < tol and abs((o.co - v.co).normalized().dot(axis)) < 1e-3:
                    spokes.add(e)  # cap fan spoke towards the centre
                    continue
                pinned.add(ci)
                break
    if len(pinned) > max(8, 0.25 * len(columns)):
        return None, "This round part is left as it is. Too many details surround it."

    # wall faces: on the circle, along the axis (the caps are across it), not a chord across
    # the part (the wall of a slot has its vertices on the circle too)
    wall = {f for v in circle for f in v.link_faces
            if all(x in circle for x in f.verts) and abs(f.normal.dot(axis)) < 0.5
            and radial(f.calc_center_median()).length > 0.8 * R}
    s = dict(bm=bm, faces=faces, ref=ref_face, axis=axis, c=c, u=u, w=w, delta=delta, R=R, tol=tol,
             radial=radial, ang=ang, circle=circle, columns=columns, col_ang=col_ang, pinned=pinned,
             spokes=spokes, wall=wall, step_old=step_old, n=n, is_axial=is_axial, verts=verts)
    return s, None


def place_round(s):
    """The new angles, and which of them an old column (moved onto it) or a pin already gives."""
    n, delta, step_old = s["n"], s["delta"], s["step_old"]
    step = TAU / n
    if abs(delta) <= step_old / 4:
        base = delta
    else:
        base = delta - math.copysign(step_old / 2, delta) + step / 2
    targets = [_wrap(base + k * step) for k in range(n)]
    columns, col_ang, pinned, wall, is_axial = (s["columns"], s["col_ang"], s["pinned"], s["wall"],
                                               s["is_axial"])

    def through(ci):
        """The column runs the whole wall: every edge of it between two wall faces."""
        edges = [e for v in columns[ci] for e in v.link_edges
                 if is_axial(e) and e.other_vert(v) in s["circle"]]
        return bool(edges) and all(sum(1 for f in e.link_faces if f in wall) == 2 for e in edges)

    keep = {}       # free column -> target angle it is moved onto
    cut = []        # targets the wall gets cut at
    for t in targets:
        # a pin that holds only part of the wall (slot corner) doesn't replace the column: the
        # rims stay regular, the line just passes beside it
        near = [ci for ci in range(len(columns)) if abs(_wrap(col_ang[ci] - t)) < 0.02 * step]
        free = [ci for ci in near if ci not in pinned]
        if free:
            for ci in free:
                keep[ci] = t
            continue
        if any(abs(_wrap(col_ang[ci] - t)) < 0.25 * step and through(ci) for ci in pinned):
            continue
        cut.append(t)
    s.update(step=step, targets=targets, keep=keep, cut=cut)
    s["removed"] = [ci for ci in range(len(columns)) if ci not in pinned and ci not in keep]


def border_round(s):
    """Every cut planned before the mesh changes: for each edge, the new points on it; for each
    wall face crossed by a new angle, its points along the line paired bottom to top. Raises on
    what it can't read (the old code takes over)."""
    ang, axis, c, radial, circle, is_axial = (s["ang"], s["axis"], s["c"], s["radial"], s["circle"],
                                              s["is_axial"])
    eps = 1e-7
    wall = ordered(s["wall"])
    on_edge = {}            # edge -> [(t, h, r)]
    pairs = []              # (t, [(point, point)]) per crossed face; point = ("v", vert) / ("e", edge, t)

    def h_of(v):
        return (v.co - c).dot(axis)

    for t in s["cut"]:
        for f in wall:
            d = [_wrap(ang(v.co) - t) for v in f.verts]
            if not (min(d) < -eps and max(d) > eps):
                continue
            if max(d) - min(d) > math.pi:
                continue    # the face is on the other side of the axis
            pts = []
            for i, v in enumerate(f.verts):
                if abs(d[i]) <= eps:
                    pts.append((h_of(v), ("v", v)))
            for e in f.edges:
                a, b = e.verts
                da, db = _wrap(ang(a.co) - t), _wrap(ang(b.co) - t)
                if is_axial(e) or not (da < -eps < eps < db or db < -eps < eps < da):
                    continue
                if abs(da - db) > math.radians(60):
                    raise ValueError("chord across the wall")
                fac = da / (da - db)
                h = h_of(a) * (1 - fac) + h_of(b) * fac
                r = radial(a.co).length * (1 - fac) + radial(b.co).length * fac
                lst = on_edge.setdefault(e, [])
                if not any(abs(x[0] - t) < 1e-12 for x in lst):
                    lst.append((t, h, r))
                pts.append((h, ("e", e, t)))
            if len(pts) % 2 or not pts:
                raise ValueError("odd crossing")
            pts.sort(key=lambda x: x[0])
            pairs.append((t, [(pts[i][1], pts[i + 1][1]) for i in range(0, len(pts), 2)]))
    # free columns: their edges along the axis must lie between two wall faces
    wall_set = s["wall"]
    cross = set()
    for ci in s["removed"]:
        col = set(s["columns"][ci])
        for v in col:
            for e in v.link_edges:
                o = e.other_vert(v)
                if is_axial(e) and o in col:
                    if sum(1 for f in e.link_faces if f in wall_set) != 2 or len(e.link_faces) != 2:
                        raise ValueError("free column on a border")
                    cross.add(e)
                elif e in s["spokes"]:
                    cross.add(e)
    s.update(on_edge=on_edge, pairs=pairs, cross=cross)


def build_round(bm, s):
    """Wall cut at the new angles, fan caps given their spokes, old free columns dissolved."""
    c, axis, u, w, radial, tol = s["c"], s["axis"], s["u"], s["w"], s["radial"], s["tol"]
    columns = s["columns"]

    def at(t, h, r):
        return c + axis * h + r * (math.cos(t) * u + math.sin(t) * w)

    for ci, t in s["keep"].items():
        for v in columns[ci]:
            d = v.co - c
            v.co = at(t, d.dot(axis), radial(v.co).length)
    new_v = {}
    for e in ordered(s["on_edge"]):
        a, b = e.verts
        ang_a = s["ang"](a.co)
        pts = sorted(s["on_edge"][e], key=lambda x: abs(_wrap(x[0] - ang_a)))
        cur = e
        for t, h, r in pts:
            _, nv = bmesh.utils.edge_split(cur, a, 0.5)
            nv.co = at(t, h, r)
            new_v[(e, t)] = nv
            cur = edge_between(nv, b)
            a = nv
    for t, plist in s["pairs"]:
        for p, q in plist:
            va = p[1] if p[0] == "v" else new_v[(p[1], p[2])]
            vb = q[1] if q[0] == "v" else new_v[(q[1], q[2])]
            if edge_between(va, vb):
                continue
            face = next((f for f in va.link_faces if vb in f.verts), None)
            if face is None:
                raise RuntimeError("cut lost its face")
            bmesh.utils.face_split(face, va, vb)
    # fan caps: a spoke to each new rim vertex
    for nv in ordered(set(new_v.values())):
        for f in list(nv.link_faces):
            centre = next((x for x in f.verts if radial(x.co).length < tol), None)
            if centre is not None and not edge_between(centre, nv):
                bmesh.utils.face_split(f, centre, nv)
    cross = [e for e in s["cross"] if e.is_valid]
    if cross:
        bmesh.ops.dissolve_edges(bm, edges=ordered(cross), use_verts=False, use_face_split=False)
    rem = [v for ci in s["removed"] for v in columns[ci] if v.is_valid]
    if rem:
        bmesh.ops.dissolve_verts(bm, verts=ordered(rem), use_face_split=False, use_boundary_tear=False)
    region = {v for v in s["verts"] if v.is_valid} | set(new_v.values())
    return (None, None, None, None, (c, axis, u, w, radial), None, region, s["R"])


def round_plan(bm, faces, count, prefer_axes):
    """Read, place and border: everything before the mesh changes. Returns (err, surface)."""
    s, err = read_round(bm, faces, count, prefer_axes)
    if err:
        return err, None
    place_round(s)
    border_round(s)
    return None, s
