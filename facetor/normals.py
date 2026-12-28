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

"""Custom normals (the exact shading a CAD export comes with) kept around a change.

Blender stores them relative to the faces around each corner: a face rebuilt, or one more vertex on a
flat face, and what is stored means another direction, gradients on large flat faces. BMesh gives no
access to them, so they are read before the change and set again after it on a temporary mesh, for
the corners at the vertices of every changed face; the others are given back as they were.

A corner of a new face takes the normal of the old surface under it. Where the shape itself changed
(width, Round, Custom) the old surface says nothing: the new faces are smoothed by their own normals and
meet the faces around them with those faces' normals (what Bevel calls Harden Normals).
"""

import math

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.interpolate import poly_3d_calc

from .attributes import F_ID, V_ID

SAME = 0.97         # corners smoothed together: normals of the old surface within about 14 degrees


def mesh_of(bm):
    me = bpy.data.meshes.new("_facetor_normals")
    bm.to_mesh(me)
    return me


def _array(seq, name, size, dtype):
    a = np.empty(size, dtype)
    seq.foreach_get(name, a)
    return a


class _Before:
    """The mesh before the change as arrays, read once for all the changes made from it."""

    def __init__(self, me):
        self.custom, self.count = me.has_custom_normals, len(me.polygons)
        if not self.custom:
            return
        n = len(me.loops)
        self.co = _array(me.vertices, "co", 3 * len(me.vertices), np.float32).reshape(-1, 3)
        self.normals = _array(me.corner_normals, "vector", 3 * n, np.float32).reshape(-1, 3)
        self.corner_vert = _array(me.loops, "vertex_index", n, np.int32)
        self.start = _array(me.polygons, "loop_start", len(me.polygons), np.int32)
        self.total = _array(me.polygons, "loop_total", len(me.polygons), np.int32)
        me.calc_loop_triangles()
        k = len(me.loop_triangles)
        loops = _array(me.loop_triangles, "loops", 3 * k, np.int32).reshape(-1, 3)
        face = _array(me.loop_triangles, "polygon_index", k, np.int32)
        flat = _array(me.loop_triangles, "normal", 3 * k, np.float32).reshape(-1, 3)
        self.tri_loops, self.tri_face, self.tri_flat = loops, face, flat


def same(keeper, snap):
    """The normals kept by the Keeper are still those of snap (FACETOR_MEMO_CHECK)."""
    kept = keeper.kept.get("normals")
    if kept is None:
        return True
    me = mesh_of(snap)
    try:
        a, b = vars(kept), vars(_Before(me))
        return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    finally:
        bpy.data.meshes.remove(me)


class _Old:
    """The mesh before the change: normals by corner, and the old surface as triangles."""

    def __init__(self, before, faces):
        """faces: indices of the faces that may lie under the changed ones."""
        b = before
        self.co, self.normals, self.corner_vert, self.start, self.total = b.co, b.normals, b.corner_vert, b.start, b.total
        near = np.zeros(b.count, bool)
        near[np.fromiter(faces, np.int32, len(faces))] = True
        use = near[b.tri_face]
        self.tris, flat = b.tri_loops[use], b.tri_flat[use]
        self.flat = [Vector(n) for n in flat.tolist()]
        pts = self.co[self.corner_vert[self.tris]].reshape(-1, 3)
        self.at = self.normals[self.tris].reshape(-1, 3).tolist()
        self.pts = [Vector(p) for p in pts.tolist()]
        self.tree = BVHTree.FromPolygons(self.pts, [(i, i + 1, i + 2) for i in range(0, len(self.pts), 3)],
                                         all_triangles=True) if len(self.tris) else None
        self.size = float((pts.max(0) - pts.min(0)).max()) if len(pts) else 1.0

    def corner(self, face, vert):
        """Normal of an old face at one of its vertices, None if it isn't one of them."""
        a = self.start[face]
        for i in range(a, a + self.total[face]):
            if self.corner_vert[i] == vert:
                return Vector(self.normals[i])
        return None

    def even(self, face):
        """The normal of an old face that has the same one at all its corners (a flat face), else None."""
        ns = self.normals[self.start[face]:self.start[face] + self.total[face]]
        return Vector(ns.mean(0)).normalized() if (ns @ ns[0]).min() > 0.999 else None

    def under(self, p, centre, n):
        """Normal of the old surface at p, on the face that lies under a new one of this centre and
        normal n: looked for a little inside the new face, several old ones meet at p."""
        if self.tree is None:
            return None
        q = p.lerp(centre, 0.02)
        hit = self.tree.find_nearest(q)
        if hit[2] is None:
            return None
        like = self.flat[hit[2]].dot(n)
        if like < 0.97:
            # beside an edge between two surfaces (a wall and its chamfer), the one facing the same
            # way, not the nearest by a hair
            hits = [(self.flat[h[2]].dot(n), -h[3], h)
                    for h in self.tree.find_nearest_range(q, max(hit[3] * 4, 1e-4 * self.size))]
            best = max(hits, key=lambda h: h[:2], default=None)
            if best is not None and best[0] > like + 0.1:
                hit = best[2]
                like = best[0]
        if like < 0.5:
            # all of these belong to another surface (a thin face beside a flat one): further away,
            # the nearest of those that face this way
            hits = [(self.flat[h[2]].dot(n), h) for h in self.tree.find_nearest_range(q, 0.5 * (centre - p).length)]
            top = max((d for d, _ in hits), default=-1.0)
            if top > 0.5:
                hit = min((h for d, h in hits if d > top - 0.2), key=lambda h: h[3])
            elif like < 0.3:
                return n            # only another surface here: the wall of a slot cut by a side further in
        t = hit[2]
        w = poly_3d_calc(self.pts[3 * t:3 * t + 3], p)
        w = [min(max(x, 0.0), 1.0) if x == x else 0.0 for x in w]
        # (in double precision: the next step reads these normals, and a last digit moved its lines)
        v = [x * w[0] + y * w[1] + z * w[2] for x, y, z in zip(*self.at[3 * t:3 * t + 3])]
        return Vector(v).normalized() if math.hypot(*v) > 1e-6 else None


def _fans(v):
    """The corners at v in groups that share their smoothing (no sharp edge between them)."""
    left = {l: l.face for l in v.link_loops}
    by_edge = {}
    for l in left:
        for e in (l.edge, l.link_loop_prev.edge):
            by_edge.setdefault(e, []).append(l)
    out = []
    while left:
        stack = [next(iter(left))]
        left.pop(stack[0])
        group = []
        while stack:
            l = stack.pop()
            group.append(l)
            if not l.face.smooth:
                continue
            for e in (l.edge, l.link_loop_prev.edge):
                pair = by_edge[e]
                if e.smooth and len(pair) == 2:
                    o = pair[0] if pair[1] is l else pair[1]
                    if o in left and o.face.smooth:
                        left.pop(o)
                        stack.append(o)
        out.append(group)
    return out


def _mean(vs):
    s = Vector((0.0, 0.0, 0.0))
    for v in vs:
        s += v
    return s.normalized() if s.length > 1e-6 else vs[0].copy()


def carry(bm, snap, keeper, same_shape=True):
    """Set the custom normals again after a change. bm: changed, with the Keeper's ids; snap: the mesh
    before it (its faces and vertices in the order of the ids). same_shape: the new faces lie on
    the old surface. Every reference to bm's elements dies when it returns True."""
    before = keeper.kept.get("normals")
    if before is None:
        me = mesh_of(snap)
        before = keeper.kept["normals"] = _Before(me)
        bpy.data.meshes.remove(me)
    after = None
    try:
        if not before.custom:
            return False
        fl, vl = bm.faces.layers.int.get(F_ID), bm.verts.layers.int.get(V_ID)
        changed = keeper.changed_faces()
        if not changed:
            return False
        now = {f[fl] for f in bm.faces}
        near = {i for i in range(before.count) if i + 1 not in now}
        near.update(f[fl] - 1 for f in changed if f[fl])
        verts = {v for f in changed for v in f.verts}
        near.update(f[fl] - 1 for v in verts for f in v.link_faces if f[fl])
        old = _Old(before, near)
        changed = set(changed)
        bm.faces.index_update()
        moved = {v: keeper._moved(v, vl) for v in verts}
        want = {}                                   # (face index, vertex) -> normal
        for v in verts:
            for group in _fans(v):
                exact, told, new = [], [], []       # normals of old faces, read on the old surface, none
                for l in group:
                    f = l.face
                    fid, n = f[fl], None
                    if fid and not moved[v]:
                        n = old.corner(fid - 1, v[vl] - 1)
                    if n is None and fid:
                        n = old.even(fid - 1)
                    if n is not None:
                        exact.append((l, n))
                        continue
                    if same_shape or fid:
                        n = old.under(v.co, f.calc_center_median(), f.normal)
                    if n is None:
                        new.append(l)
                    else:
                        told.append((l, n))
                if exact:
                    # an old face keeps its own normal, the new ones beside it take it
                    m = _mean([n for _, n in exact])
                    if all(n.dot(m) > 0.9986 for _, n in exact):
                        # 3 degrees apart is nothing to see, and would mark an edge sharp
                        exact = [(l, m) for l, _ in exact]
                    told = [(l, m if n.dot(m) > SAME else n) for l, n in told]
                elif told:
                    m = _mean([n for _, n in told])
                    if all(n.dot(m) > SAME for _, n in told):
                        told = [(l, m) for l, _ in told]
                elif new:
                    m = _mean([l.face.normal * l.calc_angle() for l in new])
                for l, n in exact + told:
                    want[(l.face.index, v)] = n
                for l in new:
                    want[(l.face.index, v)] = m
        if not want:
            return False
        after = mesh_of(bm)
        count = len(after.loops)
        normals = _array(after.corner_normals, "vector", 3 * count, np.float32).reshape(-1, 3)
        start = _array(after.polygons, "loop_start", len(after.polygons), np.int32)
        bm.faces.ensure_lookup_table()
        for f in {i for i, _ in want}:
            for k, l in enumerate(bm.faces[f].loops):
                n = want.get((f, l.vert))
                if n is not None:
                    normals[start[f] + k] = n
        after.normals_split_custom_set(normals.tolist())
        mode, act = set(bm.select_mode), bm.faces.active
        act = act.index if act else None
        bm.clear()
        bm.from_mesh(after)
        bm.select_mode = mode
        if act is not None:
            bm.faces.ensure_lookup_table()
            bm.faces.active = bm.faces[act]
        return True
    finally:
        if after is not None:
            bpy.data.meshes.remove(after)
