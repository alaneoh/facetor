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

"""UVs, seams, sharp edges, edge weights, vertex groups, colors and other attributes carried over
to the rebuilt geometry, whatever the mode, plus the optional triangulation of the n-gons left
by a change.

Before a change every face, edge and vertex gets an id (temporary integer layers). After it:
- loops of new faces, and loops of old faces whose vertex is new or moved, get their UV from the
  old faces: the old face nearest to the vertex if its UV agrees with the old face nearest to the
  new face (same UV island), otherwise extrapolated from the latter (a face never straddles an
  island border);
- new or changed edges lying along an old seam / sharp / weighted chain get its marks;
- new faces take the material of the old face under them;
- new vertices, faces and corners take the other attributes (vertex groups, colors, generic
  ones) of the old face under them, at the place where they are on it.
"""

import math
import bmesh
import bpy
import mathutils.kdtree
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform, closest_point_on_tri, intersect_point_line

from .core import ordered

F_ID, E_ID, V_ID = "_facetor_f", "_facetor_e", "_facetor_v"
EDGE_FLOAT_LAYERS = ("bevel_weight_edge", "crease_edge")


# other attributes (vertex groups, colors, generic attributes): a new vertex or corner takes the values
# there, between the corners of the old face under it; a new face takes the ones of the old face
_KINDS = ("bool", "int", "float", "float_vector", "float_color", "color", "string")


def _specs(seq, deform=False):
    """(kind, name) of the layers of seq worth carrying over (not Blender's hidden '.' ones,
    not the Keeper's ids)."""
    out = []
    for kind in _KINDS + (("deform",) if deform else ()):
        coll = getattr(seq.layers, kind, None)
        if coll is None:
            continue
        for name in coll.keys():
            if not name.startswith(".") and not name.startswith("_facetor"):
                out.append((kind, name))
    return out


def _read(elem, seq, specs):
    vals = []
    for kind, name in specs:
        lay = getattr(seq.layers, kind).get(name)
        x = elem[lay]
        if kind == "deform":
            x = dict(x.items())
        elif kind in ("float_vector", "float_color", "color"):
            x = x.copy()
        vals.append(x)
    return vals


def _write(elem, seq, specs, vals):
    for (kind, name), x in zip(specs, vals):
        lay = getattr(seq.layers, kind).get(name)
        if lay is None:
            continue
        if kind == "deform":
            dv = elem[lay]
            dv.clear()
            for k, w in x.items():
                dv[k] = w
        else:
            elem[lay] = x


def _weights(p, tri):
    """How much each corner of a triangle counts at the point of it nearest to p (they add up to 1)."""
    q = closest_point_on_tri(p, *tri)
    a, b, c = tri
    n = (b - a).cross(c - a)
    d = n.length_squared
    if d < 1e-30:
        k = min(range(3), key=lambda i: (tri[i] - q).length_squared)
        return [float(i == k) for i in range(3)]
    w = [max(0.0, (c - b).cross(q - b).dot(n) / d), max(0.0, (a - c).cross(q - c).dot(n) / d),
         max(0.0, (b - a).cross(q - a).dot(n) / d)]
    t = sum(w) or 1.0
    return [x / t for x in w]


def _blend(specs, vals, w):
    """The values of three elements mixed; whole numbers and names are the ones that count most."""
    out = []
    top = max(range(3), key=lambda i: (round(w[i], 6), -i))
    for i, (kind, _) in enumerate(specs):
        x = [v[i] for v in vals]
        if kind == "deform":
            out.append({k: sum(a * y.get(k, 0.0) for a, y in zip(w, x))
                        for k in sorted({k for a, y in zip(w, x) if a > 1e-6 for k in y})})
        elif kind == "float":
            out.append(sum(a * y for a, y in zip(w, x)))
        elif kind in ("float_vector", "float_color", "color"):
            out.append(x[0] * w[0] + x[1] * w[1] + x[2] * w[2])
        else:
            out.append(x[top])
    return out


def _apart(specs, x, y):
    """The biggest difference between two sets of values."""
    out = 0.0
    for (kind, _), a, b in zip(specs, x, y):
        if kind == "float":
            out = max(out, abs(a - b))
        elif kind in ("float_vector", "float_color", "color"):
            out = max(out, max(abs(p - q) for p, q in zip(a, b)))
    return out


def _layer(seq, name):
    lay = seq.layers.int.get(name)
    return lay if lay is not None else seq.layers.int.new(name)


def _remove(seq, name):
    lay = seq.layers.int.get(name)
    if lay is not None:
        seq.layers.int.remove(lay)


def _has_area(loops, rel=1e-6):
    """False for three corners in line."""
    a, b, c = (l.vert.co for l in loops)
    longest = max((b - a).length_squared, (c - b).length_squared, (a - c).length_squared)
    return (b - a).cross(c - a).length > rel * longest


def _region(bm):
    """Faces around the selection (2 rings), where the change will happen."""
    seeds = {f for v in bm.verts if v.select for f in v.link_faces}
    if not seeds:
        return list(bm.faces)
    reg = set(seeds)
    for _ in range(2):
        reg |= {g for f in list(reg) for v in f.verts for g in v.link_faces}
    return [f for f in bm.faces if f in reg]     # fixed order (a set's changes between runs)


class Keeper:
    """Snapshot of UVs and edge marks around the selection; apply() carries them over."""

    def __init__(self, bm):
        self.bm = bm
        self.kept = {}          # what the later steps read once from the same mesh
        fl, el, vl = _layer(bm.faces, F_ID), _layer(bm.edges, E_ID), _layer(bm.verts, V_ID)
        for i, f in enumerate(bm.faces):
            f[fl] = i + 1
        for i, e in enumerate(bm.edges):
            e[el] = i + 1
        self.vpos = {}
        self.fcount = {i + 1: len(f.verts) for i, f in enumerate(bm.faces)}
        for i, v in enumerate(bm.verts):
            v[vl] = i + 1
            self.vpos[i + 1] = v.co.copy()
        self.size = max((max(v.co[k] for v in bm.verts) - min(v.co[k] for v in bm.verts)
                         for k in range(3)), default=1.0) if bm.verts else 1.0
        # UVs: old faces as triangles (positions + UV per layer)
        self.uv_layers = list(bm.loops.layers.uv.values())
        self.tris, self.face_tris = [], {}
        # other attributes, read from the faces around the selection
        self.v_specs, self.f_specs = _specs(bm.verts, deform=True), _specs(bm.faces)
        self.l_specs = _specs(bm.loops)
        # the material of each face, when there are several
        self.mats = {i + 1: f.material_index for i, f in enumerate(bm.faces)}
        self.several = len(set(self.mats.values())) > 1
        region = _region(bm) if self.uv_layers or self.v_specs or self.f_specs or self.l_specs or self.several else []
        self.f_vals, self.l_vals, self.v_vals = {}, {}, {}
        if self.f_specs or self.l_specs:
            for f in region:
                if self.f_specs:
                    self.f_vals[f[fl]] = _read(f, bm.faces, self.f_specs)
                if self.l_specs:
                    self.l_vals[f[fl]] = [_read(l, bm.loops, self.l_specs) for l in f.loops]
        if self.v_specs:
            self.v_vals = {v[vl]: _read(v, bm.verts, self.v_specs) for f in region for v in f.verts}
        if region:
            for f in region:
                loops = list(f.loops)
                ids = []
                nth = {l: i for i, l in enumerate(loops)}
                tris = [(loops[0], loops[i], loops[i + 1]) for i in range(1, len(loops) - 1)]
                # points in line on an n-gon give triangles without area: no UV can be read there
                for tri in [t for t in tris if _has_area(t)] or tris:
                    ids.append(len(self.tris))
                    self.tris.append(([l.vert.co.copy() for l in tri],
                                      [[Vector((l[lay].uv.x, l[lay].uv.y, 0.0)) for l in tri]
                                       for lay in self.uv_layers], f[fl], f.normal.copy(),
                                      [nth[l] for l in tri], [l.vert[vl] for l in tri]))
                self.face_tris[f[fl]] = ids
            self.bvh = BVHTree.FromPolygons([p for t in self.tris for p in t[0]],
                                            [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(self.tris))],
                                            all_triangles=True) if self.tris else None
        self.island = self._uv_islands(region, fl) if self.uv_layers else {}
        self.island_tris = {}       # island -> (its triangles, BVH), made when needed
        self.island_flat = {}       # island -> (BVH of its UVs in real lengths, lengths of u and v), made when needed
        # edge marks: chains of marked edges (seam, sharp, weights), as segments
        self.fl_layers = {n: bm.edges.layers.float.get(n) for n in EDGE_FLOAT_LAYERS}
        self.marks = []     # (p0, p1, attrs, chain id)
        marked = [e for e in bm.edges if self._attrs(e)]
        chain_of = {}
        for e in marked:
            if e in chain_of:
                continue
            cid = len(chain_of)
            stack = [e]
            chain_of[e] = cid
            while stack:
                x = stack.pop()
                for v in x.verts:
                    for o in v.link_edges:
                        if o not in chain_of and self._attrs(o) == self._attrs(x):
                            chain_of[o] = cid
                            stack.append(o)
        for e in marked:
            self.marks.append((e.verts[0].co.copy(), e.verts[1].co.copy(), self._attrs(e), chain_of[e]))

    def again(self, bm):
        """The same reading for another BMesh with the same content: only the ids are written again. What was
        read is shared, never changed."""
        k = Keeper.__new__(Keeper)
        vars(k).update(vars(self))
        k.bm, k._changed = bm, None
        fl, el, vl = _layer(bm.faces, F_ID), _layer(bm.edges, E_ID), _layer(bm.verts, V_ID)
        for i, f in enumerate(bm.faces, 1):
            f[fl] = i
        for i, e in enumerate(bm.edges, 1):
            e[el] = i
        for i, v in enumerate(bm.verts, 1):
            v[vl] = i
        # (the layers were found on another BMesh)
        k.uv_layers = list(bm.loops.layers.uv.values())
        k.v_specs, k.f_specs, k.l_specs = _specs(bm.verts, deform=True), _specs(bm.faces), _specs(bm.loops)
        k.fl_layers = {n: bm.edges.layers.float.get(n) for n in EDGE_FLOAT_LAYERS}
        return k

    def same(self, other):
        """The other Keeper read the same things (FACETOR_MEMO_CHECK)."""
        # not compared: what belongs to one BMesh, and what is made from the rest when needed
        made = ("bm", "uv_layers", "fl_layers", "bvh", "kept", "island_tris", "island_flat", "_changed")
        a, b = ({k: v for k, v in vars(x).items() if k not in made} for x in (self, other))
        return a == b

    def _attrs(self, e):
        a = {}
        if e.seam:
            a["seam"] = True
        if not e.smooth:
            a["sharp"] = True
        for n, lay in self.fl_layers.items():
            if lay is not None and e[lay] > 0.0:
                a[n] = e[lay]
        return tuple(sorted(a.items()))

    # ----- after the change
    def _moved(self, v, vl):
        i = v[vl]
        return i == 0 or (v.co - self.vpos[i]).length > 1e-7 * self.size

    def _uv_from(self, ti, p):
        pts, uvs = self.tris[ti][0], self.tris[ti][1]
        out = [barycentric_transform(p, pts[0], pts[1], pts[2], uv[0], uv[1], uv[2]) for uv in uvs]
        if all(math.isfinite(q.x) and math.isfinite(q.y) for q in out):
            return out
        k = min(range(3), key=lambda i: (pts[i] - p).length)     # a face without area: its nearest corner
        return [uv[k] for uv in uvs]

    def _uv_islands(self, region, fl):
        """Face id -> its UV island: faces joined where the UVs go on over their edge."""
        uv = self.uv_layers[0]
        top = {f[fl]: f[fl] for f in region}

        def find(i):
            while top[i] != i:
                top[i] = i = top[top[i]]
            return i
        for f in region:
            for l in f.loops:
                o = l.link_loop_radial_next
                if o is l or o.face[fl] not in top:
                    continue
                a, b = (o, o.link_loop_next) if o.vert is l.vert else (o.link_loop_next, o)
                if (a[uv].uv - l[uv].uv).length < 1e-4 and (b[uv].uv - l.link_loop_next[uv].uv).length < 1e-4:
                    i, j = find(f[fl]), find(o.face[fl])
                    if i != j:
                        top[max(i, j)] = min(i, j)
        return {i: find(i) for i in top}

    def _island_uvs(self, k, p, beside=True):
        """The UVs of a point on an island, one for each side of a cut that passes there. They depend on
        the point only: the faces around a vertex get the same. beside: they go on past the island's edge."""
        if k not in self.island_tris:
            own = [ti for i, m in self.island.items() if m == k for ti in self.face_tris[i]]
            self.island_tris[k] = own, BVHTree.FromPolygons(
                [q for ti in own for q in self.tris[ti][0]],
                [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(own))], all_triangles=True)
        own, tree = self.island_tris[k]
        hit = tree.find_nearest(p)
        if hit[2] is None:
            return []
        out = []
        for h in sorted(tree.find_nearest_range(p, hit[3] + 1e-5 * self.size) or [hit], key=lambda h: h[2]):
            n = self.tris[own[h[2]]][3]
            off = p - h[0]
            up = off.dot(n)
            # beside the island (a part made wider) its UVs go on, over it the point under it counts
            uv = self._uv_from(own[h[2]], p if beside and (off - n * up).length > abs(up) else h[0])
            if not any((uv[0] - x[0]).length < 1e-5 for x in out):
                out.append(uv)
        return out

    def _flat_island(self, k):
        """(BVH of the island's UVs, the length on the surface of one unit of u, of v). A CAD export gives each
        surface its own square, whatever its proportions: distances only mean something in real lengths."""
        if k not in self.island_flat:
            tris = [self.tris[ti] for i, m in self.island.items() if m == k for ti in self.face_tris[i]]
            du = dv = total = 0.0       # how fast u and v change over the surface, a triangle with no width counts for nothing
            for t in tris:
                e, f = t[0][1] - t[0][0], t[0][2] - t[0][0]
                a, b = t[1][0][1] - t[1][0][0], t[1][0][2] - t[1][0][0]
                du += (e * b.x - f * a.x).length
                dv += (e * b.y - f * a.y).length
                total += e.cross(f).length
            lu, lv = (total / du, total / dv) if total > 0 and du > 0 and dv > 0 else (0.0, 0.0)
            self.island_flat[k] = (BVHTree.FromPolygons(
                [Vector((q.x * lu, q.y * lv, 0.0)) for t in tris for q in t[1][0]],
                [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(tris))], all_triangles=True) if lu else None, lu, lv)
        return self.island_flat[k]

    def _walk(self, k, c, p, step):
        """The UVs of p on island k, followed from the point c of the same face: stopped at the cut when one
        passes between them."""
        lu, lv = self._flat_island(k)[1:]

        def far(a, b):
            return math.hypot((a[0].x - b[0].x) * lu, (a[0].y - b[0].y) * lv)
        at = self._island_uvs(k, c, False)
        if not at:
            return None
        at = at[0]
        n = 12
        for i in range(1, n + 1):
            new = min(self._island_uvs(k, c.lerp(p, i / n), False), key=lambda x: far(x, at))
            if far(new, at) > 4 * step / n + 1e-4 * self.size:
                lo, hi = (i - 1) / n, i / n         # the cut, between these two
                for _ in range(12):
                    mid = (lo + hi) / 2
                    new = min(self._island_uvs(k, c.lerp(p, mid), False), key=lambda x: far(x, at))
                    if far(new, at) > 4 * step / n + 1e-4 * self.size:
                        hi = mid
                    else:
                        lo, at = mid, new
                return at
            at = new
        return at

    def tidy_uvs(self, resized=False):
        """A new face across a cut of the UVs goes past the edge of its island, or from one island to another:
        its corners are read again from its middle, up to the cut. Every mode's faces, those that wrote their UVs too.
        resized: a wider round goes on past the edge of its island, only what is far from it is read again."""
        if not self.uv_layers or not self.tris:
            return
        first = self.uv_layers[0]
        for f in self.changed_faces():
            if not f.is_valid:
                continue
            c = f.calc_center_median()
            hit = self._nearest_same_side(c, f.normal)
            k = self.island.get(self.tris[hit[2]][2]) if hit is not None else None
            if k is None:
                continue
            tree, lu, lv = self._flat_island(k)
            if tree is None:
                continue
            size = max((v.co - c).length for v in f.verts)
            at = [Vector((l[first].uv.x * lu, l[first].uv.y * lv, 0.0)) for l in f.loops]
            limit = (size if resized else 0.05 * f.calc_area() / max(size, 1e-12)) + 1e-4 * self.size
            loops = list(f.loops)
            if all((tree.find_nearest(q)[3] or 0.0) <= limit for q in at) and all(
                    (at[i] - at[i - 1]).length <= 3 * (loops[i].vert.co - loops[i - 1].vert.co).length + limit
                    for i in range(len(at))):
                continue
            for l in loops:
                uv = self._walk(k, c, l.vert.co, size)
                if uv is not None:
                    for lay, q in zip(self.uv_layers, uv):
                        l[lay].uv = (q.x, q.y)

    def _nearest_tri(self, ids, p):
        best = None
        for ti in ids:
            pts = self.tris[ti][0]
            c = (pts[0] + pts[1] + pts[2]) / 3
            d = (c - p).length
            if best is None or d < best[0]:
                best = (d, ti)
        return best[1] if best else None

    def _ref_face(self, f):
        """Old face a new face takes its UVs from: the one found most often under the face
        (centre and points near its corners) among those facing the same way."""
        c = f.calc_center_median()
        n = f.normal
        votes = {}
        pts = [c] + [v.co.lerp(c, 0.3) for v in f.verts]
        need = len(pts) // 2 + 1         # a majority: the other points can't change the answer
        for p in pts:
            hit = self._nearest_same_side(p, n)
            if hit is not None:
                fid = self.tris[hit[2]][2]
                votes[fid] = votes.get(fid, 0) + 1
                if votes[fid] >= need:
                    return fid
        if votes:
            return max(votes, key=votes.get)
        hit = self.bvh.find_nearest(c)
        return self.tris[hit[2]][2] if hit[2] is not None else None

    def _nearest_same_side(self, p, n, hit=None):
        """Nearest old triangle whose face looks the same way as n (within 60°), else None.
        hit: bvh.find_nearest(p) when already known."""
        if hit is None:
            hit = self.bvh.find_nearest(p)
        if hit[2] is None:
            return None
        if n.length < 0.5 or self.tris[hit[2]][3].dot(n) > 0.5:
            return hit
        hits = self.bvh.find_nearest_range(p, max(hit[3] * 4, 1e-4 * self.size))
        hits = [h for h in hits if self.tris[h[2]][3].dot(n) > 0.5]
        return min(hits, key=lambda h: h[3]) if hits else None

    def apply(self, new_faces=True):
        """new_faces=False: the mode set the UVs of the faces it made (those it left at 0 are
        read here), only fix the old faces that lost / gained / moved a vertex."""
        bm = self.bm
        fl, el, vl = bm.faces.layers.int.get(F_ID), bm.edges.layers.int.get(E_ID), bm.verts.layers.int.get(V_ID)
        if fl is None or el is None or vl is None:
            return
        moved = {v for v in bm.verts if self._moved(v, vl)}
        refs = {}           # new face -> old face under it
        near_cache = {}     # vertex -> nearest old point
        uv_cache = {}       # (vertex, reference face, triangle under it) -> UVs
        on_island = {}      # (vertex, island) -> UVs of the vertex there
        if self.uv_layers and self.tris:
            for f in bm.faces:
                if f[fl] != 0 and f[fl] not in self.face_tris:
                    continue        # an old face away from the change (another piece): as it was
                new_face = f[fl] == 0
                if new_face and not new_faces and any(any(l[lay].uv) for l in f.loops for lay in self.uv_layers):
                    continue
                todo = [l for l in f.loops if new_face or l.vert in moved]
                if not todo:
                    continue
                if new_face:
                    fid = refs[f] = self._ref_face(f)
                    if fid is None:
                        continue
                    ref = self.face_tris[fid]
                else:
                    ref = self.face_tris[f[fl]]
                diag = 0.0
                for ti in ref:
                    u = self.tris[ti][1][0]
                    diag = max(diag, (u[0] - u[1]).length, (u[1] - u[2]).length, (u[2] - u[0]).length)
                tol = max(1e-4, 0.25 * diag)
                rid = fid if new_face else f[fl]
                k = self.island.get(rid)
                own = {l: self._uv_from(self._nearest_tri(ref, l.vert.co), l.vert.co) for l in todo}
                near_by = tol
                if new_face:
                    near_by = max(tol, 0.5 * max((x[0] - y[0]).length for x in own.values() for y in own.values()))
                for l in todo:
                    # one UV for each vertex on each island, or the faces around it come apart in the UVs
                    at = (l.vert, k)
                    if at not in on_island:
                        on_island[at] = self._island_uvs(k, l.vert.co) if k is not None else []
                    uv = next((x for x in on_island[at] if (x[0] - own[l][0]).length < near_by), None)
                    if uv is not None:
                        for lay, q in zip(self.uv_layers, uv):
                            l[lay].uv = (q.x, q.y)
                        continue
                    p = l.vert.co
                    # the nearest old point of a vertex, found once for the faces around it
                    near = near_cache.get(l.vert)
                    if near is None:
                        near = near_cache[l.vert] = self.bvh.find_nearest(p)
                    hit = self._nearest_same_side(p, f.normal, near)
                    # the same vertex, reference face and triangle under it: the same UV
                    key = (l.vert, rid, hit[2] if hit is not None else None)
                    uv = uv_cache.get(key)
                    if uv is None:
                        a = own[l]
                        b = self._uv_from(hit[2], hit[0]) if hit is not None else None
                        uv = uv_cache[key] = b if b is not None and (a[0] - b[0]).length < tol else a
                    for lay, q in zip(self.uv_layers, uv):
                        l[lay].uv = (q.x, q.y)
        if self.marks:
            self._apply_marks(el, moved)
        if self.several and self.tris:
            for f in bm.faces:
                if f[fl] == 0:
                    if f not in refs:
                        refs[f] = self._ref_face(f)
                    if refs[f] is not None:
                        f.material_index = self.mats[refs[f]]
        if self.v_specs or self.f_specs or self.l_specs:
            self._apply_others(fl, vl, refs)

    def _apply_others(self, fl, vl, refs):
        """Vertex groups, colors and generic attributes of the new elements (the modes leave
        them empty). A corner stays with the old face its own face lies on: two faces with a color
        each don't mix."""
        bm = self.bm
        if self.v_specs and self.tris:
            for v in bm.verts:
                if v[vl] == 0:
                    tri = self.tris[self.bvh.find_nearest(v.co)[2]]
                    _write(v, bm.verts, self.v_specs,
                           _blend(self.v_specs, [self.v_vals[i] for i in tri[5]], _weights(v.co, tri[0])))
        if not (self.f_specs or self.l_specs) or not self.tris:
            return
        for f in bm.faces:
            new_face = f[fl] == 0
            if new_face:
                fid = refs[f] if f in refs else self._ref_face(f)
                if fid is None:
                    continue
                if self.f_specs and fid in self.f_vals:
                    _write(f, bm.faces, self.f_specs, self.f_vals[fid])
            else:
                fid = f[fl]
            src = self.l_vals.get(fid) if self.l_specs else None
            if not src:
                continue
            spread = max(_apart(self.l_specs, src[0], x) for x in src)
            for l in f.loops:
                if new_face or l.vert[vl] == 0:
                    p = l.vert.co
                    vals = self._corner_vals(self._nearest_tri(self.face_tris[fid], p), p)
                    hit = self._nearest_same_side(p, f.normal)
                    if hit is not None and self.tris[hit[2]][2] != fid:
                        near = self._corner_vals(hit[2], p)
                        if _apart(self.l_specs, vals, near) <= spread + 1e-4:
                            vals = near     # past the end of that face, on the next one
                    _write(l, bm.loops, self.l_specs, vals)

    def _corner_vals(self, ti, p):
        tri = self.tris[ti]
        src = self.l_vals[tri[2]]
        return _blend(self.l_specs, [src[i] for i in tri[4]], _weights(p, tri[0]))

    def _apply_marks(self, el, moved):
        bm = self.bm
        # old marked segments by their middles: a segment's points are within half its length of
        # its middle, so the ones that can be closer than r are the middles within r + max_half
        # (long segments are cut into pieces of about the median length, so the search stays local)
        if "marks" not in self.kept:
            lens = sorted((m[1] - m[0]).length for m in self.marks)
            piece = max(lens[len(lens) // 2] if lens else 0.0, 1e-9)
            pts = []
            for i, m in enumerate(self.marks):
                k = max(1, int(math.ceil((m[1] - m[0]).length / piece)))
                for j in range(k):
                    pts.append((m[0].lerp(m[1], (j + 0.5) / k), i))
            kd = mathutils.kdtree.KDTree(max(1, len(pts)))
            for n, (p, i) in enumerate(pts):
                kd.insert(p, n)
            kd.balance()
            self.kept["marks"] = piece, pts, kd
        piece, pts, kd = self.kept["marks"]
        max_half = piece / 2

        def candidates(p, r):
            seen = {pts[n][1] for _, n, _ in kd.find_range(p, r + max_half)}
            return [self.marks[i] for i in seen]

        def near(p):
            """(distance, old segment length, mark) of the closest old marked segment."""
            co, i, d0 = kd.find(p)
            if i is None:
                return None
            best = None
            for m in candidates(p, d0 + max_half):
                p0, p1 = m[0], m[1]
                q, t = intersect_point_line(p, p0, p1)
                q = p0 if t < 0 else (p1 if t > 1 else q)
                d = (q - p).length
                if best is None or d < best[0]:
                    best = (d, (p1 - p0).length, m)
            return best
        eps = 1e-6 * self.size
        for e in bm.edges:
            if e[el] != 0:
                # an old edge keeps its own marks, moved or not: a diagonal of the flat faces
                # beside a fillet made narrower lay almost along the marked outline of the fillet
                # and was marked (it is no part of it)
                continue
            a, b = e.verts[0].co, e.verts[1].co
            mid = near((a + b) / 2)
            length = (b - a).length
            if mid is None or length < eps:
                continue
            dm, lm, m = mid
            dirn = (b - a).normalized()
            seg = m[1] - m[0]
            # the middle of the edge lies on an old marked edge, in the same direction
            if dm > 0.45 * max(lm, 0.5 * length) + eps:
                continue
            if seg.length < eps or abs(seg.normalized().dot(dirn)) < 0.8:
                continue
            # and each end lies on the same marked line, next to a marked edge going roughly the
            # same way (an edge between two different marked lines, e.g. along a bore from one
            # marked circle to the other, or a fan edge from an outline to a circle, fails). At a
            # corner several marked edges meet: any of them may be the one.
            spans = [min(x.calc_length() for x in v.link_edges) for v in e.verts]

            def end_ok(p, span):
                for x in candidates(p, 0.45 * span + eps):
                    if x[3] != m[3]:
                        continue
                    sx = x[1] - x[0]
                    lx = sx.length
                    if lx < eps or abs(sx.dot(dirn)) < 0.6 * lx:
                        continue
                    q, t = intersect_point_line(p, x[0], x[1])
                    q = x[0] if t < 0 else (x[1] if t > 1 else q)
                    if (q - p).length <= 0.45 * min(lx, span) + eps:
                        return True
                return False
            if not (end_ok(a, spans[0]) and end_ok(b, spans[1])):
                continue
            attrs = dict(m[2])
            if attrs.get("seam"):
                e.seam = True
            if attrs.get("sharp"):
                e.smooth = False
            for n, lay in self.fl_layers.items():
                if lay is not None and n in attrs:
                    e[lay] = max(e[lay], attrs[n])

    def changed_faces(self):
        """Faces that are new or lost / gained / moved a vertex in the change."""
        bm = self.bm
        fl, vl = bm.faces.layers.int.get(F_ID), bm.verts.layers.int.get(V_ID)
        if fl is None:
            return []
        if getattr(self, "_changed", None) is not None and all(f.is_valid for f in self._changed):
            return self._changed
        tol = (1e-7 * self.size) ** 2
        pos = self.vpos
        out = {f for v in bm.verts if v[vl] == 0 or (v.co - pos[v[vl]]).length_squared > tol for f in v.link_faces}
        fc = self.fcount
        self._changed = [f for f in bm.faces if f in out or f[fl] == 0 or len(f.verts) != fc.get(f[fl])]
        return self._changed

    def free(self):
        for seq, name in ((self.bm.faces, F_ID), (self.bm.edges, E_ID), (self.bm.verts, V_ID)):
            try:
                _remove(seq, name)
            except Exception:
                pass


def _reflex_corner(f, turn=0.0):
    """The vertex where a quad turns the wrong way (concave), or None. turn: the sine of the
    angle it must turn back by at least (0: any)."""
    n = f.normal
    loops = list(f.loops)
    for i, lp in enumerate(loops):
        a, b, c = loops[i - 1].vert.co, lp.vert.co, loops[(i + 1) % 4].vert.co
        d = (b - a).cross(c - b).dot(n)
        if turn:
            if d < -turn * (b - a).length * (c - b).length:
                return lp.vert
        elif d < -1e-12 * max((c - a).length_squared, 1e-30):
            return lp.vert
    return None


def triangulate_ngons(bm, keeper):
    """Triangulate what a change left: faces of more than 4 sides, old triangles that got a
    vertex more (beauty method) and concave quads (cut at their inner corner: an exporter
    splitting them along the other diagonal folds them). Other new quads are kept."""
    fl = bm.faces.layers.int.get(F_ID)
    changed = [f for f in keeper.changed_faces() if f.is_valid]
    ngons = [f for f in changed if
             len(f.verts) > 4 or len(f.verts) == 4 and f[fl] != 0 and keeper.fcount.get(f[fl]) == 3]
    if ngons:
        # the triangles of a selected face stay selected, for the next change
        picked = [f for f in ngons if f.select]
        for part in (picked, [f for f in ngons if not f.select]):
            if part:
                res = bmesh.ops.triangulate(bm, faces=part, quad_method="BEAUTY", ngon_method="BEAUTY")
                if part is picked:
                    for f in res["faces"]:
                        f.select = True
    done = set(ngons)
    return len(ngons) + split_concave_quads([f for f in changed if f not in done], 0.0)


CONCAVE_TURN = 0.035    # about 2 degrees: a quad bent back less than that is left (a straight corner)


NEEDLE = 0.02       # a triangle side shorter than this share of the two others: a needle
FLAT_BACK = -0.985  # normals of two faces lying back on each other, sharper than any knife edge
FLAT_CORNER = math.radians(176)   # a triangle corner this open: the triangle is flat


def weld_needles(keeper, faces):
    """A changed triangle with one side much shorter than the two others is a needle, two of its
    vertices a hair apart: the new one is welded onto the other, an old or border vertex staying
    where it is. Returns how many were welded."""
    bm = keeper.bm
    vl = bm.verts.layers.int.get(V_ID)
    if vl is None:
        return 0
    n = 0
    for f in list(faces):
        if not f.is_valid or len(f.verts) != 3:
            continue
        es = sorted(f.edges, key=lambda e: e.calc_length())
        if es[0].calc_length() >= NEEDLE * es[1].calc_length():
            continue
        a, b = es[0].verts
        # new: made or moved by the change (a split edge copies its vertex's id)
        new_a, new_b = keeper._moved(a, vl), keeper._moved(b, vl)
        if not (new_a or new_b):
            continue        # two old vertices: not made by the change
        # kept: an old vertex, else one on the border
        keep = a if (not new_a or (new_b and a.is_boundary and not b.is_boundary)) else b
        drop = b if keep is a else a
        bmesh.ops.pointmerge(bm, verts=[keep, drop], merge_co=keep.co.copy())
        n += 1
    return n


def join_flat_triangles(faces):
    """A changed triangle with one corner almost straight (a new column a hair beside a step of a
    fixed border) is flat, its normal means nothing: joined to the changed face across its long
    side, the corner stays as a point on that side. Returns how many were joined."""
    n = 0
    fset = {f for f in faces if f.is_valid}
    for f in list(fset):
        if not f.is_valid or len(f.verts) != 3:
            continue
        if max(l.calc_angle() for l in f.loops) < FLAT_CORNER:
            continue
        long = max(f.edges, key=lambda e: e.calc_length())
        other = [g for g in long.link_faces if g is not f]
        if len(other) != 1 or other[0] not in fset:
            continue
        try:
            joined = bmesh.utils.face_join([f, other[0]])
        except ValueError:
            joined = None
        if joined is not None:
            fset.add(joined)
            n += 1
    return n


def split_concave_quads(faces, turn=CONCAVE_TURN):
    """Quads that turn the wrong way at a corner cut in two triangles from that corner (an
    exporter splitting them along the other diagonal folds them). Returns how many."""
    n_conc = 0
    for f in faces:
        if not f.is_valid or len(f.verts) != 4:
            continue
        v = _reflex_corner(f, turn)
        if v is None:
            continue
        vs = list(f.verts)
        opp = vs[(vs.index(v) + 2) % 4]
        try:
            picked, (half, _) = f.select, bmesh.utils.face_split(f, v, opp)
            if picked:
                half.select_set(True)
            n_conc += 1
        except ValueError:
            pass
    return n_conc


# a change that leaves one of these is refused (the mesh goes back as it was)
FOLD_ERR = "This number of segments can't be done here. The new faces would fold over the faces next to them."
CROSS_ERR = "This number of segments can't be done here. A new face would cross itself."
FOLD_DOT = -0.7         # normals of two faces sharing an edge more opposite than this: a fold


def fold_worst(faces):
    """The sharpest pair of faces along the edges of these: the lowest dot of their normals."""
    return min((e.link_faces[0].normal.dot(e.link_faces[1].normal)
                for f in faces for e in f.edges if len(e.link_faces) == 2), default=1.0)


def crosses_itself(f, pts=None):
    """True if a face of 4+ sides has two edges crossing, seen in its own plane. pts: the outline
    it would have, instead of its own."""
    pts = pts or [v.co for v in f.verts]
    m = len(pts)
    if m < 4:
        return False
    n = f.normal
    if n.length < 0.5:
        return False
    u = pts[1] - pts[0]
    u = u - n * u.dot(n)
    if u.length < 1e-12:
        return False
    u = u.normalized()
    w = n.cross(u)
    c = f.calc_center_median()
    p2 = [((p - c).dot(u), (p - c).dot(w)) for p in pts]

    # each end beyond the other edge's line by more than a thousandth of the face (a sliver
    # whose sides touch in a slightly bent face isn't a crossing)
    tol = 1e-3 * max(math.hypot(*p) for p in p2)

    def side(p, q, r):
        """Signed distance of r to the line p q."""
        dx, dy = q[0] - p[0], q[1] - p[1]
        ln = math.hypot(dx, dy)
        if ln < 1e-15:
            return 0.0
        return (dx * (r[1] - p[1]) - dy * (r[0] - p[0])) / ln

    def across(x, y):
        return (x > tol and y < -tol) or (x < -tol and y > tol)
    # a straight side cut in several edges is one: a crossing at one of its vertices is seen too
    straight = [q for i, q in enumerate(p2)
                if abs(side(p2[i - 1], p2[(i + 1) % m], q)) > 0.01 * tol
                or (q[0] - p2[i - 1][0]) * (p2[(i + 1) % m][0] - q[0]) + (q[1] - p2[i - 1][1]) * (p2[(i + 1) % m][1] - q[1]) < 0]
    if len(straight) >= 4:
        p2, m = straight, len(straight)
    for i in range(m):
        a, b = p2[i], p2[(i + 1) % m]
        for j in range(i + 2, m):
            if i == 0 and j == m - 1:
                continue
            c2, d2 = p2[j], p2[(j + 1) % m]
            if across(side(a, b, c2), side(a, b, d2)) and across(side(c2, d2, a), side(c2, d2, b)):
                return True
    return False


def overlaps_itself(f):
    """True if the outline of an n-gon goes over a part of itself, even where it crosses at one of its own
    vertices, which crosses_itself can't tell from a touch. Around a plain outline every point is 0 or 1
    time inside: 2 times or -1 is an overlap, looked for just beside each edge, on both sides."""
    m = len(f.verts)
    if m < 6 or f.normal.length < 0.5:
        return False
    u = f.normal.orthogonal().normalized()
    w = f.normal.cross(u)
    c = f.calc_center_median()
    P = np.array([((v.co - c).dot(u), (v.co - c).dot(w)) for v in f.verts])
    tol = 2e-3 * np.hypot(P[:, 0], P[:, 1]).max()
    D = np.roll(P, -1, 0) - P
    L = np.hypot(D[:, 0], D[:, 1])
    long = L > 1e-12
    A, B, D, L = P[long], np.roll(P, -1, 0)[long], D[long], L[long, None]
    N = np.stack([-D[:, 1], D[:, 0]], 1) / L
    Q = np.concatenate([A + D * t + N * s for t in (0.2, 0.5, 0.8) for s in (tol, -tol)])
    x, y = Q[:, :1], Q[:, 1:]
    left = (B[:, 0] - A[:, 0]) * (y - A[:, 1]) - (x - A[:, 0]) * (B[:, 1] - A[:, 1])
    turns = ((A[:, 1] <= y) & (B[:, 1] > y) & (left > 0)).sum(1) - ((A[:, 1] > y) & (B[:, 1] <= y) & (left < 0)).sum(1)
    return bool(((turns < 0) | (turns > 1)).any())


TURN_ERR = "This number of segments can't be done here. Faces next to the change would turn inside out."


def turned_over(keeper, changed, snap):
    """True if an old face changed in place (it moved, lost or gained a vertex) now faces the
    other way (a tube's outer wall at 3 sides went inside the bore: the caps turned over)."""
    fl = keeper.bm.faces.layers.int.get(F_ID)
    if fl is None:
        return False
    snap.faces.ensure_lookup_table()
    n_old = len(snap.faces)
    for f in changed:
        i = f[fl]
        if 0 < i <= n_old and f.normal.length > 0.5:
            old = snap.faces[i - 1]
            if old.normal.length > 0.5 and old.normal.dot(f.normal) < FOLD_DOT:
                return True
    return False


BENT_ERR = "This number of segments can't be done here. A flat face next to it would be pulled out of shape."
BENT = 0.012        # share of the changed part's size a flat face beside it may leave its plane


def bent(keeper, changed, snap):
    """True if a flat n-gon beside the change is no longer flat. A facet of a round surface next to it may
    follow the new points: only the export's own normals tell them apart."""
    fl = keeper.bm.faces.layers.int.get(F_ID)
    snap.faces.ensure_lookup_table()
    part = [v.co for f in changed if f[fl] == 0 for v in f.verts]
    if not part:
        return False
    size = max(max(p[k] for p in part) - min(p[k] for p in part) for k in range(3))
    off = set()
    for f in changed:
        i = f[fl]
        if not 0 < i <= len(snap.faces) or len(snap.faces[i - 1].verts) < 5:
            continue
        old = snap.faces[i - 1]
        c, n = old.calc_center_median(), old.normal
        flat = max(abs((v.co - c).dot(n)) for v in old.verts)
        out = max(abs((v.co - c).dot(n)) for v in f.verts) - flat
        if flat < BENT * size and out > BENT * size:
            off.add(i - 1)
    if not off:
        return False
    me = bpy.data.meshes.new("_facetor_flat")
    try:
        snap.to_mesh(me)
        if not me.has_custom_normals:
            return False        # a wavy surface or a flat one: nothing tells
        cn = me.corner_normals
        for i in off:
            ns = [cn[k].vector for k in me.polygons[i].loop_indices]
            if all(n.dot(ns[0]) > 0.9995 for n in ns):
                return True
        return False
    finally:
        bpy.data.meshes.remove(me)


GAP_ERR = "This number of segments can't be done here. A part of the surface would be lost."
GAP = 1.5           # how far the new faces may be from the old ones, 1 for a whole circle's sides


def lost_surface(keeper, changed, snap, count):
    """How far the new faces leave a place the selected ones covered. The sides of a whole circle are at a third of GAP
    at most: further than that a line has jumped somewhere else."""
    fl = keeper.bm.faces.layers.int.get(F_ID)
    here = {f[fl] for f in keeper.bm.faces}
    gone = [f for f in snap.faces if f.select and f.index + 1 not in here]
    if not gone or not changed:
        return 0.0
    at, pts, faces = {}, [], []
    for f in changed:
        for v in f.verts:
            if v not in at:
                at[v] = len(pts)
                pts.append(v.co.copy())
        faces.append([at[v] for v in f.verts])
    tree = BVHTree.FromPolygons(pts, faces)
    old = {v for f in gone for v in f.verts}
    # (a circle is as wide in two directions, whatever the length of its wall)
    size = sorted(max(v.co[k] for v in old) - min(v.co[k] for v in old) for k in range(3))[1]
    most = size * (1 - math.cos(math.pi / min(12, max(3, count))))
    found = [tree.find_nearest(p)[3] for p in [v.co for v in old] +
             [(e.verts[0].co + e.verts[1].co) / 2 for e in {e for f in gone for e in f.edges}]]
    return max(found) / most if most else 0.0


def bad_faces(keeper, folds_before, snap=None, sharp=1.0, count=0):
    """What a change left that isn't allowed: an error, or None. folds_before: the
    sharpest pair of faces of the region before: with a thin fin or a knife edge there already, only
    a face lying back on its neighbour is a fold. sharp: the sharpest edge the change has a reason for."""
    changed = ordered(f for f in keeper.changed_faces() if f.is_valid)
    if any(crosses_itself(f) for f in changed):
        return CROSS_ERR
    fl = keeper.bm.faces.layers.int.get(F_ID)
    if snap is not None:
        snap.faces.ensure_lookup_table()
        for f in changed:
            if overlaps_itself(f) and not (0 < f[fl] <= len(snap.faces) and overlaps_itself(snap.faces[f[fl] - 1])):
                return CROSS_ERR
    if fold_worst([f for f in changed if f[fl] == 0] if folds_before < FOLD_DOT else changed) < \
            (min(FOLD_DOT, sharp - 1e-3) if folds_before >= FOLD_DOT else min(folds_before - 1e-3, FLAT_BACK)):
        return FOLD_ERR
    if snap is not None and bent(keeper, changed, snap):
        return BENT_ERR
    if snap is not None and turned_over(keeper, changed, snap):
        return TURN_ERR
    if snap is not None and count and lost_surface(keeper, changed, snap, count) > GAP:
        return GAP_ERR
    return None
