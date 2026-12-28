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

"""Fillets of a CAD export that meet, each surface cut its own way.

A modeller exports every fillet as its own patch: the edges of a pocket are cylinders, tori where they
turn, spheres where three meet, often in two halves, with lines that don't meet from one to the next.
The network mode (corners.py) reads quads that go on from fillet to fillet and finds nothing here.

This one reads the patches as surfaces (engine_field): the parts of the selection whose UVs go on are
the exporter's patches, put together when they lie on one surface. A patch with faces outside the
selection on both sides is a fillet, cut along with new lines at even places between them: neighbours
divide the same arc, so their lines meet. A patch with fillets on every side is a corner, filled again
with the pattern of Blender's Bevel.
"""

import math
import traceback

import bmesh
import numpy as np
from mathutils import Vector

from .attributes import F_ID
from .core import edge_between, ordered
from .corners import _fill_corner
from . import engine_field, memo
from .engine_field import (DEBUG, MAX_FACES, SLIP, Refuse, _arc_profile, _clear, _clear_lines, _clear_points, _crossed,
                           _cut, _direction, _lines_lost, _motions, _pieces, _place, _read, _segments, _surface, _tree, _ways,
                           corner_normals, finish, ids, keep_edges, speck, start)

MAX_PATCHES = 200


def _islands(sel, uv):
    """The selected faces by CAD patch: joined where the UVs go on over the edge."""
    left, out, S = set(sel), [], set(sel)
    for f0 in sel:
        if f0 not in left:
            continue
        left.discard(f0)
        part, stack = [], [f0]
        while stack:
            f = stack.pop()
            part.append(f)
            for l in f.loops:
                for o in l.edge.link_loops:
                    if o is l or o.face not in left:
                        continue
                    a, b = (o, o.link_loop_next) if o.vert is l.vert else (o.link_loop_next, o)
                    if (a[uv].uv - l[uv].uv).length < 1e-4 and (b[uv].uv - l.link_loop_next[uv].uv).length < 1e-4:
                        left.discard(o.face)
                        stack.append(o.face)
        out.append(part)
    return out


class _Patch:
    def __init__(self, faces, normals, loose=False):
        self.faces = faces
        self.P = np.array([v.co[:] for f in faces for v in f.verts])
        self.N = np.array([normals[f.index, v.index][:] for f in faces for v in f.verts])
        lam, self.moves, _, size = _motions(self.P, self.N)
        self.free = _ways(lam, self.moves, size)    # motions that slide it along itself
        if not self.free and not loose:
            raise Refuse("a patch that isn't a surface of one motion")
        self.free = min(self.free, 3)

    def slip(self, other):
        """How far this patch's motions are from sliding the other one along itself too: 0 on the
        same surface."""
        worst = 0.0
        for w, d in self.moves[:self.free]:
            V = np.cross(w, other.P) + d
            speed = np.sqrt((V ** 2).sum(1).mean())
            worst = max(worst, np.sqrt(((V * other.N).sum(1) ** 2).mean()) / speed if speed > 1e-12 else 1.0)
        return worst


def _one_surface(a, b, normals):
    """The two patches put together when they lie on one surface, else None: together they still slide
    along themselves in as many ways as the one that slides least (a narrow patch seems free to
    slide more ways than it is)."""
    try:
        p = _Patch(a.faces + b.faces, normals)
        if p.free < min(a.free, b.free) or max(p.slip(a), p.slip(b)) > 2 * SLIP:
            return None         # (each one on its own: a small patch weighs nothing in the whole)
        if p.free == 1:
            kind, c, axis = _surface(p.P, p.N)
            if kind == "turn" and not _arc_profile({v for f in p.faces for v in f.verts}, c, axis)[2]:
                return None
    except Refuse:
        return None
    return p


def _kept(name, sel, normals, uv, read):
    """What `read` finds on these faces, a refusal too, kept between the modal's steps: it says nothing of
    the count asked."""
    def make():
        try:
            return None, read()
        except Refuse as why:
            return str(why), None
    why, found = memo.of_faces(name, sel, normals, uv, make)
    if why is not None:
        raise Refuse(why)
    return found, {f.index: f for f in sel}


def _surfaces(sel, normals, uv, loose=False):
    """The patches, those of one surface that touch put together: (patches, faces left out). loose: a patch that
    is no surface of one motion is kept, on its own."""
    def read():
        patches, out = _read_surfaces(sel, normals, uv, loose)
        return [[f.index for f in p.faces] for p in patches], [f.index for f in out]
    (patches, out), face = _kept("surfaces %d" % loose, sel, normals, uv, read)
    return [_Patch([face[i] for i in p], normals, loose) for p in patches], [face[i] for i in out]


def _read_surfaces(sel, normals, uv, loose):
    patches = [_Patch(p, normals, loose) for p in _islands(sel, uv)]
    if not 1 < len(patches) <= MAX_PATCHES:
        raise Refuse("one patch")
    owner = {f: i for i, p in enumerate(patches) for f in p.faces}

    def around(i):
        return sorted({owner[g] for f in patches[i].faces for e in f.edges for g in e.link_faces
                       if g in owner and owner[g] != i and patches[owner[g]] is not None})

    def take(i, j, p):
        patches[i], patches[j] = p, None
        for f in p.faces:
            owner[f] = i
    # the ones that say most about their surface first; a single face says nothing
    todo = sorted((i for i, p in enumerate(patches) if len(p.faces) > 1 and p.free), key=lambda i: -len(patches[i].faces))
    for i in todo:
        again = patches[i] is not None
        while again:
            again = False
            for j in around(i):
                if len(patches[j].faces) > 1 and patches[j].free:
                    p = _one_surface(patches[i], patches[j], normals)
                    if p is not None:
                        take(i, j, p)
                        again = True
                        break
    # a face alone goes with the surface it lies on, or is a flat face caught between the fillets,
    # left as it is
    out, size = [], math.sqrt(math.fsum(f.calc_area() for f in sel) / len(sel))
    for i in range(len(patches)):
        if patches[i] is None or len(patches[i].faces) > 1:
            continue
        near = {j: patches[j].slip(patches[i]) for j in around(i) if len(patches[j].faces) > 1}
        # (a face with no size tells nothing: with a fillet, so that a corner keeps one plain border)
        tiny = speck(patches[i].faces[0], size)
        j = min(near, key=lambda j: (tiny and patches[j].free > 2, near[j]), default=None)
        if j is not None and (tiny or near[j] < 0.05):
            take(j, i, _Patch(patches[j].faces + patches[i].faces, normals, loose))
        else:
            out += patches[i].faces
            patches[i] = None
    return [_Patch(ordered(p.faces), normals, loose) for p in patches if p is not None], out


def cad_surfaces(bm, obj):
    """The selected faces by surface of the CAD export, None when it is only one or there are no UVs to tell."""
    uv, sel = bm.loops.layers.uv.active, [f for f in bm.faces if f.select]
    if uv is None or not 3 <= len(sel) <= MAX_FACES:
        return None
    bm.faces.index_update()
    bm.verts.index_update()
    try:
        patches, out = _surfaces(sel, corner_normals(obj, sel), uv, True)
    except Refuse:
        return None
    parts = [p.faces for p in patches] + [[f] for f in out]
    return parts if len(patches) > 1 else None


def _fillet(p, normals, count, uv, sel):
    """The field that goes across a fillet: constant along its borders with the faces around, growing
    along those with the next fillets."""
    surface = _surface(p.P, p.N)
    best = None
    for across in (False, True):
        try:
            s = _read(p.faces, normals, count, uv, surface=surface, across=across, selection=sel)
        except Refuse:
            continue
        at, mine = s["at"], s["mine"]
        us = [u for u, _, _ in at.values()]
        span = (max(us) - min(us)) or 1.0
        score = []
        for e in s["border"]:
            u = abs(at[e.verts[0]][0] - at[e.verts[1]][0]) / span
            score.append(-u if all(g in mine for g in e.link_faces) else u)
        score = math.fsum(score)        # (whatever the order of the set)
        if best is None or score < best[0]:
            best = (score, s)
    if best is None or best[1]["full"]:
        raise Refuse("no field across a fillet")
    best[1]["seams"] = []       # the same places in every fillet, or their lines wouldn't meet
    return best[1]


def _corner_arcs(border, fillets_at):
    """The border of a corner as arcs between the points where two fillets meet, in order: lists of
    vertices, the last back to the first point."""
    link = {}
    for e in ordered(border):
        for v in e.verts:
            link.setdefault(v, []).append(e)
    if any(len(es) != 2 for es in link.values()):
        raise Refuse("a corner whose border isn't one loop")
    v0 = next((v for v in ordered(link) if len(fillets_at.get(v, ())) > 1), None)
    if v0 is None:
        raise Refuse("a corner with no fillets around")
    loop, e = [v0], link[v0][0]
    while True:
        v = e.other_vert(loop[-1])
        if v is v0:
            break
        loop.append(v)
        e = next(x for x in link[v] if x is not e)
    if len(loop) != len(link):
        raise Refuse("a corner whose border isn't one loop")
    arcs, cur = [], [loop[0]]
    for v in loop[1:] + loop[:1]:
        cur.append(v)
        if len(fillets_at.get(v, ())) > 1:
            arcs.append(cur)
            cur = [v]
    return arcs


def patches_change(bm, obj, count):
    """The selected fillets, each surface its own patch, changed to `count` segments. Returns the
    directions to draw, or None (the mesh is then left changed: restore it)."""
    uv = bm.loops.layers.uv.active
    if uv is None or count < 1:
        return None
    sel, normals, before = start(bm, obj)
    if sel is None:
        return None
    try:
        drawn = _change(bm, sel, normals, count, uv, before)
    except Refuse as why:
        if DEBUG:
            print("engine_patches:", why)
        return None
    except Exception:
        if DEBUG:
            traceback.print_exc()
        return None
    return drawn if finish(bm, before) else None


def patches_count(bm, obj):
    """The segments the fillets have now (the commonest), None when they can't be read."""
    counts = patches_counts(bm, obj)
    return max(sorted(set(counts)), key=counts.count) if counts else None


def patches_counts(bm, obj):
    """The segments of each fillet now, [] when they can't be read."""
    uv = bm.loops.layers.uv.active
    sel = [f for f in bm.faces if f.select]
    if uv is None or not 3 <= len(sel) <= MAX_FACES:
        return []
    bm.faces.index_update()
    bm.verts.index_update()
    try:
        normals = corner_normals(obj, sel)
        _, fillets, _, S = _parts(sel, normals, uv)
        return [n for n in (_segments(_fillet(p, normals, 3, uv, S)) for p, _ in fillets) if n]
    except Refuse:
        return []
    except Exception:
        if DEBUG:
            traceback.print_exc()
        return []


def _parts(sel, normals, uv):
    """(faces left out, fillets, corners, faces changed): each part with the edges around it."""
    fillets, corners = [], []
    surfaces, out = _surfaces(sel, normals, uv)
    S = set(sel) - set(out)
    for p in surfaces:
        mine = set(p.faces)
        border = {e for f in p.faces for e in f.edges if any(g not in mine for g in e.link_faces) or e.is_boundary}
        alone = [e for e in border if not all(g in S for g in e.link_faces) or e.is_boundary]
        (corners if p.free == 3 and not alone else fillets).append((p, border))
    if len(fillets) < 2:
        raise Refuse("no fillets that meet")
    return out, fillets, corners, S


def _change(bm, sel, normals, count, uv, before):
    out, fillets, corners, S = _parts(sel, normals, uv)
    fl = bm.faces.layers.int[F_ID]
    for f in out:
        f[fl] = f.index + 1         # its id again: not part of the change
    if out:
        before["tree"] = _tree(ordered(S))
    # the corners' points: where the borders of two fillets meet on them
    fillets_at = {}
    for i, (p, border) in enumerate(fillets):
        for v in {v for e in border for v in e.verts}:
            fillets_at.setdefault(v, set()).add(i)
    marks = []
    for p, border in corners:
        on = {v for e in border for v in e.verts}
        marks.append([v for v in on if len(fillets_at.get(v, ())) > 1])
    cracks = {e for e in bm.edges if e.is_boundary}     # left by the export: not the hole of a corner
    read = [_fillet(p, normals, count, uv, S) for p, _ in fillets]
    engine_field.TRIED = True
    look = [(p.faces[0].material_index, p.faces[0].smooth, _surface(p.P, p.N)[1],
             float(np.linalg.norm(p.P - np.array(_surface(p.P, p.N)[1]), axis=1).mean())) for p, _ in corners]
    drawn, regions = [], []
    for s in read:
        s["ids"] = ids(bm)
        _late(s)
        _place(s)
        drawn.append(_direction(s, before["tree"][0]))
        s["crossed"] = _crossed(s)
        regions.append(_cut(bm, s))
    # the corners' faces out, their border with the fillets stays
    holes = []
    for (p, border), points in zip(corners, marks):
        holes.append([v for v in points if v.is_valid])
    gone = [f for p, _ in corners for f in p.faces if f.is_valid]
    if gone:
        bmesh.ops.delete(bm, geom=gone, context="FACES_ONLY")
        loose = [e for e in bm.edges if not e.link_faces and any(v.link_faces for v in e.verts) or e.is_wire]
        bmesh.ops.delete(bm, geom=loose, context="EDGES")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_edges], context="VERTS")
    for s, region in zip(read, regions):
        s["verts"] = [v for v in s["verts"] if v.is_valid]
        s["outside"] = {v: g for v, g in s["outside"].items() if v.is_valid}
        s["old"] = _clear_lines(bm, s, [f for f in region if f.is_valid])
    # a vertex between two fillets goes once both let it go
    for s in read:
        s["old"] = {v for v in s["old"] if v.is_valid}
    # (the points a fillet's new lines made on its border are its own, whichever is cut first)
    kept = {v for s in read for v in [*s["verts"], *s["on"]] if v.is_valid and v not in s["old"]}
    for s in read:
        _clear_points(bm, s, ordered(v for v in s["old"] if v.is_valid and v not in kept))
    for points, (material, smooth, centre, radius) in zip(holes, look):
        around = _hole_edges(points, cracks)
        at = {v: (0, 1) for v in points}
        arcs = _corner_arcs(around, at)
        if any(len(a) != count + 1 for a in arcs):
            raise Refuse("the fillets around a corner end on it with %s segments"
                         % ", ".join(str(len(a) - 1) for a in arcs))

        def project(co, centre=centre, radius=radius):
            d = co - centre
            return centre + d.normalized() * radius if d.length > 1e-12 else co
        new = _fill_corner(bm, arcs, count, project, material, smooth)
        e = edge_between(arcs[0][0], arcs[0][1])
        mine = next(l for l in e.link_loops if l.face in new)
        other = next(l for l in e.link_loops if l.face not in new)
        if mine.vert is other.vert:
            for f in new:
                f.normal_flip()
        for f in new:
            f[fl] = -1
    lost = [_lines_lost(bm, s, s["crossed"]) for s in read]
    if any(lost):
        engine_field.HELD = True
        raise Refuse("%s lines of %d have no room" % (lost, count - 1))
    return drawn


def _hole_edges(points, cracks):
    """The open edges of the hole a corner left, from its points; cracks: the edges open before."""
    seen, stack, out = set(points), list(points[:1]), set()
    while stack:
        v = stack.pop()
        for e in v.link_edges:
            if e.is_boundary and e not in out and e not in cracks:
                out.add(e)
                o = e.other_vert(v)
                stack.append(o)
                seen.add(o)
    return out


def _late(s):
    """Vertices the fillets cut before this one left on its border: placed on its field too."""
    at = s["at"]
    known = set(at)
    for e in list(s["border"]):
        if not e.is_valid:
            s["border"].discard(e)
    faces = [f for f in s["sel"] if f.is_valid]
    inside = s["inside"]
    for f in faces:
        for e in f.edges:
            if any(g not in inside for g in e.link_faces) or e.is_boundary:
                s["border"].add(e)
        new = [v for v in f.verts if v not in known]
        if not new:
            continue
        loop = list(f.verts)
        n = len(loop)
        for v in new:
            i = loop.index(v)
            a = next(loop[(i - k) % n] for k in range(1, n) if loop[(i - k) % n] in known)
            b = next(loop[(i + k) % n] for k in range(1, n) if loop[(i + k) % n] in known)
            t = (v.co - a.co).length / ((v.co - a.co).length + (b.co - v.co).length)
            at[v] = tuple(x + (y - x) * t for x, y in zip(at[a], at[b]))
            s["verts"].append(v)
            s["outside"][v] = []
            s["free"].add(v)
            s["late"].add(v)


# ---------------------------------------------------------------------------
# A part turned around one axis, whatever is cut into it
# ---------------------------------------------------------------------------

def _around_axis(sel, normals, uv):
    """(point, axis, faces turned around it) when most of the selection turns around one axis: a screw's
    wall, chamfer and countersink. Its recess and its flat faces are left out."""
    def read():
        c, a, on = _read_axis(sel, normals, uv)
        return tuple(c), tuple(a), [f.index for f in on]
    (c, a, on), face = _kept("axis", sel, normals, uv, read)
    return Vector(c), Vector(a), [face[i] for i in on]


def _read_axis(sel, normals, uv):
    patches = []
    for fs in _islands(sel, uv):
        try:
            patches.append(_Patch(fs, normals))
        except Refuse:
            pass            # a detail
    best = None
    for p in sorted(patches, key=lambda p: -len(p.faces))[:12]:
        try:
            kind, c, a = _surface(p.P, p.N)
        except Refuse:
            continue
        if kind != "turn":
            continue
        turn = _Patch.__new__(_Patch)
        turn.moves, turn.free = [(np.array(a), -np.cross(np.array(a), np.array(c)))], 1
        on = [f for q in patches if np.abs(q.N @ np.array(a)).min() < 0.999 and turn.slip(q) < 2 * SLIP
              for f in q.faces]
        if best is None or len(on) > len(best[2]):
            best = (c, a, on)
    if best is None or 2 * len(best[2]) < len(sel) or len(best[2]) < 8:
        raise Refuse("no axis most of it turns around")
    if len(best[2]) == len(sel) and len(_pieces(sel)) == 1:
        raise Refuse("one surface of revolution")
    return best


def axis_change(bm, obj, count, reach=0.0, shift=None):
    """A part turned around one axis changed to `count` sides, its details kept. Returns the direction
    to draw, or None (the mesh is then left changed: restore it). shift: with the edges where its surfaces
    meet kept (engine_field.keep_edges), the lines turned by this part of a segment."""
    uv = bm.loops.layers.uv.active
    if uv is None or count < 3:
        return None
    sel, normals, before = start(bm, obj)
    if sel is None:
        return None
    try:
        c, a, on = _around_axis(sel, normals, uv)
        S, fl = set(on), bm.faces.layers.int[F_ID]
        details = {f.index + 1 for f in sel if f not in S}
        for f in sel:
            if f not in S:
                f[fl] = f.index + 1         # its id again: a detail, not part of the change
        before["tree"] = _tree(ordered(on))
        s = _read(ordered(on), normals, count, uv, surface=("turn", c, a))
        if not s["full"]:
            raise Refuse("not all the way around")
        engine_field.READ = engine_field.TRIED = True
        s["ids"] = ids(bm)
        if shift is not None:
            keep_edges(s, normals, count, shift)
            before["sag"] = s["sag"]
            s["rail ids"] = {e[s["ids"][1]] for e in s["rails"]}
        _place(s, reach)
        drawn = [_direction(s, before["tree"][0])]
        _clear(bm, s, _cut(bm, s))
    except Refuse as why:
        if DEBUG:
            print("engine_patches:", why)
        return None
    except Exception:
        if DEBUG:
            traceback.print_exc()
        return None
    if not finish(bm, before):
        return None
    for f in bm.faces:          # the whole part stays selected
        if f[fl] in details:
            f.select = True
    return drawn


def axis_count(bm, obj):
    """The sides of such a part now, None when it isn't one."""
    uv = bm.loops.layers.uv.active
    sel = [f for f in bm.faces if f.select]
    if uv is None or not 3 <= len(sel) <= MAX_FACES:
        return None
    bm.faces.index_update()
    bm.verts.index_update()
    try:
        normals = corner_normals(obj, sel)
        c, a, on = _around_axis(sel, normals, uv)
        s = _read(ordered(on), normals, 3, uv, surface=("turn", c, a))
        return _segments(s) if s["full"] else None
    except Refuse:
        return None
    except Exception:
        if DEBUG:
            traceback.print_exc()
        return None
