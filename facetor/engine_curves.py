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

"""General engine, curves: a curve held by the faces around it moved onto new points, and the
strips built between two such curves.

  outline arc     the rounded corner of a flat outline (an open edge chain on an n-gon)
  hole            a hole's rim; with a wall, the wall is a strip between the two rims
  strip           a messy extruded strip (CAD n-gons, T vertices) rebuilt from its two ends
  stacked strips  several strips along the same curve, sharing the curves between them
  edge chain      an open chain between n-gons: the chain itself, or the columns around it (S)

Shared pieces: build_held_curve (one curve alone), curve_points (an end curve: pinned pieces,
held in place or rebuilt free), strip_row (one row of faces between two curves with the
vertices of the straight sides), row_links (a row stitched against a fixed row with n-gons).
Same results as outline.outline_arc_rebuild, holes.hole_rebuild, strips.strip_rebuild /
stacked_rebuild / chain_only_rebuild / chain_only_columns, which stay as fallback.
"""

import math

import numpy as np
import bmesh
from mathutils import Vector

from .core import (NO_CORNER_ERR, anchored_base, chain_end_corner, choose_ref_axis, edge_between, extract_grid, hole_frame, hole_points,
                   keep_closed, keep_open, orient_new_faces, ordered)
from .engine import held_chain
from .grid import _free_flat_side, _resize_chain, resample_bands
from .holes import _hole_width, hole_wall, selected_loops, tube_loop
from .outline import _uv_fit, outline_arc_merge, outline_arc_points
from .safety import guarded
from .strips import _poly_param, pinned_plan, pinned_points, resize_pinned, strip_check

STRIP_ERR = "This strip can't be rebuilt with this number of segments. Its new faces would tear the mesh where it joins the rest."


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------

def build_held_curve(bm, chain, closed, count, targets, fits=(), straight=False):
    """The chain resized in place (outside joined vertices kept) and moved onto targets, the
    UVs of the faces around refitted (fits: flat faces, position -> UV), selected. straight:
    the new rim must go from one new vertex to the next. False if it can't."""
    new = held_chain(bm, chain, closed, count, targets)
    if len(new) != (count if closed else count + 1):
        return False
    if straight and any(edge_between(new[i], new[(i + 1) % count]) is None for i in range(count)):
        return False
    if fits:
        nset = set(new)
        for f in {f for v in new for f in v.link_faces}:
            for l in f.loops:
                if l.vert in nset:
                    for layer, sol in fits:
                        l[layer].uv = tuple(np.array(tuple(l.vert.co) + (1.0,)) @ sol)
    for v in new:
        v.select = True
    if not closed:
        for a, b in zip(new, new[1:]):
            e = edge_between(a, b)
            if e:
                e.select = True
    return True


def curve_points(bm, chain, closed, count, pts, slots=None, fans=False):
    """An end curve on its new points: each piece between pinned vertices resized on its own
    (slots), resized in place when outside faces hold it (fans: the flat triangles around are
    joined first when it loses vertices), else rebuilt free (an open curve keeps its ends).
    None if it can't."""
    if slots:
        c = resize_pinned(bm, chain, slots, pts)
        if c is None:
            return None
    elif any(f for v in chain for f in v.link_faces):
        if fans and count < len(chain) - (0 if closed else 1):
            _free_flat_side(bm, chain, closed, fans_only=True)
        c = _resize_chain(bm, chain, closed, count, pts)
    elif closed:
        c = [bm.verts.new(p) for p in pts]
    else:
        c = [chain[0]] + [bm.verts.new(p) for p in pts[1:-1]] + [chain[-1]]
    if len(c) != len(pts):
        return None
    for v, p in zip(c, pts):
        v.co = p
    return c


def strip_row(bm, a, b, count, closed, S1, S2, mat, smooth):
    """One row of faces between the curves a and b (count segments); an open row takes the
    inner vertices of its straight sides S1 (at the start) and S2 (at the end)."""
    new_faces = []
    for c in range(count):
        c1 = (c + 1) % len(a)
        vs = [a[c], a[c1]]
        if not closed and c == count - 1:
            vs += S2
        vs += [b[c1], b[c]]
        if not closed and c == 0:
            vs += list(S1)
        f = bm.faces.new(vs)
        f.material_index = mat
        f.smooth = smooth
        new_faces.append(f)
    return new_faces


def _clear_strips(bm, faces, region_edges, keep_edges, interior):
    """The old faces, the edges that went across them (they would hold the curves' vertices)
    and the inner vertices removed."""
    bmesh.ops.delete(bm, geom=list(faces), context="FACES_ONLY")
    loose = [e for e in region_edges if e.is_valid and not e.link_faces and e not in keep_edges]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="EDGES")
    if interior:
        bmesh.ops.delete(bm, geom=[v for v in interior if v.is_valid], context="VERTS")


def _curve_edges(bm, chains, closed):
    out = set()
    for chain in chains:
        seq = chain + ([chain[0]] if closed else [])
        for a, b in zip(seq, seq[1:]):
            e = bm.edges.get((a, b))
            if e:
                out.add(e)
    return out


# ---------------------------------------------------------------------------
# Outline arc
# ---------------------------------------------------------------------------

def read_outline_arc(bm, arc):
    """The UV fits of the flat faces along the arc."""
    faces = {f for a, b in zip(arc["chain"], arc["chain"][1:]) for f in edge_between(a, b).link_faces}
    return _uv_fit(bm, ordered(faces))


def outline_change(bm, arc, count, op, profile=None):
    """The rounded corner of a flat outline resampled; width 0 merges it into its corner."""
    if getattr(op, "width", 1.0) < 1e-4:
        return outline_arc_merge(bm, arc)
    if count < 1:
        return "Use 1 segment or more."
    pts, err = outline_arc_points(arc, count, op.shape, op.profile_shape, op.width, profile)
    if err:
        return err
    fits = read_outline_arc(bm, arc)
    ok, _ = guarded(bm, lambda: build_held_curve(bm, arc["chain"], False, count, pts, fits),
                    allow_wire=arc.get("wire", False))
    if not ok:
        return "Use more segments. This arc can't be changed safely with this number."
    return None


# ---------------------------------------------------------------------------
# Hole
# ---------------------------------------------------------------------------

def read_hole(bm, loop):
    """A hole's rim: (error, frame, wall, anchors), anchors = rim points where lines of the
    faces around end."""
    frame = hole_frame([v.co.copy() for v in loop])
    if frame is None:
        return "This loop can't be read as a hole. It isn't round seen from any direction.", None, None, None
    if tube_loop(bm, loop, frame):
        return "Select the tube's faces. This edge loop goes around a tube, not a hole.", None, None, None
    wall = hole_wall(bm, loop, frame)
    wall_edges = {e for f in wall for e in f.edges}
    lset = set(loop)
    anchors = [v.co.copy() for v in loop
               if any(e not in wall_edges and e.other_vert(v) not in lset for e in v.link_edges)]
    return None, frame, wall, anchors


def _side_wall(loop, first):
    """The wall that starts at a closed outline, on one side of it: one quad along each edge, then the
    next ones as long as they go on in the same planes. None if that side isn't one."""
    n = len(loop)
    ring = []
    for i, v in enumerate(loop):
        e = edge_between(v, loop[(i + 1) % n])
        # (the side of the outline: the corner that starts there goes along it, or against it)
        ring.append(next((l.face for l in e.link_loops if (l.vert is v) == first), None) if e else None)
    wall, cur, seen = [], [edge_between(v, loop[(i + 1) % n]) for i, v in enumerate(loop)], set()
    while True:
        if any(f is None or len(f.verts) != 4 or f in seen for f in ring) or len(set(ring)) != n:
            break
        nxt = []
        for f, e in zip(ring, cur):
            l = next(l for l in f.loops if l.edge is e)
            nxt.append(l.link_loop_next.link_loop_next.edge)
        if any(not set(a.verts) & set(b.verts) for a, b in zip(nxt, nxt[1:] + nxt[:1])):
            break
        wall += ring
        seen |= set(ring)
        after = [next((g for g in e.link_faces if g is not f), None) for f, e in zip(ring, nxt)]
        if any(g is None or g.normal.dot(f.normal) < 0.9998 for g, f in zip(after, ring)):
            break
        ring, cur = after, nxt
    return wall or None


def outline_walls(bm, sel):
    """Closed outlines that are no plain circle (a letter, an ellipse, a shaft with a flat), picked by
    their edges or by the flat faces they go around: (the walls that start there, the faces on the
    other side of the outlines), or None."""
    if sel:
        S = set(sel)
        if any(len(f.verts) < 5 or any(g in S for e in f.edges for g in e.link_faces if g is not f) for f in sel):
            return None
        loops = [[v for v in f.verts] for f in sel]
    else:
        loops = selected_loops(bm)
        if not loops:
            return None
    walls, caps, plain = [], [], True
    for loop in loops:
        pts = [v.co for v in loop]
        frame = hole_frame([p.copy() for p in pts])
        wall = hole_wall(bm, loop, frame) if frame else None
        if frame and not wall:
            n = sum(((a - pts[0]).cross(b - pts[0]) for a, b in zip(pts[1:], pts[2:])), Vector())
            flat = n.length > 0.0 and all(abs((p - pts[0]).dot(n.normalized())) < 0.001 * frame[2] for p in pts)
            if not flat or abs(n.normalized().dot(frame[0])) > 0.9998:
                return None             # a circle without a wall: a hole's rim
        elif frame:
            grid, err = extract_grid(wall)
            if grid is not None and not err and sum(grid.cyclic) == 1:
                d = 0 if grid.cyclic[0] else 1
                plain = plain and resample_bands(grid, d) == [None]     # (a shaft with a flat)
        if not wall:
            plain = False
            sides = [w for w in (_side_wall(loop, k) for k in (True, False)) if w]
            if not sides:
                return None
            wall = [f for w in sides for f in w]
        walls += wall
        edges = [edge_between(v, loop[(i + 1) % len(loop)]) for i, v in enumerate(loop)]
        caps += [f for e in edges for f in e.link_faces if f not in set(wall)]
    if plain or set(walls) & set(sel or ()):
        return None
    return ordered(set(walls)), ordered(set(caps))


def hole_change(bm, loop, count, width=1.0):
    """A hole's rim resized in place; with a wall, the wall rebuilt as a strip."""
    if count < 3:
        return "A hole needs at least 3 sides."
    err, frame, wall, anchors = read_hole(bm, loop)
    if err:
        return err
    pts = [v.co.copy() for v in loop]
    scale = None
    if abs(width - 1.0) > 1e-6:
        loops = [loop]
        if wall:
            # the wall's other outline (the far side of a plate, the floor of a blind hole)
            wv = {v for f in wall for v in f.verts}
            loops.append([v for v in wv if v not in set(loop) and
                          any(g not in set(wall) for g in v.link_faces)])
        scale, err = _hole_width(bm, loops, wall, frame, width)
        if err:
            return err
    held = None
    if count < len(anchors) < len(loop):
        held = ("Use at least %d sides on this hole. %d lines of the faces around end on its rim."
                % (len(anchors), len(anchors)))
    if wall:
        err = strip_change(bm, wall, count, transform=scale, first=loop, anchors=anchors)
        return held if err and held and err == STRIP_ERR else err
    # new vertices turned onto the anchors when they can be, so the faces around stay convex
    targets = hole_points(frame, pts, count, anchored_base(frame, pts, anchors, count))[0]
    if scale is not None:
        targets = [scale(p) for p in targets]

    def do():
        if count < len(loop):
            _free_flat_side(bm, loop, True, fans_only=True)     # flat area cut into triangles around the hole
        return build_held_curve(bm, loop, True, count, targets, straight=True)
    ok, _ = guarded(bm, do)
    if not ok:
        return held or "This hole's outline can't be changed with this number of sides. Its new faces would tear the mesh where it joins the rest."
    return None


# ---------------------------------------------------------------------------
# Strip
# ---------------------------------------------------------------------------

def resample_strip(faces, info, count, width, transform, anchors):
    """New points of both end curves, the pinned slots of an open strip and the new places of
    the straight sides' vertices: (error, newA, newB, pin, rails)."""
    closed, A, B = info["closed"], info["A"], info["B"]
    Apts, Bpts = [v.co.copy() for v in A], [v.co.copy() for v in B]
    region_verts = {v for f in faces for v in f.verts}
    if closed:
        frame = hole_frame(Apts + Bpts)
        if frame is not None:
            # a hole / round wall: same angles on both outlines, so the columns follow the axis
            newA, base = hole_points(frame, Apts, count, anchored_base(frame, Apts, anchors, count))
            newB, _ = hole_points(frame, Bpts, count, base)
            axis = frame[0]
            s = min(range(count), key=lambda i: ((newB[i] - newA[0]) - axis * (newB[i] - newA[0]).dot(axis)).length)
            newB = newB[s:] + newB[:s]
        else:
            ref = choose_ref_axis([Apts, Bpts])
            newA = keep_closed(Apts, count, ref)
            newB = keep_closed(Bpts, count, ref)
            t = sum(Bpts, Vector()) / len(Bpts) - sum(Apts, Vector()) / len(Apts)
            s = min(range(count), key=lambda i: (newB[i] - (newA[0] + t)).length)
            newB = newB[s:] + newB[:s]
    else:
        newA = keep_open(Apts, count)
        newB = keep_open(Bpts, count)
    pin = None
    if not closed:
        pin = pinned_plan([A, B], {e for f in faces for e in f.edges}, count)
        if pin:
            newA = pinned_points(A, *pin[0])
            newB = pinned_points(B, *pin[1])
    rails = []
    if transform is not None:
        newA = [transform(p) for p in newA]
        newB = [transform(p) for p in newB]
    elif abs(width - 1.0) > 1e-6:
        if closed:
            return "The width can't change on a closed ring. It only changes open strips, like a fillet between two faces.", \
                None, None, None, None
        if width < 1e-4:
            return "Use a width above 0. A width of 0 isn't available on strips.", None, None, None, None
        cA = chain_end_corner(A, region_verts)
        cB = chain_end_corner(B, region_verts)
        if cA is None or cB is None:
            return NO_CORNER_ERR, None, None, None, None
        newA = [cA + (p - cA) * width for p in newA]
        newB = [cB + (p - cB) * width for p in newB]
    if not closed and (transform is not None or abs(width - 1.0) > 1e-6):
        # the ends moved: the straight sides between them follow (same fractions along them)
        for side, b0, a0 in ((info["S1"], newB[0], newA[0]), (info["S2"], newA[-1], newB[-1])):
            if side and len(side) > 2:
                tot = sum((y.co - x.co).length for x, y in zip(side, side[1:])) or 1.0
                acc = 0.0
                for x, y in zip(side, side[1:-1]):
                    acc += (y.co - x.co).length
                    rails.append((y, b0.lerp(a0, acc / tot)))
    return None, newA, newB, pin, rails


def _nearest_on(pts, p):
    """The nearest point of a polyline."""
    best = None
    for a, b in zip(pts, pts[1:]):
        d = b - a
        t = max(0.0, min(1.0, (p - a).dot(d) / d.length_squared)) if d.length_squared > 0.0 else 0.0
        q = a + d * t
        if best is None or (q - p).length < (best - p).length:
            best = q
    return best


def bends_neighbours(faces, chain, new, closed):
    """True if a border cut again at `new` pulls the faces next to it out of their plane, by more
    than a plain arc of that turn does: the border is no plain arc there (a screw's star, a step),
    and its corners would be lost."""
    fset = set(faces)
    old = [v.co.copy() for v in chain]
    pts = list(new)
    if closed:
        old.append(old[0])
        pts.append(pts[0])
    length = sum((b - a).length for a, b in zip(old, old[1:]))
    dirs = [(b - a).normalized() for a, b in zip(old, old[1:]) if (b - a).length > 1e-5 * length]
    if not dirs:
        return False
    if closed:
        dirs.append(dirs[0])
    turns = [a.cross(b) for a, b in zip(dirs, dirs[1:])]
    axis = sum(turns, Vector())
    turn = abs(sum(math.copysign(a.angle(b, 0.0), t.dot(axis)) for a, b, t in zip(dirs, dirs[1:], turns)))
    step = turn / (2 * (len(pts) - 1))
    sagitta = length / turn * (1.0 - math.cos(min(math.pi, step))) if turn > 1e-6 else 0.0
    allowed = max(2.5 * sagitta, 0.002 * length)
    for v in chain:
        near = [f for f in v.link_faces if f not in fset]
        if near:
            move = _nearest_on(pts, v.co) - v.co
            if any(abs(move.dot(f.normal)) > allowed for f in near):
                return True
    return False


def strip_change(bm, faces, count, width=1.0, transform=None, first=None, trace=None, anchors=None):
    """A messy extruded strip rebuilt with `count` segments across (see strips.strip_rebuild
    for the arguments). Returns an error or None."""
    info, err = strip_check(faces, first)
    if err:
        return err
    closed, A, B = info["closed"], info["A"], info["B"]
    if closed and count < 3:
        return "A closed ring needs at least 3 segments."
    err, newA, newB, pin, rails = resample_strip(faces, info, count, width, transform, anchors)
    if err:
        return err
    if transform is None and abs(width - 1.0) < 1e-6 and any(
            bends_neighbours(faces, chain, new, closed) for chain, new in ((A, newA), (B, newB))):
        return ("This strip can't be rebuilt with this number of segments. "
                "The faces next to it would be pulled out of shape.")
    region_verts = {v for f in faces for v in f.verts}
    boundary = set(A) | set(B) | set(info["S1"] or []) | set(info["S2"] or [])
    interior = [v for v in region_verts if v not in boundary]
    fset = set(faces)
    for v in interior:
        if any(f not in fset for f in v.link_faces):
            return "Some geometry is attached inside the selection."
    samples = [(f.calc_center_median(), f.normal.copy()) for f in faces]
    mats = [f.material_index for f in faces]
    mat = max(set(mats), key=mats.count)
    smooth = sum(f.smooth for f in faces) * 2 >= len(faces)
    keep_edges = _curve_edges(bm, (A, B), closed)
    region_edges = {e for f in faces for e in f.edges}

    def do():
        _clear_strips(bm, faces, region_edges, keep_edges, interior)
        ends = []
        for ci, (chain, pts) in enumerate(((A, newA), (B, newB))):
            c = curve_points(bm, chain, closed, count, pts, slots=pin[ci][1] if pin else None, fans=True)
            if c is None:
                return False
            ends.append(c)
        for v, p in rails:
            if v.is_valid:
                v.co = p
        a, b = ends
        if trace is not None:
            trace.append((list(a), closed))       # the line the count is along (overlay)
        S1 = info["S1"][1:-1] if info["S1"] else []
        S2 = info["S2"][1:-1] if info["S2"] else []
        new_faces = strip_row(bm, a, b, count, closed, S1, S2, mat, smooth)
        # a free end (open border, e.g. a hole in a thin shell) got new vertices: drop the old ones
        old_free = [v for v in list(A) + list(B) if v.is_valid and not v.link_faces]
        if old_free:
            bmesh.ops.delete(bm, geom=old_free, context="VERTS")
        orient_new_faces(bm, new_faces, samples)
        bm.normal_update()
        for f in new_faces:
            f.select = True
        return True

    ok, _ = guarded(bm, do)
    if not ok:
        return STRIP_ERR
    return None


# ---------------------------------------------------------------------------
# Stacked strips
# ---------------------------------------------------------------------------

def read_stacked(bm, parts, count):
    """The curves of stacked strips, all the same way: {key: [chain, new points, slots]}."""
    curves = {}
    for _, info in parts:
        for c in (info["A"], info["B"]):
            k = frozenset(c)
            if k not in curves:
                curves[k] = [list(c), keep_open([v.co.copy() for v in c], count), None]
    keys = list(curves)
    ref = curves[keys[0]][0]
    chains = []
    for k in keys:
        c = curves[k][0]
        if (c[0].co - ref[0].co).length > (c[-1].co - ref[0].co).length:
            c = c[::-1]
            curves[k][0] = c
            curves[k][1] = curves[k][1][::-1]       # its new points turned with it
        chains.append(c)
    all_faces = [f for part, _ in parts for f in part]
    pin = pinned_plan(chains, {e for f in all_faces for e in f.edges}, count)
    if pin:
        for i, k in enumerate(keys):
            curves[k][1] = pinned_points(chains[i], *pin[i])
            curves[k][2] = pin[i][1]
    return curves


def stacked_change(bm, parts, count, trace=None):
    """Stacked strips rebuilt with `count` segments each, sharing the curves between them."""
    curves = read_stacked(bm, parts, count)
    all_faces = [f for part, _ in parts for f in part]
    fset = set(all_faces)
    region_verts = {v for f in all_faces for v in f.verts}
    edge_verts = set()
    for _, info in parts:
        edge_verts |= set(info["A"]) | set(info["B"]) | set(info["S1"] or []) | set(info["S2"] or [])
    interior = [v for v in region_verts if v not in edge_verts]
    for v in interior:
        if any(f not in fset for f in v.link_faces):
            return "Some geometry is attached inside the selection."
    curve_edges = _curve_edges(bm, [chain for chain, _, _ in curves.values()], False)
    region_edges = {e for f in all_faces for e in f.edges}
    looks = [(part, sum((f.normal * f.calc_area() for f in part), Vector()),
              max(set(f.material_index for f in part), key=[f.material_index for f in part].count),
              sum(f.smooth for f in part) * 2 >= len(part)) for part, _ in parts]

    def do():
        _clear_strips(bm, all_faces, region_edges, curve_edges, interior)
        # a curve no outside face holds (between two of the strips only) is rebuilt free: its
        # old inner vertices go, or their edges would stay loose
        free = set()
        for k, (chain, _, slots) in curves.items():
            inner = chain[1:-1]
            if (not slots and inner and not any(v.link_faces for v in chain) and
                    all(e in curve_edges for v in inner for e in v.link_edges)):
                bmesh.ops.delete(bm, geom=inner, context="VERTS")
                free.add(k)
        new_chain = {}
        for k, (chain, pts, slots) in curves.items():
            c = curve_points(bm, [chain[0], chain[-1]] if k in free else chain, False, count, pts, slots=slots)
            if c is None:
                return False
            new_chain[k] = (chain, c)

        def oriented(c):
            old, new = new_chain[frozenset(c)]
            return new if old[0] is c[0] else new[::-1]
        for (part, info), (_, ref_normal, mat, smooth) in zip(parts, looks):
            a, b = oriented(info["A"]), oriented(info["B"])
            if trace is not None:
                trace.append((list(a), False))
            S1 = info["S1"][1:-1] if info["S1"] else []
            S2 = info["S2"][1:-1] if info["S2"] else []
            new_faces = strip_row(bm, a, b, count, False, S1, S2, mat, smooth)
            bm.normal_update()
            if sum((f.normal * f.calc_area() for f in new_faces), Vector()).dot(ref_normal) < 0:
                bmesh.ops.reverse_faces(bm, faces=new_faces)
            for f in new_faces:
                f.select = True
        return True

    ok, _ = guarded(bm, do)
    if not ok:
        return "These stacked strips can't be rebuilt with this number of segments. Their new faces would tear the mesh where they join the rest."
    return None


# ---------------------------------------------------------------------------
# Edge chain between n-gons
# ---------------------------------------------------------------------------
# The chain read by read_chain (planar, the faces on each side one column of a
# straight extrusion of it): either the chain itself gets the new count, the faces on each side
# rebuilt up to their outer path, or (S) the extrusion between the two lines next to it is cut
# into new columns by copies of the chain. Both stitch a row against a fixed row with row_links.

CHAIN_ERR = "This line can't be rebuilt with this number of segments. Its new faces would tear the mesh where it joins the rest."
COLUMNS_ERR = "These columns can't be rebuilt with this number. Their new faces would tear the mesh where they join the rest."


def row_links(sa, sb, a_fewer, across=None):
    """Links between two rows of vertices along the same curve (sa, sb: their positions along
    it), monotone, from (0, 0) to the two last vertices. a_fewer: each inner vertex of A is
    linked to the nearest inner vertex of B; else each inner vertex of B (across: the indices
    to take, default all) to the nearest of A. Each link and the next one bound a face."""
    la, lb = len(sa), len(sb)
    links = [(0, 0)]
    if a_fewer:
        for i in range(1, la - 1):
            rng = range(max(links[-1][1], 1), lb - 1)
            k = min(rng, key=lambda q: abs(sb[q] - sa[i]), default=links[-1][1])
            links.append((i, max(k, links[-1][1])))
    else:
        for k in (range(1, lb - 1) if across is None else across):
            rng = range(max(links[-1][0], 1), la - 1)
            i = min(rng, key=lambda q: abs(sa[q] - sb[k]), default=links[-1][0])
            links.append((max(i, links[-1][0]), k))
    links.append((la - 1, lb - 1))
    return links


def _monotone(q):
    for i in range(1, len(q)):
        q[i] = max(q[i], q[i - 1])
    return q


def _clear_chain(bm, old_faces, chain):
    """The faces on both sides, the chain's inner vertices and its edges left without a face."""
    bmesh.ops.delete(bm, geom=old_faces, context="FACES_ONLY")
    inner = [v for v in chain[1:-1] if v.is_valid]
    if inner:
        bmesh.ops.delete(bm, geom=inner, context="VERTS")
    for a, b in zip(chain, chain[1:]):
        e = edge_between(a, b) if a.is_valid and b.is_valid else None
        if e is not None and not e.link_faces:
            bm.edges.remove(e)


def read_chain(bm):
    """The selected open edge chain (no face selected) if it lies in a plane and the faces on each
    side of it are one column of a straight extrusion of it (their other vertices project onto the
    chain along the plane's normal). Returns dict(chain, sides=[(faces, path, forward)...]) or None,
    faces in a fixed order. Was strips.chain_only_check, which raised StopIteration when the face
    it looked at first on a side was a triangle lying on the chain (set order: some runs only)."""
    if any(f.select for f in bm.faces):
        return None
    sel = [e for e in bm.edges if e.select]
    if len(sel) < 1:
        return None
    adj = {}
    for e in sel:
        for v in e.verts:
            adj.setdefault(v, []).append(e)
    ends = [v for v, es in adj.items() if len(es) == 1]
    if len(ends) != 2 or any(len(es) > 2 for es in adj.values()):
        return None
    chain, v, prev = [ends[0]], ends[0], None
    while True:
        nxt = [e for e in adj[v] if e is not prev]
        if not nxt:
            break
        prev = nxt[0]
        v = prev.other_vert(v)
        chain.append(v)
    if len(chain) != len(sel) + 1:
        return None
    pts = [v.co.copy() for v in chain]
    L = sum((b - a).length for a, b in zip(pts, pts[1:]))
    c0 = sum(pts, Vector()) / len(pts)
    nrm = Vector()
    for i in range(len(pts) - 2):
        n = (pts[i + 1] - pts[i]).cross(pts[i + 2] - pts[i + 1])
        if n.length > 1e-9:
            n = n.normalized()
            nrm += n if n.dot(nrm) >= 0 else -n
    if nrm.length < 1e-6:
        # straight chain (one edge...): the extrusion goes towards the faces on its sides
        t = (pts[-1] - pts[0]).normalized()
        cset0 = set(chain)
        others = [v.co for e in sel for f in e.link_faces for v in f.verts if v not in cset0]
        if not others:
            return None
        nrm = Vector()
        for p in others:
            dv = p - c0
            dv -= t * dv.dot(t)
            if dv.length > 1e-9:
                dv = dv.normalized()
                nrm += dv if dv.dot(nrm) >= 0 else -dv
        if nrm.length < 1e-6:
            return None
    nrm = nrm.normalized()
    if any(abs((p - c0).dot(nrm)) > 0.02 * L for p in pts):
        return None
    cset = set(chain)
    sides = {1: set(), -1: set()}
    for i in range(len(chain) - 1):
        e = next(x for x in adj[chain[i]] if x.other_vert(chain[i]) is chain[i + 1])
        if len(e.link_faces) != 2:
            return None
        for f in e.link_faces:
            lp = next(l for l in f.loops if l.edge is e)
            sides[1 if lp.vert is chain[i] else -1].add(f)
    if not sides[1] or not sides[-1] or sides[1] & sides[-1]:
        return None
    # faces that touch the chain at a vertex only (fans left by an earlier change): on the side
    # where their other vertices are
    ref = {}
    for sgn, faces in sides.items():
        # the first face with a vertex off the chain (a triangle can lie on a bent chain)
        v = next((v for f in ordered(faces) for v in f.verts if v not in cset), None)
        if v is None:
            return None
        ref[sgn] = 1 if (v.co - c0).dot(nrm) > 0 else -1
    for v in chain[1:-1]:
        for f in v.link_faces:
            if f in sides[1] or f in sides[-1]:
                continue
            others = [x for x in f.verts if x not in cset]
            if not others:
                return None
            o_s = 1 if (others[0].co - c0).dot(nrm) > 0 else -1
            sides[1 if ref[1] == o_s else -1].add(f)
    out = []
    for sgn, faces in sides.items():
        sgn_off = None
        for f in faces:
            for v in f.verts:
                if v in cset:
                    continue
                off = (v.co - c0).dot(nrm)
                pp = v.co - nrm * off
                _, d = _poly_param(pts, pp)
                if d > 0.5 * L or abs(off) < 1e-9:
                    return None
                s = 1 if off > 0 else -1
                if sgn_off is None:
                    sgn_off = s
                elif s != sgn_off:
                    return None
        # outer path of the column, from chain[0] to chain[-1]
        bedges = {e for f in faces for e in f.edges
                  if sum(1 for g in e.link_faces if g in faces) == 1 and not
                  (e.verts[0] in cset and e.verts[1] in cset)}
        path, v, used = [chain[0]], chain[0], set()
        for _ in range(len(bedges) + 1):
            nxt = [e for e in v.link_edges if e in bedges and e not in used]
            if len(nxt) != 1:
                break
            used.add(nxt[0])
            v = nxt[0].other_vert(v)
            path.append(v)
            if v is chain[-1]:
                break
        if path[-1] is not chain[-1] or len(used) != len(bedges):
            return None
        out.append((ordered(faces), path, sgn == 1))
    if set(out[0][0]) & set(out[1][0]):
        return None
    return dict(chain=chain, nrm=nrm, c0=c0, sides=out)


def resample_chain(info, count):
    """The chain's new points (its ends kept) and, for each side, its outer path with the
    position along the chain of each path vertex (monotone)."""
    chain, nrm, c0 = info["chain"], info["nrm"], info["c0"]
    pts = [v.co.copy() for v in chain]
    new_pts = keep_open(pts, count)
    plans = []
    for faces, path, forward in info["sides"]:
        s = [_poly_param(pts, v.co - nrm * (v.co - c0).dot(nrm))[0] for v in path]
        plans.append((path, _monotone(s), forward))
    u = [_poly_param(pts, p)[0] for p in new_pts]
    return new_pts, plans, u


def chain_change(bm, info, count):
    """The chain with `count` segments along its curve, the faces on each side rebuilt between
    the new chain and their outer path (n-gons). Returns (error, new chain); same result as
    strips.chain_only_rebuild."""
    chain = info["chain"]
    new_pts, plans, u = resample_chain(info, count)
    old_faces = [f for faces, _, _ in info["sides"] for f in faces]
    mat, smooth = old_faces[0].material_index, old_faces[0].smooth

    def do():
        _clear_chain(bm, old_faces, chain)
        N = [chain[0]] + [bm.verts.new(p) for p in new_pts[1:-1]] + [chain[-1]]
        L_c = u[-1] if u[-1] > 1e-12 else 1.0
        for path, s, forward in plans:
            # path vertices across from the chain (not the rails at its two ends); fewer new
            # vertices: each linked to the nearest path vertex, more: each path vertex across to
            # the nearest new one, so each old segment takes the new vertices in it
            cand = [k for k in range(1, len(path) - 1) if 1e-3 * L_c < s[k] < L_c * (1 - 1e-3)]
            links = row_links(u, s, count - 1 <= len(cand), cand)
            for (i0, k0), (i1, k1) in zip(links, links[1:]):
                vs = N[i0:i1 + 1] + path[k0:k1 + 1][::-1]
                # repeated vertices dropped (the chain's ends are on the path too)
                clean = []
                for v in vs:
                    if not clean or clean[-1] is not v:
                        clean.append(v)
                if len(clean) > 1 and clean[0] is clean[-1]:
                    clean.pop()
                if len(set(clean)) < 3:
                    continue
                if not forward:
                    clean = clean[::-1]
                try:
                    f = bm.faces.new(clean)
                except ValueError:
                    return False
                f.material_index, f.smooth = mat, smooth
        bm.normal_update()
        return N

    ok, N = guarded(bm, do)
    if not ok:
        return CHAIN_ERR, None
    return None, N


def read_columns(info):
    """The extrusion around the chain: the two lines next to it (rows, from chain[0]'s side to
    chain[-1]'s, sorted along the extrusion), the rail vertices on each side and the rows'
    offsets. (error, rows, rails, offsets)."""
    chain, nrm, c0 = info["chain"], info["nrm"], info["c0"]

    def off(v):
        return (v.co - c0).dot(nrm)

    def along(a, b):
        d = b.co - a.co
        return d.length > 1e-12 and abs(d.normalized().dot(nrm)) > 0.7
    rows, rails = [], ([], [])
    for faces, path, _ in info["sides"]:
        # path: chain[0] -> along the first rail -> across (the next line) -> back along the
        # other rail -> chain[-1]
        i0 = 0
        while i0 + 1 < len(path) and along(path[i0], path[i0 + 1]):
            i0 += 1
        i1 = len(path) - 1
        while i1 - 1 > i0 and along(path[i1 - 1], path[i1]):
            i1 -= 1
        if i0 == 0 or i1 == len(path) - 1:
            return ("The columns can't change. The line next to this chain doesn't go from one "
                    "side to the other."), None, None, None
        rails[0].extend(path[1:i0 + 1])
        rails[1].extend(path[i1:-1])
        rows.append(path[i0:i1 + 1])
    T = [sum(off(v) for v in r) / len(r) for r in rows]
    if T[0] * T[1] >= 0:
        return "The columns can't change. The chain isn't between its two neighbour lines.", None, None, None
    if T[0] > T[1]:
        rows, T = rows[::-1], T[::-1]
    return None, rows, rails, T


def _rail_end(bm, rv, t, snap, used, off):
    """The vertex of the rail rv (sorted along the extrusion) where a new line at offset t ends:
    a rail vertex on the line's plane (within snap, not used yet), else a new vertex on the rail
    edge it crosses. None if no edge crosses it."""
    near = min(rv[1:-1], key=lambda v: abs(off(v) - t), default=None)
    if near is not None and abs(off(near) - t) < snap and near not in used:
        return near
    k = next((k for k in range(len(rv) - 1) if off(rv[k]) < t < off(rv[k + 1])), None)
    if k is None:
        return None
    a, b = rv[k], rv[k + 1]
    e = edge_between(a, b)
    if e is None:
        return None
    fr = (t - off(a)) / (off(b) - off(a))
    p = a.co.lerp(b.co, fr)
    _, v = bmesh.utils.edge_split(e, a, fr)
    v.co = p
    rv.insert(k + 1, v)
    return v


def chain_columns_change(bm, info, count):
    """S on the chain: the extrusion between the two lines next to it (they never change) cut
    into `count` columns by copies of the chain, evenly spaced (the chain itself goes); the rails
    gain or lose the copies' end vertices, faces next to the fixed lines are n-gons where their
    vertices differ. Returns (error, the new line nearest the old chain); same result as
    strips.chain_only_columns."""
    if count < 1:
        return "Use 1 column or more.", None
    chain, nrm, c0 = info["chain"], info["nrm"], info["c0"]
    pts = [v.co.copy() for v in chain]
    L = sum((b - a).length for a, b in zip(pts, pts[1:])) or 1.0

    def off(v):
        return (v.co - c0).dot(nrm)

    def par(v):
        return _poly_param(pts, v.co - nrm * off(v))[0]
    err, rows, rails, T = read_columns(info)
    if err:
        return err, None
    t_new = [T[0] + (T[1] - T[0]) * k / count for k in range(1, count)]
    old_faces = [f for faces, _, _ in info["sides"] for f in faces]
    ref = [(f.calc_center_median(), f.normal.copy()) for f in old_faces]
    mat, smooth = old_faces[0].material_index, old_faces[0].smooth
    # a rail vertex is reused for a new line's end only when it lies on the line's plane (as
    # read_chain reads planes): a looser snap bent the line's end over to a far vertex (3
    # columns on the TopButton: 0.4 off), and the bent line was no chain any more for the next S
    snap = min(0.25 * abs(T[1] - T[0]) / count, 0.02 * L)

    def do():
        _clear_chain(bm, old_faces, chain)
        # each rail, sorted along the extrusion, from the first row's end to the second's
        R = []
        for side in (0, 1):
            ends = (rows[0][0], rows[1][0]) if side == 0 else (rows[0][-1], rows[1][-1])
            rv = [ends[0]] + sorted(set(rails[side]) | {chain[0] if side == 0 else chain[-1]},
                                    key=off) + [ends[1]]
            R.append(list(dict.fromkeys(rv)))
        used, line_ends = set(), []
        for t in t_new:
            pair = []
            for side in (0, 1):
                v = _rail_end(bm, R[side], t, snap, used, off)
                if v is None:
                    return False
                used.add(v)
                pair.append(v)
            line_ends.append(pair)
        # (where the surface bends a little, each copy is moved to go through its ends on the rails)
        way, lines = [_poly_param(pts, p)[0] / L for p in pts], []
        for t, (a, b) in zip(t_new, line_ends):
            da, db = a.co - pts[0] - nrm * t, b.co - pts[-1] - nrm * t
            lines.append([a] + [bm.verts.new(p + nrm * t + da.lerp(db, w)) for p, w in zip(pts[1:-1], way[1:-1])] + [b])
        all_rows = [rows[0]] + lines + [rows[1]]
        new_faces = []
        for A, B in zip(all_rows, all_rows[1:]):
            sa, sb = _monotone([par(v) for v in A]), _monotone([par(v) for v in B])
            ta, tb = off(A[0]), off(B[0])
            left = [v for v in R[0] if ta + 1e-9 < off(v) < tb - 1e-9 and v not in A and v not in B]
            ta, tb = off(A[-1]), off(B[-1])
            right = [v for v in R[1] if ta + 1e-9 < off(v) < tb - 1e-9 and v not in A and v not in B]
            links = row_links(sa, sb, len(A) <= len(B))
            for n_l, ((i0, k0), (i1, k1)) in enumerate(zip(links, links[1:])):
                vs = A[i0:i1 + 1]
                if n_l == len(links) - 2:
                    vs = vs + right
                vs = vs + B[k0:k1 + 1][::-1]
                if n_l == 0:
                    vs = vs + left[::-1]
                vs = list(dict.fromkeys(vs))
                if len(vs) < 3:
                    continue
                try:
                    f = bm.faces.new(vs)
                except ValueError:
                    return False
                f.material_index, f.smooth = mat, smooth
                new_faces.append(f)
        bm.normal_update()
        # each face turned like the old faces it shares an edge with (the nearest old face's
        # normal only for a face among new ones: one column spanning the whole extrusion took a
        # far side's normal and was built inside out)
        new = set(new_faces)
        flip = []
        for f in new_faces:
            agree = disagree = 0
            for lp in f.loops:
                if len(lp.edge.link_faces) != 2:
                    continue
                other = next(x for x in lp.edge.link_loops if x.face is not f)
                if other.face in new:
                    continue
                if other.vert is lp.vert:
                    disagree += 1
                else:
                    agree += 1
            if agree or disagree:
                if disagree > agree:
                    flip.append(f)
                continue
            c = f.calc_center_median()
            _, n = min(ref, key=lambda x: (x[0] - c).length)
            if f.normal.dot(n) < 0:
                flip.append(f)
        if flip:
            bmesh.ops.reverse_faces(bm, faces=flip)
        # the chain's ends, when no copy uses them and nothing else holds them, go
        for v in (chain[0], chain[-1]):
            if v.is_valid and v not in used and len(v.link_edges) == 2:
                bmesh.ops.dissolve_verts(bm, verts=[v])
        # the columns direction: the rail from one fixed line to the other, through the new lines
        info["rail"] = [rows[0][0]] + [pair[0] for pair in line_ends] + [rows[1][0]]
        if not lines:
            return []
        return min(lines, key=lambda ln: abs(off(ln[1 if len(ln) > 2 else 0])))

    ok, N = guarded(bm, do)
    if not ok:
        return COLUMNS_ERR, None
    return None, N
