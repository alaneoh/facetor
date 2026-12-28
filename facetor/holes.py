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

"""Holes: an edge loop in a flat or curved area, with or without a wall."""



import math
from collections import Counter

import bmesh
import bpy

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .core import _projected_circle, anchored_base, edge_between, extract_grid, hole_frame, hole_points, ordered, radial_scaler
from .grid import _free_flat_side, _resize_chain
from .safety import _restore, guarded
from .strips import selection_boundary, strip_rebuild


# ---------------------------------------------------------------------------
# Holes: a selected closed edge loop (in a flat face, or crossing a curved area)
# ---------------------------------------------------------------------------

def selected_loops(bm):
    edges = [e for e in bm.edges if e.select]
    adj = {}
    for e in edges:
        for v in e.verts:
            adj.setdefault(v, []).append(e)
    if not adj or any(len(l) != 2 for l in adj.values()):
        return None
    loops, seen = [], set()
    for v0 in adj:
        if v0 in seen:
            continue
        loop, prev, cur = [v0], None, v0
        seen.add(v0)
        while True:
            e = adj[cur][0] if adj[cur][0] is not prev else adj[cur][1]
            nxt = e.other_vert(cur)
            if nxt is v0:
                break
            loop.append(nxt)
            seen.add(nxt)
            prev, cur = e, nxt
        loops.append(loop)
    return loops


def hole_wall(bm, loop, frame):
    """Faces of the hole's wall: connected faces next to the outline lying on the same cylinder."""
    axis, c, r, u, w = frame
    tol = r * 0.01

    def on_cyl(v):
        d = v.co - c
        return abs((d - axis * d.dot(axis)).length - r) < tol

    def of_wall(f):
        # (the faces that close the hole have their vertices on it too; a vertex in the middle of a
        # straight edge, where a line of the faces around ends, isn't a side of the hole)
        if abs(f.normal.dot(axis)) > 0.7:
            return False
        return all(on_cyl(l.vert) or l.calc_angle() > math.radians(179.5) for l in f.loops)
    lset = set(loop)
    start = set()
    for i, v in enumerate(loop):
        e = edge_between(v, loop[(i + 1) % len(loop)])
        if e:
            for f in e.link_faces:
                if of_wall(f) and any(x not in lset for x in f.verts):
                    start.add(f)
    wall, stack = set(start), list(start)
    while stack:
        f = stack.pop()
        for e in f.edges:
            for g in e.link_faces:
                if g not in wall and of_wall(g):
                    wall.add(g)
                    stack.append(g)
    return ordered(wall)


def tube_loop(bm, loop, frame=None):
    """True if the closed loop runs around a tube rather than a hole's rim: the faces on both
    sides of each of its edges lie on the loop's cylinder."""
    edges = [edge_between(v, loop[(i + 1) % len(loop)]) for i, v in enumerate(loop)]
    if all(e is not None and len(e.link_faces) == 2 and all(len(f.verts) == 4 for f in e.link_faces)
           and e.link_faces[0].normal.angle(e.link_faces[1].normal, 0.0) < 0.87 for e in edges):
        # quads on both sides and no crease along the loop (a hole's rim is a sharp edge): a ring
        # around a smooth tube, bent or not (a torus)
        return True
    if frame is None:
        frame = hole_frame([v.co.copy() for v in loop])
        if frame is None:
            return False
    axis, c, r, _, _ = frame

    def on_cyl(v):
        d = v.co - c
        return abs((d - axis * d.dot(axis)).length - r) < r * 0.01
    for i, v in enumerate(loop):
        e = edge_between(v, loop[(i + 1) % len(loop)])
        if e is None or len(e.link_faces) != 2 or \
                not all(abs(f.normal.dot(axis)) < 0.7 and all(on_cyl(x) for x in f.verts) for f in e.link_faces):
            return False        # (the flat face that closes a hole has its vertices on it too)
    return True


def _smaller_inside(around, own, frame, width):
    """(vertices of the faces around a round wall nearer its axis than the wall, like the bore under
    the step of a counterbore, error when that width takes the wall onto them)."""
    axis, c, r, _, _ = frame

    def far(v):
        d = v.co - c
        return (d - axis * d.dot(axis)).length
    inner = {v for f in around for v in f.verts if v not in own and far(v) < 0.999 * r}
    least = max(map(far, inner), default=0.0)
    if width < 1.0 and r * width < 1.02 * least:
        return inner, ("This width makes the wall reach the smaller one inside it. The smallest width here is %.2f."
                       % min(1.0, math.ceil(102 * least / r) / 100))
    return inner, None


def _hole_width(bm, loops, wall, frame, width):
    """(point -> point scaling the hole's radius, None) or (None, error). The new outline slides
    onto the faces around it; it must stay inside the first ring of vertices around the hole."""
    if width < 1e-4:
        return None, "Use a width above 0. A hole can't be merged."
    axis, c, r, _, _ = frame
    inside = {v for loop in loops for v in loop} | {v for f in wall for v in f.verts}
    wset = set(wall)
    around = ordered({f for loop in loops for v in loop for f in v.link_faces if f not in wset})

    def flat(p):
        d = p - c
        return d - axis * d.dot(axis)

    def seg_dist(a, b):
        # distance from the axis to the edge a-b, seen along the axis
        a, b = flat(a), flat(b)
        ab = b - a
        t = 0.0 if ab.length < 1e-12 else max(0.0, min(1.0, -a.dot(ab) / ab.dot(ab)))
        return (a + ab * t).length
    # the faces around go outward, or inward like the step of a counterbore, down to its bore
    inner, err = _smaller_inside(around, inside, frame, width)
    if err:
        return None, err
    inside |= inner
    out = [seg_dist(l.vert.co, l.link_loop_next.vert.co) for f in around for l in f.loops
           if l.vert not in inside and l.link_loop_next.vert not in inside]
    out += [flat(v.co).length for f in around for v in f.verts if v not in inside]
    if width > 1.0 and out and r * width > 0.98 * min(out):
        return None, ("This width makes the hole reach the edges around it. The most here is %.2f."
                      % max(1.0, 0.98 * min(out) / r))
    vmap, coords, polys = {}, [], []
    for f in around:
        poly = []
        for v in f.verts:
            if v not in vmap:
                vmap[v] = len(coords)
                coords.append(v.co.copy())
            poly.append(vmap[v])
        polys.append(poly)
    bvh = BVHTree.FromPolygons(coords, polys) if polys else None
    return radial_scaler(frame, width, bvh), None


def hole_rebuild(bm, loop, count, width=1.0):
    if count < 3:
        return "A hole needs at least 3 sides."
    pts = [v.co.copy() for v in loop]
    frame = hole_frame(pts)
    if frame is None:
        return "This loop can't be read as a hole. It isn't round seen from any direction."
    if tube_loop(bm, loop, frame):
        return "Select the tube's faces. This edge loop goes around a tube, not a hole."
    wall = hole_wall(bm, loop, frame)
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
    # the rim's vertices where lines of the faces around end (a plate's corner lines): the new
    # vertices are turned onto them when they can be, so the faces around stay convex
    wall_edges = {e for f in wall for e in f.edges}
    lset = set(loop)
    anchors = [v.co.copy() for v in loop
               if any(e not in wall_edges and e.other_vert(v) not in lset for e in v.link_edges)]
    held = None
    if count < len(anchors) < len(loop):
        held = ("%d lines of the faces around end on this hole's rim: it needs %d sides at least."
                % (len(anchors), len(anchors)))
    if wall:
        err = strip_rebuild(bm, wall, count, transform=scale, first=loop, anchors=anchors)
        return held if err and held and err.startswith("This strip is joined") else err
    targets = hole_points(frame, pts, count, anchored_base(frame, pts, anchors, count))[0]
    if scale is not None:
        targets = [scale(p) for p in targets]

    def do():
        if count < len(loop):
            _free_flat_side(bm, loop, True, fans_only=True)     # flat area cut into triangles around the hole
        chain = _resize_chain(bm, loop, True, count, targets)
        if len(chain) != count:
            return False
        # the new rim goes straight from one new vertex to the next (old vertices held by lines
        # of the faces around left on it: a 3-side hole came out with 5)
        if any(edge_between(chain[i], chain[(i + 1) % count]) is None for i in range(count)):
            return False
        for v, p in zip(chain, targets):
            v.co = p
        for v in chain:
            v.select = True
        return True
    ok, _ = guarded(bm, do)
    if not ok:
        return held or "This hole's outline is joined to the mesh in a way that can't be changed safely."
    return None


# ---------------------------------------------------------------------------
# Width on a cylinder's wall (a hole's wall, a pin's side) selected as faces: its radius
# ---------------------------------------------------------------------------

def wall_frame(faces, spread=1.25):
    """(axis, centre, radius, u, w) if the faces all lie on one cylinder and go most of the way
    around it (more than 210 degrees: a hole or a pin, not a fillet), else None. spread: how far
    a vertex may be from the axis, in facet distances (1.25: prisms of 5+ sides; the overlay
    takes 2.05 to draw the guide on a hole recut with 3 or 4 sides)."""
    if len(faces) < 3:
        return None
    M = np.zeros((3, 3))
    for f in faces:
        n = np.array(tuple(f.normal))
        M += f.calc_area() * np.outer(n, n)
    tr = np.trace(M)
    if tr < 1e-20:
        return None
    vals, vecs = np.linalg.eigh(M)
    if vals[0] > 0.002 * tr:
        return None             # the normals don't all lie in one plane
    axis = Vector(tuple(vecs[:, 0])).normalized()
    u0 = axis.orthogonal().normalized()
    w0 = axis.cross(u0)
    angles = sorted(math.atan2(f.normal.dot(w0), f.normal.dot(u0)) for f in faces)
    gaps = [b - a for a, b in zip(angles, angles[1:])] + [angles[0] + 2 * math.pi - angles[-1]]
    if max(gaps) > math.radians(150):
        return None
    pts = [v.co.copy() for v in ordered({v for f in faces for v in f.verts})]
    fit = _projected_circle(pts, axis)
    if fit is None:
        return None
    c0, r0, _, u, w = fit
    # a prism (a few sides) as well as a fine cylinder: every face's plane at the same distance
    # from the axis (least squares on the planes: centre and that distance)
    rows, rhs = [], []
    for f in faces:
        n = f.normal - axis * f.normal.dot(axis)
        if n.length < 0.5:
            return None
        n.normalize()
        if n.dot(f.calc_center_median() - c0) < 0:
            n = -n
        rows.append((n.dot(u), n.dot(w), 1.0))
        rhs.append(n.dot(f.verts[0].co - c0))
    (cu, cw, rho), *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    if rho <= 1e-9 * r0:
        return None
    c = c0 + u * cu + w * cw
    for (nu, nw, _), b in zip(rows, rhs):
        if abs(b - nu * cu - nw * cw - rho) > 0.01 * rho:
            return None
    r = 0.0
    for p in pts:
        d = p - c
        rr = (d - axis * d.dot(axis)).length
        if rr < 0.99 * rho or rr > spread * rho:
            return None
        r = max(r, rr)
    return axis, c, r, u, w


def _simple_polygon(pts, normal):
    """True if the polygon (3D points on a plane) doesn't cross itself."""
    u = normal.orthogonal().normalized()
    w = normal.cross(u)
    P = [(p.dot(u), p.dot(w)) for p in pts]
    n = len(P)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c, d = P[j], P[(j + 1) % n]
            if cross(a, b, c) * cross(a, b, d) < 0 and cross(c, d, a) * cross(c, d, b) < 0:
                return False
    return True


_HELD = "held"      # the border would leave the faces around it: out of this wall's range


def _wall_targets(faces, frame, width):
    """({vertex: new position}, None) or (None, error): the wall's radius `width` times, its
    border slid on the faces around it (along the axis on their plane, or along the edge where
    two of them meet). The error is _HELD when only the amount is wrong."""
    axis, c, r, _, _ = frame
    fset = set(faces)

    def perp(d):
        return d - axis * d.dot(axis)
    new = {}
    for v in ordered({v for f in faces for v in f.verts}):
        d = v.co - c
        h = d.dot(axis)
        q = c + axis * h + perp(d) * width
        planes = []
        for f in v.link_faces:
            if f in fset or f.normal.length < 0.5:
                continue
            n = f.normal.normalized()
            if not any(abs(n.dot(m)) > 0.999 for m in planes):
                planes.append(n)
        if not planes:
            new[v] = q
            continue
        if len(planes) == 1:
            n = planes[0]
            na = n.dot(axis)
            if abs(na) < 0.1:
                return None, ("Select the whole round wall. This one goes on in faces that "
                              "aren't selected, or meets a flat side along its axis.")
            new[v] = q + axis * (n.dot(v.co - q) / na)
            continue
        n1, n2 = min(((a, b) for i, a in enumerate(planes) for b in planes[i + 1:]),
                     key=lambda ab: abs(ab[0].dot(ab[1])))
        L = n1.cross(n2).normalized()
        # along that edge to the wall's facet moved `width` times as far from the axis (a
        # faceted wall: its facets stay flat); on a corner of the wall, between its facets
        ts = []
        for f in v.link_faces:
            if f in fset:
                nw = perp(f.normal)
                if nw.length > 0.5 and abs(nw.normalized().dot(L)) > 0.05:
                    nw.normalize()
                    ts.append((width - 1.0) * nw.dot(v.co - c) / nw.dot(L))
        if not ts:
            return None, _HELD
        new[v] = v.co + L * (sum(ts) / len(ts))
    # the faces around keep their shape: the wall must not cross their other edges
    for g in ordered({g for v in new for g in v.link_faces}):
        pts = [new.get(x, x.co) for x in g.verts]
        nrm = Vector()
        for a, b in zip(pts, pts[1:] + pts[:1]):
            nrm += a.cross(b)
        if nrm.length < 1e-12 or nrm.normalized().dot(g.normal) < 0.9 or \
                not _simple_polygon(pts, g.normal):
            return None, _HELD
    return new, None


def wall_radius(bm, faces, frame, width, recut=True):
    """Scales the wall's radius `width` times around its axis: None, or an error (nothing
    changed). Out of the sliding range the hole is cut again (`recut`: the faces are then new
    ones); if it can't be, the error gives the widths this wall can take."""
    if width < 1e-4:
        return "Use a width above 0. A wall's radius can't be 0."
    wall = set(faces)
    own = {v for f in faces for v in f.verts}
    err = _smaller_inside({f for v in own for f in v.link_faces if f not in wall}, own, frame, width)[1]
    if err:
        return err
    new, err = _wall_targets(faces, frame, width)
    if err == _HELD and recut:
        snap = bm.copy()
        try:
            if wall_recut(bm, faces, frame, width) is None:
                return None
            _restore(bm, snap)
        finally:
            snap.free()
        faces = [f for f in bm.faces if f.select]
        frame = wall_frame(faces) or frame
    if err == _HELD:
        # the furthest width that works on this side of 1 (bisection)
        good, bad = 1.0, width
        for _ in range(14):
            mid = 0.5 * (good + bad)
            if _wall_targets(faces, frame, mid)[1] is None:
                good = mid
            else:
                bad = mid
        side = "smallest" if width < 1.0 else "largest"
        good = math.ceil(good * 100 - 1e-6) / 100 if width < 1.0 else math.floor(good * 100 + 1e-6) / 100
        return "The faces around this wall hold its border. The %s width here is %.2f." % (side, good)
    if err:
        return err
    for v, p in new.items():
        v.co = p
    return None


# ---------------------------------------------------------------------------
# Out of the sliding range: the hole is closed again (the faces around it joined back) and cut
# anew with the same cutter at the new radius (exact boolean)
# ---------------------------------------------------------------------------

def _cutter_sides(faces, frame):
    """(sides, angle of the first cutter vertex) of the prism that cut the wall, or None."""
    axis, _, _, u, w = frame
    angs = []
    for f in faces:
        n = f.normal
        if n.dot(f.calc_center_median() - frame[1]) < 0:
            n = -n                  # a hole's wall faces the axis: the cutter's facet faces out
        angs.append(math.atan2(n.dot(w), n.dot(u)))
    angs.sort()
    clusters = []
    for a in angs:
        if clusters and a - clusters[-1][-1] < math.radians(0.5):
            clusters[-1].append(a)
        else:
            clusters.append([a])
    if len(clusters) > 1 and clusters[0][0] + 2 * math.pi - clusters[-1][-1] < math.radians(0.5):
        clusters[0] = [a - 2 * math.pi for a in clusters.pop()] + clusters[0]
    facets = sorted(sum(cl) / len(cl) for cl in clusters)
    if len(facets) < 3:
        return None
    gaps = [b - a for a, b in zip(facets, facets[1:])] + [facets[0] + 2 * math.pi - facets[-1]]
    sides = round(2 * math.pi / min(gaps))
    if sides < 3 or sides > 512:
        return None
    step = 2 * math.pi / sides
    # every facet a whole number of steps from the others
    if any(abs(g / step - round(g / step)) > 0.1 for g in gaps):
        return None
    s = sum(math.sin(a / step * 2 * math.pi) for a in facets)
    c = sum(math.cos(a / step * 2 * math.pi) for a in facets)
    phase = math.atan2(s, c) / (2 * math.pi) * step
    return sides, phase


def _edge(a, b):
    for e in a.link_edges:
        if e.other_vert(a) is b:
            return e
    return None


def _heal(bm, faces):
    """Deletes the wall and joins the faces around it back (each facet split by the hole made
    whole again). None, or an error (the mesh is then left half done: restore it)."""
    fset = set(faces)
    rim = [v for v in ordered({v for f in faces for v in f.verts})
           if any(g not in fset for g in v.link_faces)]
    if not rim:
        return "This wall has no border."
    around = ordered({g for v in rim for g in v.link_faces if g not in fset})
    span = max((v.co - rim[0].co).length for v in rim) or 1.0
    planes = []             # (normal, offset)
    plane_of = {}
    for g in around:
        n = g.normal.normalized()
        d = n.dot(g.verts[0].co)
        for i, (m, e) in enumerate(planes):
            if n.dot(m) > 0.9999 and abs(d - e) < 1e-4 * span:
                plane_of[g] = i
                break
        else:
            plane_of[g] = len(planes)
            planes.append((n, d))
    lines = {}
    for v in rim:
        ps = frozenset(plane_of[g] for g in v.link_faces if g not in fset)
        if len(ps) == 2:
            lines.setdefault(ps, []).append(v)
        elif len(ps) > 2:
            return "The hole meets a corner of the faces around it."
    if any(len(vs) != 2 for vs in lines.values()):
        return "The hole's border doesn't cross the edges around it cleanly."
    bmesh.ops.delete(bm, geom=list(faces), context="FACES")
    # each pair on an edge line joined by an edge along it (shared by the facets on both sides)
    links = {}
    for ps, (a, b) in lines.items():
        e = _edge(a, b) or bm.edges.new((a, b))
        for p in ps:
            links.setdefault(p, []).append(e)
    JOIN = "The faces around the hole can't be joined back."
    by_plane = {}
    for g in around:
        if g.is_valid:
            by_plane.setdefault(plane_of[g], []).append(g)
    for p, group in sorted(by_plane.items(), key=lambda kv: kv[0]):
        gset = set(group)
        adj = {}
        border = set()
        for g in group:
            for e in g.edges:
                if len(e.link_faces) == 1:
                    border.add(e)
        for e in list(border) + [e for e in links.get(p, []) if e not in border]:
            for v in e.verts:
                adj.setdefault(v, []).append(e)
        if not adj:
            if len(group) > 1:
                bmesh.ops.dissolve_faces(bm, faces=group)
            continue
        if any(len(es) != 2 for es in adj.values()):
            return JOIN
        seen = set()
        fills = []
        for v0 in ordered(adj):
            if v0 in seen:
                continue
            cyc, prev, cur = [v0], None, v0
            seen.add(v0)
            while True:
                e = adj[cur][0] if adj[cur][0] is not prev else adj[cur][1]
                nxt = e.other_vert(cur)
                if nxt is v0:
                    break
                if nxt in seen:
                    return JOIN
                cyc.append(nxt)
                seen.add(nxt)
                prev, cur = e, nxt
            if len(cyc) < 3:
                return JOIN
            # the fill runs against the facet on the other side of its edges
            for i in range(len(cyc)):
                e = _edge(cyc[i], cyc[(i + 1) % len(cyc)])
                lp = next((l for l in e.link_loops if l.face in gset), None)
                if lp is not None:
                    if lp.vert is cyc[i]:
                        cyc.reverse()
                    break
            try:
                fills.append(bm.faces.new(cyc))
            except ValueError:
                return JOIN
        res = bmesh.ops.dissolve_faces(bm, faces=fills + [g for g in group if g.is_valid])
        if not res.get("region"):
            return JOIN
    # the points left on the edges the hole crossed (straight there now)
    for a, b in lines.values():
        for v in (a, b):
            if v.is_valid and len(v.link_edges) == 2:
                d1, d2 = (e.other_vert(v).co - v.co for e in v.link_edges)
                if d1.length > 1e-9 and d2.length > 1e-9 and \
                        d1.normalized().dot(d2.normalized()) < -0.9999:
                    bmesh.ops.dissolve_verts(bm, verts=[v])
    return None


def recut_ok(faces, frame):
    """The cutter's side count if the wall can be cut again with another count (a hole cut by
    a regular prism, no CAD triangle fans around it), else None."""
    cut = _cutter_sides(faces, frame)
    if cut is None:
        return None
    fset = set(faces)
    if any(len(g.verts) == 3 for f in faces for v in f.verts for g in v.link_faces if g not in fset):
        return None
    return cut[0]


def cut_sides(faces, frame):
    """recut_ok, except on a wall that is a plain part of a circle: it is changed as an arc, and its
    count is the arc's own, not the one of the full circle."""
    sides = recut_ok(faces, frame)
    if sides is None:
        return None
    g, err = extract_grid(list(faces))
    return sides if err or any(g.cyclic) else None


def _edges_away(bm, axis, c, reach, lo, hi):
    """The edges away from a hole (further than `reach` from its axis, or past its two ends), as
    pairs of places, and how many times each is there."""
    at = {}
    for v in bm.verts:
        d = v.co - c
        h = d.dot(axis)
        at[v] = d - axis * h, -1 if h < lo else 1 if h > hi else 0
    out = Counter()
    for e in bm.edges:
        (p, hp), (q, hq) = (at[v] for v in e.verts)
        if not (hp and hp == hq):
            d = q - p
            t = max(0.0, min(1.0, -p.dot(d) / d.length_squared)) if d.length_squared > 0.0 else 0.0
            if (p + d * t).length <= reach:
                continue        # over the hole: cut with it
        out[frozenset(tuple(v.co) for v in e.verts)] += 1
    return out


def flat_rims(faces):
    """True if each border of the wall is cut in one flat face or several in the same plane."""
    fset = set(faces)
    loops = selection_boundary(faces)
    if not loops or len(loops) != 2:
        return False
    for loop in loops:
        n = None
        for a, b in zip(loop, loop[1:] + loop[:1]):
            for f in edge_between(a, b).link_faces:
                if f in fset:
                    continue
                n = n or f.normal
                if n.dot(f.normal) < 0.99999:
                    return False
    return True


def wall_recut(bm, faces, frame, width, sides=None):
    """The wall cut again at `width` times its radius, with `sides` sides (its own count if
    None): None, or an error (the mesh is then left changed: restore it)."""
    axis, c = frame[:2]
    if sum((f.calc_center_median() - c).dot(f.normal) * f.calc_area() for f in faces) > 0:
        # the outside of a part: nothing to cut there (a tube's outer wall would go through its bore)
        return "This wall isn't a hole's. It can't be cut again."
    cut = _cutter_sides(faces, frame)
    if cut is None:
        return "This hole can't be cut again. It wasn't cut by a regular prism."
    own, phase = cut
    sides = sides or own
    a0 = phase + math.pi / sides        # one facet keeps the direction of an old one
    axis, c, r, u, w = frame
    hs = [(v.co - c).dot(axis) for f in faces for v in f.verts]
    h0, h1 = min(hs) - 2 * r * max(width, 1.0), max(hs) + 2 * r * max(width, 1.0)
    err = _heal(bm, faces)
    if err:
        return err
    R = r * width
    past = r * (0.25 + 2 * abs(width - 1.0))
    away = (axis, c, 1.01 * max(r, R), min(hs) - past, max(hs) + past)
    before = _edges_away(bm, *away)
    me_a = bpy.data.meshes.new("_facetor_a")
    me_b = bpy.data.meshes.new("_facetor_b")
    # the boolean gives every face the first material when the mesh has no slots of its own: kept in a layer
    mats = bm.faces.layers.int.new("_facetor_mat")
    for f in bm.faces:
        f[mats] = f.material_index
    bm.to_mesh(me_a)
    cb = bmesh.new()
    ring = []
    for h in (h0, h1):
        ring.append([cb.verts.new(c + axis * h + (u * math.cos(a0 + k * 2 * math.pi / sides) +
                                                  w * math.sin(a0 + k * 2 * math.pi / sides)) * R)
                     for k in range(sides)])
    for k in range(sides):
        cb.faces.new((ring[0][k], ring[0][(k + 1) % sides], ring[1][(k + 1) % sides], ring[1][k]))
    cb.faces.new(list(reversed(ring[0])))
    cb.faces.new(ring[1])
    bmesh.ops.recalc_face_normals(cb, faces=list(cb.faces))
    cb.to_mesh(me_b)
    cb.free()
    oa = bpy.data.objects.new("_facetor_a", me_a)
    ob = bpy.data.objects.new("_facetor_b", me_b)
    scene = bpy.context.scene
    scene.collection.objects.link(oa)
    scene.collection.objects.link(ob)
    result = None
    try:
        mod = oa.modifiers.new("cut", "BOOLEAN")
        mod.object, mod.operation, mod.solver = ob, "DIFFERENCE", "EXACT"
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        result = bpy.data.meshes.new_from_object(oa.evaluated_get(dg), depsgraph=dg)
        mode = set(bm.select_mode)
        bm.clear()
        bm.from_mesh(result)
        bm.select_mode = mode       # from_mesh clears it (the header's mode then shows nothing)
        mats = bm.faces.layers.int.get("_facetor_mat")
        if mats:
            for f in bm.faces:
                f.material_index = f[mats]
            bm.faces.layers.int.remove(mats)
    finally:
        bpy.data.objects.remove(oa)
        bpy.data.objects.remove(ob)
        for m in (me_a, me_b, result):
            if m is not None:
                bpy.data.meshes.remove(m)
    if _edges_away(bm, *away) != before:
        # an exact boolean solves the whole mesh: faces that cross or an open edge elsewhere
        # (engraved letters) were redone too
        return "This hole can't be cut again. The rest of the mesh would change."
    # the new wall selected
    # (on a cutter's facet: its plane at the apothem, its vertices inside the circle)
    tol = 0.01 * R
    apo = R * math.cos(math.pi / sides)
    lo, hi = min(hs) - 2 * R, max(hs) + 2 * R
    for f in bm.faces:
        n = f.normal - axis * f.normal.dot(axis)
        ok = abs(f.normal.dot(axis)) < 0.1 and abs(abs(n.normalized().dot(f.verts[0].co - c)) - apo) < tol
        for v in f.verts if ok else ():
            d = v.co - c
            h = d.dot(axis)
            if (d - axis * h).length > R + tol or not lo < h < hi:
                ok = False
                break
        f.select_set(ok)
    if not any(f.select for f in bm.faces):
        return "The hole couldn't be cut again."
    return None
