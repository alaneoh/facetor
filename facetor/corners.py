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

"""Fillet networks: fillets (quad strips) joined by corners where three of them meet (a box
bevelled on all its edges). The fillets change like grids, each corner is rebuilt with the same
pattern as Blender's Bevel (three quad sectors around a pole, plus a centre triangle for an odd
count), laid on the old corner's surface."""

import collections
import math

import bmesh
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from .memo import cached
from .core import (_face_components, auto_direction, bevel_corner, edge_between, extract_grid,
                   flat_regions, grid_profiles, ordered, profile_exponent, quad_components)
from .engine_grid import grid_build, grid_plan
from .grid import _corner_ok


def has_bevel_poles(faces):
    """Inner vertices where three quads meet (the middle of a corner of Blender's Bevel)."""
    S = set(faces)
    return any(len(v.link_edges) == 3 and len(v.link_faces) == 3 and
               all(g in S and len(g.verts) == 4 for g in v.link_faces) for f in S for v in f.verts)


def _looks_like_network(S):
    """A pole (inner vertex of 3 quads, or of 5 or more: where that many fillets meet), or a
    triangle or a polygon closed in by selected faces."""
    for f in S:
        if len(f.verts) == 3 and all(g in S for e in f.edges for g in e.link_faces):
            return 1
        for v in f.verts:
            if len(v.link_edges) == 3 and len(v.link_faces) == 3 and \
                    all(g in S and len(g.verts) == 4 for g in v.link_faces):
                return 1
    for f in S:
        if len(f.verts) >= 5 and all(g in S and len(g.verts) == 4 for e in f.edges for g in e.link_faces
                                     if g is not f):
            return 2
        for v in f.verts:
            k = len(v.link_edges)
            if k >= 5 and len(v.link_faces) == k and all(g in S and len(g.verts) == 4 for g in v.link_faces):
                return 2
    # corners of four fillets only (every vertex of 4 quads, no pole): a border vertex with
    # three selected faces or more (a fillet's end, the corner, the next fillet's end)
    for f in S:
        for v in f.verts:
            lf = v.link_faces
            if len(lf) >= 4 and sum(1 for g in lf if g in S) >= 3 and any(g not in S for g in lf):
                return 3
    return 0


@cached
def network_first(faces):
    """The faces are a fillet network (bevel_network finds it whole): it goes before the
    revolution and grid modes, which take parts of it otherwise: a cube chamfered on all its
    edges is 4-fold symmetric (a part of revolution), its 1-segment fillets are each a clean
    grid (Problem1.blend); corners of four fillets have no pole (a bevelled octahedron).
    Returns the network (to reuse) or None."""
    net, err = bevel_network(faces)
    return net if net and not err else None



@cached
def network_without_flats(faces):
    """A whole bevelled box selected, its flat faces with it: (network, flat faces) when the
    selection less its large flat regions is a fillet network (the flats stay as they are),
    else None. Without this the closed box was a part of revolution (a cylinder)."""
    S = set(faces)
    if len(S) < 8:
        return None
    regions = flat_regions(S)
    if len(regions) < 3:
        return None
    areas = sorted(a for a, _ in regions)
    med = areas[len(areas) // 2]
    big = sorted((r for r in regions if r[0] > 2.0 * med), key=lambda r: -r[0])
    if not big:
        return None
    best = None
    flats = []
    for _, reg in big[:12]:          # a box has 6, more are fillet faces
        flats += reg
        if len(flats) >= len(S):
            break
        rest = S.difference(flats)
        net = network_first([f for f in faces if f in rest])
        if net:
            best = (net, list(flats))
    return best


def bevel_network(faces):
    """(network, None), (None, error message) when it looks like one that can't be done, or
    (None, None) when the faces aren't a fillet network."""
    S = set(faces)
    sq = _square_network(S) if S else None
    if sq:
        return sq, None
    kind = _looks_like_network(S) if S else 0
    if not kind:
        return None, None
    if kind == 3:
        # no pole: only a network of one count whose corners are all Bevel's 4-way (or more)
        # pattern, anything else is left to the other modes
        if any(len(f.verts) != 4 for f in S):
            return None, None
        net, err = _bevel_network(S, faces)
        if err or not net or len(net["counts"]) != 1 or \
                any(len(c["points"]) < 4 for c in net["corners"]):
            return None, None
        net["four"] = True
        return net, None
    if any(len(f.verts) > 4 for f in S):
        kind = 2       # n-gons (corners of fillets with different counts...): only if it all fits
    net, err = _bevel_network(S, faces)
    if err and kind == 2:
        return None, None      # only poles of 5+ quads / closed polygons: maybe something else
    return net, err


def _bevel_network(S, faces):
    """bevel_network() once the faces look like a network."""
    if any(len(f.verts) > 4 for f in S) and not any(len(f.verts) == 4 for f in S):
        return None, None
    border = [e for f in S for e in f.edges if sum(1 for g in e.link_faces if g in S) == 1]
    if not border:
        return None, None
    border_verts = {v for f in S for v in f.verts if any(g not in S for g in v.link_faces)}

    # rungs: face columns that cross the selection from one border edge to another (the
    # fillets' profiles); the faces no rung goes through are the corners
    rung_faces, lengths = set(), set()
    for e in ordered(set(border)):
        f = next(g for g in e.link_faces if g in S)
        cur, col = e, []
        while f is not None and len(f.verts) == 4 and f not in col:
            col.append(f)
            lp = next((l for l in f.loops if l.edge is cur), None)
            if lp is None:
                break
            cur = lp.link_loop_next.link_loop_next.edge
            nxt = [g for g in cur.link_faces if g is not f and g in S]
            if not nxt:
                rung_faces.update(col)
                lengths.add(len(col))
                break
            f = nxt[0] if len(nxt) == 1 else None
    corners = S - rung_faces
    if not corners or not rung_faces:
        return None, None
    if any(len(f.verts) > 4 for f in rung_faces):
        return None, None

    border_set = set(border)
    # fillets: their profiles go from one border edge to another (each may have its own count)
    strips, counts = [], []
    for comp in _face_components(ordered(rung_faces)):
        g, err = extract_grid(comp)
        if err:
            return None, err
        d, d_key = None, None
        for dd in (0, 1):
            profs = grid_profiles(g, dd)
            if g.cyclic[dd]:
                continue
            if len({len(p) for p in profs}) == 1 and len(profs[0]) - 1 in lengths and                     all(p[0] in border_verts and p[-1] in border_verts for p in profs):
                # both directions may fit (a 1-segment chamfer is one quad, all four vertices on
                # the border): the profiles are the ones whose ends meet corners, not the border
                key = sum(1 for p in (profs[0], profs[-1]) for a, b in zip(p, p[1:])
                          if edge_between(a, b) in border_set)
                if d is None or key < d_key:
                    d, d_key = dd, key
        if d is None:
            return None, "Couldn't find the profile of one of the fillets."
        strips.append((g, d))
        counts.append(len(grid_profiles(g, d)[0]) - 1)
    tally = collections.Counter(counts)
    n = max(tally, key=lambda c: (tally[c], c))
    equal = len(tally) == 1

    # corners: two or more corner points on the border, no border edge (every fillet around it is
    # selected); when the fillets have one count, Blender's pattern for that count
    m = n // 2
    corner_data = []
    for comp in _face_components(ordered(corners)):
        if any(e in border_set for f in comp for e in f.edges):
            return None, ("Select every fillet around the corners too. "
                          "A corner joins a fillet that isn't selected.")
        pts = {v for f in comp for v in f.verts if v in border_verts}
        k = len(pts)
        if k < 2:
            return None, "This corner can't be rebuilt. It isn't made like Blender's Bevel."
        if equal and k >= 3 and len(comp) != k * m * m + (k * m + 1 if n % 2 else 0):
            return None, "This corner can't be rebuilt. It isn't made like Blender's Bevel."
        pts = ordered(pts)
        corner_data.append({"faces": comp, "points": [v.co.copy() for v in pts], "pverts": pts,
                            "material": comp[0].material_index, "smooth": comp[0].smooth})
    return {"strips": strips, "corners": corner_data, "count": n, "counts": sorted(tally)}, None


def _coons(bottom, top, left, right):
    """Grid of points (i along bottom/top, j along left/right) from its four sides:
    bottom[i] = P(i, 0), top[i] = P(i, m), left[j] = P(0, j), right[j] = P(m, j)."""
    mi, mj = len(bottom) - 1, len(left) - 1
    P = [[None] * (mj + 1) for _ in range(mi + 1)]
    for i in range(mi + 1):
        u = i / mi if mi else 0.0
        for j in range(mj + 1):
            v = j / mj if mj else 0.0
            P[i][j] = ((1 - v) * bottom[i] + v * top[i] + (1 - u) * left[j] + u * right[j]
                       - ((1 - u) * (1 - v) * bottom[0] + u * (1 - v) * bottom[mi]
                          + (1 - u) * v * top[0] + u * v * top[mi]))
    return P


def _fit_sphere(pts):
    """(centre, radius, relative error) of the sphere through pts (least squares), or None."""
    if len(pts) < 4:
        return None
    A = np.array([[2 * p.x, 2 * p.y, 2 * p.z, 1.0] for p in pts])
    b = np.array([p.dot(p) for p in pts])
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except Exception:
        return None
    c = Vector(sol[:3])
    r2 = sol[3] + c.dot(c)
    if r2 <= 0:
        return None
    r = r2 ** 0.5
    err = max(abs((p - c).length - r) for p in pts) / r
    return c, r, err


def _fill_corner(bm, arcs, n, project, material, smooth, centre=None):
    """Fill the corner closed by k arcs of n segments each (A: P0->P1, B: P1->P2, ...,
    the last back to P0, lists of BMVerts) with Blender's Bevel pattern (k sectors of quads
    around a centre vertex, plus a centre k-gon for an odd count). Two arcs (a corner between
    two points): strips between them, triangles at both ends. Returns the new faces."""
    new_faces = []
    k = len(arcs)

    def vert(co):
        return bm.verts.new(project(co))

    def face(vs):
        if len(set(vs)) < 3:
            return
        f = bm.faces.new(vs)
        f.material_index = material
        f.smooth = smooth
        new_faces.append(f)

    if k == 2:
        A, B = arcs[0], arcs[1][::-1]
        mids = [project(a.co.lerp(b.co, 0.5)) for a, b in zip(A, B)]
        M = [A[0]] + [bm.verts.new(p) for p in mids[1:-1]] + [A[-1]]
        for i in range(n):
            face([A[i], A[i + 1], M[i + 1], M[i]])
            face([M[i], M[i + 1], B[i + 1], B[i]])
        return new_faces
    if n == 1:
        face([a[0] for a in arcs])
        return new_faces
    m = n // 2
    if centre is None:
        bpts = [v.co for a in arcs for v in a]
        centre = project(sum(bpts, Vector()) / len(bpts))
    cv = None

    def spoke(a_vert, b_co, b_vert=None):
        """a_vert -> point b in m segments (new vertices in between, b_vert at the end)."""
        out = [a_vert]
        for j in range(1, m):
            out.append(vert(a_vert.co.lerp(b_co, j / m)))
        out.append(b_vert)
        return out

    if n % 2 == 0:
        cv = bm.verts.new(centre)
        spokes = [spoke(a[m], centre, cv) for a in arcs]
        for s in range(k):
            X, Y = arcs[s], arcs[(s + 1) % k]
            sx, sy = spokes[s], spokes[(s + 1) % k]
            bottom = [v.co for v in X[m:]]               # X[m] .. corner
            right = [v.co for v in Y[:m + 1]]             # corner .. Y[m]
            left = [v.co for v in sx]                     # X[m] .. centre
            top = [v.co for v in reversed(sy)]            # centre .. Y[m]
            P = _coons(bottom, top, left, right)
            G = [[None] * (m + 1) for _ in range(m + 1)]
            for i in range(m + 1):
                G[i][0] = X[m + i]
                G[i][m] = sy[m - i]
            for j in range(m + 1):
                G[0][j] = sx[j]
                G[m][j] = Y[j]
            for i in range(1, m):
                for j in range(1, m):
                    G[i][j] = vert(P[i][j])
            for i in range(m):
                for j in range(m):
                    face([G[i][j], G[i + 1][j], G[i + 1][j + 1], G[i][j + 1]])
        return new_faces

    # odd: a centre triangle, one vertex towards each corner point
    tri = []
    for s in range(k):
        q = arcs[s][-1]                                   # corner point between arc s and s+1
        tri.append(bm.verts.new(project(centre.lerp(q.co, 1.0 / n))))
    # spokes from the ends of each arc's middle segment to the triangle
    s_start, s_end = [], []
    for s in range(k):
        X = arcs[s]
        s_start.append(spoke(X[m], tri[s - 1].co, tri[s - 1]))     # towards the previous corner's tri vertex
        s_end.append(spoke(X[m + 1], tri[s].co, tri[s]))
    for s in range(k):
        X, Y = arcs[s], arcs[(s + 1) % k]
        sx, sy = s_end[s], s_start[(s + 1) % k]
        bottom = [v.co for v in X[m + 1:]]
        right = [v.co for v in Y[:m + 1]]
        left = [v.co for v in sx]
        top = [v.co for v in reversed(sy)]
        P = _coons(bottom, top, left, right)
        G = [[None] * (m + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            G[i][0] = X[m + 1 + i]
            G[i][m] = sy[m - i]
        for j in range(m + 1):
            G[0][j] = sx[j]
            G[m][j] = Y[j]
        for i in range(1, m):
            for j in range(1, m):
                G[i][j] = vert(P[i][j])
        for i in range(m):
            for j in range(m):
                face([G[i][j], G[i + 1][j], G[i + 1][j + 1], G[i][j + 1]])
        # the strip along the middle segment of arc s
        a, b = s_start[s], s_end[s]
        for j in range(m):
            face([a[j], b[j], b[j + 1], a[j + 1]])
    face(tri)
    return new_faces


def _superellipsoid_frame(apex, points):
    """3-way corner: (origin, inverse axis matrix, axes) of the frame where its surface is
    t0^q + t1^q + t2^q = 1, the corner points on the axes; None if it can't be found."""
    if apex is None or len(points) != 3:
        return None
    o = (sum(points, Vector()) - apex) / 2      # the sharp point's opposite: apex - sum of the widths
    axes = [p - o for p in points]
    m = Matrix([[a[i] for a in axes] for i in range(3)])
    if abs(m.determinant()) < 1e-12 * max(a.length for a in axes) ** 3:
        return None
    return o, m.inverted(), axes


# Round shape 0 on a fillet network (below this, as core.profile_exponent): a concave square
# profile brings each corner to the inner point of its fillets, the corner has no surface left
# and the fillets' steps are welded together (like Blender's Bevel)
SQUARE_IN = 0.001


class _AsSquare:
    """The operator seen with Round shape 0: Keep on a network squared inward keeps it square
    (a smooth resampling of the steps would round them off, and the corners couldn't weld)."""

    def __init__(self, op):
        self._op = op

    shape = "ROUND"
    profile_shape = 0.0

    def __getattr__(self, name):
        return getattr(self._op, name)


def network_rebuild(bm, net, count, op, ctx_profile):
    """Change every fillet of the network to `count` segments and rebuild its corners.
    Returns an error message or None. Run it inside guarded()."""
    err = square_split(bm, net)
    if err:
        return err
    if net.get("square") and op.shape == "KEEP":
        op = _AsSquare(op)
    keep = op.shape == "KEEP" and abs(getattr(op, "width", 1.0) - 1.0) < 1e-6
    if keep and count > 1 and net.get("counts") == [1]:
        # chamfers (one straight segment): Keep rounds the fillets like Blender's Bevel (no curve
        # to keep, plan_grid), the corners go round with them, not flat on their old triangle
        # (chamfer_box.blend: the corners stood out of the fillets)
        keep = False
    # Round with a profile other than a circle: 3-way corners laid on the superellipsoid of
    # that profile (like Blender's Bevel), around the corner's sharp point
    q = None
    if op.shape == "ROUND" and abs(getattr(op, "profile_shape", 0.5) - 0.5) > 1e-4:
        # same exponent as the fillets' quarter super-ellipse (core.round_profile)
        q = profile_exponent(op.profile_shape)
    if q is not None or keep:
        # each corner's sharp point (Keep: the new corner is cast on the old one from there)
        target, err = _network_targets(net)
        for c in net["corners"]:
            c["apex"] = None if err else next(
                (target[v] for v in list(c.get("verts") or ()) + [v for f in c["faces"] for v in f.verts]
                 if v in target), None)
    # old corner surfaces (Keep: the new corners are laid on them)
    for c in net["corners"]:
        verts = ordered({v for f in c["faces"] for v in f.verts})
        if not c["faces"]:
            # a corner squared inward: no surface left (Keep is the square profile again)
            c["bvh"], c["sphere"] = None, None
            continue
        idx = {v: i for i, v in enumerate(verts)}
        c["bvh"] = BVHTree.FromPolygons([v.co.copy() for v in verts],
                                        [[idx[v] for v in f.verts] for f in c["faces"]])
        # a round corner (Blender's Bevel, equal widths): its sphere, smoother than its old facets
        c["sphere"] = _fit_sphere([v.co.copy() for v in verts])
    size = max((p - q).length for c in net["corners"] for p in c["points"] for q in c["points"]) or 1.0
    S = {f for g, _ in net["strips"] for f in g.fset} | {f for c in net["corners"] for f in c["faces"]}
    outside = {g for f in S for e in f.edges for g in e.link_faces if g not in S}
    bmesh.ops.delete(bm, geom=list({f for c in net["corners"] for f in c["faces"]}), context="FACES")

    plans = []
    for g, d in net["strips"]:
        err, plan = grid_plan(bm, g, d, count, op, ctx_profile)
        if err:
            return err
        plans.append(plan)
    for plan in plans:
        grid_build(bm, plan)
    net["plans"] = plans             # the fillets' new profiles (overlay)

    ends = []
    for plan in plans:
        profs = plan["new_profs"]
        for p in (profs[0], profs[-1]):
            ends.append(list(p))

    tol = 1e-4 * size
    out_faces = []
    square_in = q is not None and op.profile_shape < SQUARE_IN
    welds, tris = {}, []
    for c in net["corners"]:
        pts = c["points"]

        def which(v, pv=c["pverts"]):
            # the corner points stay the same vertices (they may move with a width change)
            for i, q in enumerate(pv):
                if q.is_valid and q is v:
                    return i
            return next((i for i, p in enumerate(pts) if (v.co - p).length < tol), None)
        arcs = {}
        for p in ends:
            a, b = which(p[0]), which(p[-1])
            if a is None or b is None or a == b:
                continue
            arcs[(a, b)] = p
            arcs[(b, a)] = list(reversed(p))
        k = len(pts)
        if k == 3:
            try:
                ring = [arcs[(0, 1)], arcs[(1, 2)], arcs[(2, 0)]]
            except KeyError:
                return "Couldn't find the three fillets around a corner."
        elif k == 2:
            # two fillets end on the same two points: both arcs, from point 0 and back
            two = [p for p in ends if {which(p[0]), which(p[-1])} == {0, 1}]
            if len(two) != 2:
                return "Couldn't find the two fillets around a corner."
            ring = [two[0] if which(two[0][0]) == 0 else list(reversed(two[0])),
                    two[1] if which(two[1][0]) == 1 else list(reversed(two[1]))]
        else:
            # the arcs around the corner in order, from point 0 back to it
            ring, cur, prev = [], 0, None
            for _ in range(k):
                nxt = sorted(b for (a, b) in arcs if a == cur and b != prev)
                if not nxt or (prev is not None and len(nxt) != 1):
                    return "Couldn't find the fillets around a corner."
                ring.append(arcs[(cur, nxt[0])])
                prev, cur = cur, nxt[0]
            if cur != 0:
                return "Couldn't find the fillets around a corner."
        if any(len(x) != count + 1 for x in ring):
            return "The fillets around a corner didn't get the same number of segments."
        if square_in and k == 3 and c.get("apex") is not None:
            # the fillets' end profiles go through the corner's inner point (even count) or cut
            # it with their middle segment (odd): their halves lie on the same three lines,
            # welded below; odd, the three middle segments leave a triangle, filled
            welds.update((v, None) for x in ring for v in x)
            if count % 2:
                m = count // 2
                tris.append(([x[m].co.copy() for x in ring], c["apex"], c["material"], c["smooth"]))
            continue
        A = ring[0]
        frame = _superellipsoid_frame(c.get("apex"), [x[0].co for x in ring])             if q is not None and k == 3 else None
        centre = None
        if frame:
            # very concave shapes: the surface hugs the corner's inner point, a projection on it
            # would put every inner vertex there; the corner follows the patch of the fillets'
            # ends instead (blended in, no jump), its centre on the surface's diagonal
            concave = min(max((op.profile_shape - 0.02) / 0.1, 0.0), 1.0)

            def project(co, frame=frame, concave=concave):
                o, inv, axes = frame
                t = [max(x, 0.0) for x in inv @ (co - o)]
                m = max(t)
                if m < 1e-12:
                    return co
                # (t / m: no overflow with the near-square exponents of shape 0 and 1)
                sc = 1.0 / (m * sum((x / m) ** q for x in t) ** (1.0 / q))
                on = o + sum((a * (x * sc) for a, x in zip(axes, t)), Vector())
                return on if concave >= 1.0 else co.lerp(on, concave)
            if concave < 1.0:
                o_, _, axes_ = frame
                centre = o_ + sum(axes_, Vector()) * 3.0 ** (-1.0 / q)
        elif keep and not (c["sphere"] and c["sphere"][2] < 0.01):
            bvh = c["bvh"]
            # 3-way corner: cast from the centre of the corner (the point opposite its sharp
            # point), the nearest point slid towards the old corner's edges on squarish profiles
            f3 = _superellipsoid_frame(c.get("apex"), [x[0].co for x in ring]) if k == 3 else None
            origin = f3[0] if f3 else None

            def project(co, bvh=bvh, origin=origin):
                if origin is not None:
                    d = co - origin
                    if d.length > 1e-12:
                        hit = bvh.ray_cast(origin, d.normalized())
                        if hit and hit[0] is not None:
                            return hit[0]
                hit = bvh.find_nearest(co)
                return hit[0] if hit and hit[0] is not None else co
        else:
            sph = c["sphere"] if keep else _fit_sphere([v.co for a in ring for v in a])

            def project(co, sph=sph):
                if sph and sph[2] < 0.02:
                    cen, r, _ = sph
                    d = co - cen
                    return cen + d.normalized() * r if d.length > 1e-12 else co
                return co
        new = _fill_corner(bm, ring, count, project, c["material"], c["smooth"], centre)
        # same winding as the fillet next to it
        e = edge_between(A[0], A[1])
        nb = next((f for f in e.link_faces if f not in new), None) if e else None
        mine = next((f for f in e.link_faces if f in new), None) if e else None
        if nb and mine:
            def runs(f):
                for l in f.loops:
                    if l.edge is e:
                        return l.vert
            if runs(nb) is runs(mine):
                for f in new:
                    f.normal_flip()
        out_faces += new
    seeds = out_faces
    if welds:
        bmesh.ops.remove_doubles(bm, verts=list(welds), dist=1e-5 * size)
        kept = [v for v in welds if v.is_valid]
        for pts3, apex, material, smooth in tris:
            vs = [min(kept, key=lambda v, p=p: (v.co - p).length) for p in pts3]
            if len(set(vs)) < 3 or edge_between(vs[0], vs[1]) is None:
                return "Couldn't close a corner of the square profile."
            f = bm.faces.new(vs)
            f.material_index, f.smooth = material, smooth
            f.normal_update()
            if f.normal.dot(apex - f.calc_center_median()) < 0:
                f.normal_flip()
        out_faces = [f for v in welds if v.is_valid for f in v.link_faces]
    if square_in:
        # square inward: the corners collapsed onto the fillets' inner points, the halves of the
        # fillets' end profiles meeting there lie on the same lines: welded, flat leftovers gone
        verts = list({v for f in out_faces for v in f.verts} | {v for p in ends for v in p if v.is_valid})
        bmesh.ops.remove_doubles(bm, verts=verts, dist=1e-5 * size)
        # what is left of the corners has no area (on the lines of the steps): the steps of the
        # fillets meet on their own edges now
        flat = [f for f in out_faces if f.is_valid and f.calc_area() < 1e-8 * size * size]
        bmesh.ops.delete(bm, geom=flat, context="FACES")
        bmesh.ops.dissolve_degenerate(bm, dist=1e-6 * size, edges=list(bm.edges))
        loose = {e for v in verts if v.is_valid for e in v.link_edges if not e.link_faces}
        if loose:
            bmesh.ops.delete(bm, geom=list(loose), context="EDGES")
        seeds = [f for v in verts if v.is_valid for f in v.link_faces if f not in outside]
    # the whole new network selected (the faces joined to the new corners, up to the faces
    # around it), so Alt+B can go on with it
    for f in bm.faces:
        f.select = False
    region, stack = set(seeds), list(seeds)
    while stack:
        f = stack.pop()
        for e in f.edges:
            for g in e.link_faces:
                if g not in region and g not in outside:
                    region.add(g)
                    stack.append(g)
    for f in region:
        f.select_set(True)
    return None


def _network_targets(net):
    """Where each vertex of the network goes at width 0: a fillet's profile to its sharp corner,
    a corner (with the ends of the fillets around it) to its point. (targets, error)."""
    target = {}
    edge_line = {}     # end profile vertex -> (point, direction) of its fillet's sharp edge
    for g, d in net["strips"]:
        profs = grid_profiles(g, d)
        rails_cyclic = g.cyclic[1 - d]
        cs = []
        for k, p in enumerate(profs):
            c = bevel_corner(profs, k, g.fset, rails_cyclic)
            if not _corner_ok(c, p):
                return None, "Couldn't find the corner of a fillet from the faces next to it."
            cs.append(c)
            for v in p:
                target[v] = c
        if len(cs) > 1 and not rails_cyclic:
            for k, k2 in ((0, 1), (len(cs) - 1, len(cs) - 2)):
                for v in profs[k]:
                    edge_line[v] = (cs[k], cs[k] - cs[k2])
    points = []
    for c in net["corners"]:
        # (a corner squared inward: the fillets' end profiles around it, and its triangle)
        verts = ordered(set(c.get("verts") or ()) | {v for f in c["faces"] for v in f.verts})
        known = [target[v] for v in verts if v in target]
        if not known:
            return None, "Couldn't find where a corner merges."
        p = _lines_meet([edge_line[v] for v in verts if v in edge_line])
        if p is None:
            p = sum(known, Vector()) / len(known)
        for v in verts:
            target[v] = p
        points.append(p)
    return target, None


def _lines_meet(lines):
    """Point nearest to the sharp edge lines of the fillets around a corner (least squares),
    or None if they don't cross (fewer than 2 directions, or all parallel)."""
    uniq = {}
    for a, d in lines:
        if d.length > 1e-12:
            d = d.normalized()
            uniq[(a.freeze(), d.freeze())] = (a, d)
    if len(uniq) < 2:
        return None
    m, b = Matrix(((0, 0, 0), (0, 0, 0), (0, 0, 0))), Vector()
    for a, d in uniq.values():
        q = Matrix([[(i == j) - d[i] * d[j] for j in range(3)] for i in range(3)])
        m += q
        b += q @ a
    if abs(m.determinant()) < 1e-6:
        return None
    return m.inverted() @ b


def network_scale(net, width, bm=None):
    """Width of the whole network scaled: each vertex moves towards (or away from) where it
    would merge, so the fillets and the corners stay round and the flat faces between them
    grow or shrink at their corners. Run it inside guarded() (a network squared inward is cut
    into its fillets first)."""
    err = square_split(bm, net)
    if err:
        return err
    target, err = _network_targets(net)
    if err:
        return err
    for v, p in target.items():
        v.co = p + (v.co - p) * width
    return None


def network_collapse(bm, net):
    """Width 0: every fillet merged into its sharp edge and every corner into its point.
    Returns (error message or None, merged points)."""
    err = square_split(bm, net)
    if err:
        return err, None
    target, err = _network_targets(net)
    if err:
        return err + " It can't be merged.", None
    points = list(target.values())
    verts = ordered(target)     # (before they move onto each other)
    for v, p in target.items():
        v.co = p
    size = max(((p - points[0]).length for p in points), default=1.0) or 1.0
    bmesh.ops.remove_doubles(bm, verts=verts, dist=1e-6 * size)
    return None, sorted({p.freeze() for p in target.values()}, key=tuple)


def _profile_shape_fit(pts, c):
    """Shape (Blender's Bevel scale) of the profile pts (a -> b, corner c): the super-ellipse
    x^q + y^q = 1 through its vertices, in the frame of the inner point o = a + b - c (x along
    o -> a, y along o -> b), q fitted, shape = 4^(-1/q). None if it can't be read."""
    a, b = pts[0], pts[-1]
    o = a + b - c
    u, v = a - o, b - o
    uu, uv, vv = u.dot(u), u.dot(v), v.dot(v)
    det = uu * vv - uv * uv
    if abs(det) < 1e-12 * max(uu, vv) ** 2:
        return None
    q_pts = []
    for p in pts[1:-1]:
        d = p - o
        du, dv = d.dot(u), d.dot(v)
        x, y = (du * vv - dv * uv) / det, (dv * uu - du * uv) / det
        if x < -0.05 or y < -0.05 or x > 1.05 or y > 1.05:
            return None                    # not a profile bulging towards c
        q_pts.append((min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)))
    if not q_pts:
        return None

    def err(lq):
        q = math.exp(lq)
        return sum((x ** q + y ** q - 1.0) ** 2 for x, y in q_pts)
    lo, hi = math.log(1.0 / 400.0), math.log(400.0)
    grid = [lo + (hi - lo) * i / 120 for i in range(121)]
    best = min(range(121), key=lambda i: err(grid[i]))
    l0, l1 = grid[max(best - 1, 0)], grid[min(best + 1, 120)]
    for _ in range(40):                    # ternary search around the best grid point
        m0, m1 = l0 + (l1 - l0) / 3, l1 - (l1 - l0) / 3
        if err(m0) < err(m1):
            l1 = m1
        else:
            l0 = m0
    q = math.exp((l0 + l1) / 2)
    return 4.0 ** (-1.0 / q)


def measure_shape(faces):
    """Round shape of the fillets among faces, on the scale of Shape (Blender's Bevel: 0.25
    straight, 0.5 circle, 1 square), so P / Round start from the part's own shape; None if
    there is no fillet to measure. Median of a few profiles of each fillet."""
    faces = list(faces)
    try:
        net, _ = bevel_network(faces)
    except Exception:
        net = None
    if net and net.get("square"):
        return 0.0                         # squared inward: P / Round start from the square
    pairs = list(net["strips"]) if net else []
    if not pairs:
        for comp in quad_components([f for f in faces if len(f.verts) == 4]):
            g, err = extract_grid(comp)
            if not err:
                pairs.append((g, auto_direction(g)))
    vals = []
    for g, d in pairs:
        profs = grid_profiles(g, d)
        if not profs:
            continue
        rails_cyclic = g.cyclic[1 - d]
        for k in sorted({0, len(profs) // 2, len(profs) - 1}):
            p = profs[k]
            if len(p) < 3 or p[0] is p[-1]:
                continue
            c = bevel_corner(profs, k, g.fset, rails_cyclic)
            if not _corner_ok(c, p):
                continue
            pts = [v.co for v in p]
            chord = (pts[-1] - pts[0]).length
            bend = max(((x - pts[0]).cross(pts[-1] - pts[0]).length / chord for x in pts), default=0)
            if bend < 0.02 * chord:
                continue                  # straight: a line along the fillet, not its profile
            f = _profile_shape_fit(pts, c)
            if f is not None:
                vals.append(f)
    if not vals:
        return None
    vals.sort()
    return round(min(max(vals[len(vals) // 2], 0.0), 1.0), 2)


def square_in_corners(faces):
    """Number of corners where fillets with a square inward profile (shape 0) meet: a vertex of
    six selected faces lying in only three planes' directions (the steps of three fillets welded
    on their inner point). Such a part isn't a fillet network any more (no corner faces)."""
    S = set(faces)
    n = 0
    for v in {v for f in faces for v in f.verts}:
        lf = v.link_faces
        if len(v.link_edges) != 6 or len(lf) != 6 or any(f not in S for f in lf):
            continue
        dirs = []
        for f in lf:
            if not any(abs(f.normal.dot(d)) > 0.999 for d in dirs):
                dirs.append(f.normal.copy())
        # three planes well apart (the side faces of a cylinder next to a triangulated cap are
        # three directions too, two of them a few degrees apart)
        n += len(dirs) == 3 and all(abs(a.dot(b)) < 0.87 for i, a in enumerate(dirs) for b in dirs[i + 1:])
    return n


# ---------------------------------------------------------------------------
# A network squared inward (Round shape 0) changed again: its corners have no faces left (even
# count: the steps of the three fillets welded on one vertex; odd: one triangle). Each corner
# is cut along its three seams (the halves of the fillets' end profiles welded together, from
# the corner to the flat faces), which gives the fillets back as grids, then rebuilt as usual.
# ---------------------------------------------------------------------------

def _fan(v):
    """Faces around v in order and the edges between them (edges[i] between faces[i] and
    faces[i + 1]), or None if v isn't inside a consistently wound surface."""
    if not v.link_loops:
        return None
    l0 = v.link_loops[0]
    faces, edges, l = [], [], l0
    for _ in range(len(v.link_loops)):
        faces.append(l.face)
        edges.append(l.edge)
        r = l.link_loop_radial_next
        if r is l or r.vert is v:
            return None
        l = r.link_loop_next
    if l is not l0:
        return None
    return faces, edges


def _straight_to_border(v, e, S, stop, limit):
    """Edges from v along e, going straight on, up to a vertex on the selection border:
    (edges, border vertex), or (None, None) if the line turns, branches, meets another corner
    (stop) or runs longer than limit."""
    chain, cur = [e], v
    while True:
        w = e.other_vert(cur)
        if any(f not in S for f in w.link_faces):
            return chain, w
        if w in stop or len(chain) >= limit:
            return None, None
        d = w.co - cur.co
        if d.length < 1e-12:
            return None, None
        d = d.normalized()
        nxt = []
        for x in w.link_edges:
            if x is e:
                continue
            dx = x.other_vert(w).co - w.co
            if dx.length > 1e-12 and dx.normalized().dot(d) > 0.999:
                nxt.append(x)
        if len(nxt) != 1:
            return None, None
        cur, e = w, nxt[0]
        chain.append(e)


def _convex(e):
    """The edge folds outwards (its two faces' normals point away from each other)."""
    f1, f2 = e.link_faces[0], e.link_faces[1]
    return (f2.calc_center_median() - f1.calc_center_median()).dot(f1.normal) < 0


def _square_network(S):
    """A fillet network squared inward (shape 0), or None: every corner is a vertex of six quads
    of the selection lying in three planes (even count) or a triangle whose vertices have five
    faces (odd count), its three seams run straight to the selection border, all as long."""
    S = set(S)
    if any(len(f.verts) not in (3, 4) for f in S):
        return None
    centres = []
    for v in ordered({v for f in S for v in f.verts}):
        lf = v.link_faces
        if len(v.link_edges) != 6 or len(lf) != 6 or any(f not in S or len(f.verts) != 4 for f in lf):
            continue
        dirs = []
        for f in lf:
            if not any(abs(f.normal.dot(d)) > 0.999 for d in dirs):
                dirs.append(f.normal.copy())
        if len(dirs) == 3:
            centres.append(v)
    tris = []
    for f in ordered({f for f in S if len(f.verts) == 3}):
        if all(len(v.link_edges) == 5 and len(v.link_faces) == 5 and
               all(g in S and (g is f or len(g.verts) == 4) for g in v.link_faces) for v in f.verts):
            tris.append(f)
        else:
            return None                    # triangles of something else
    if not centres and not tris:
        return None
    if centres and tris:
        return None                        # one count for the whole network: even or odd
    stop = set(centres) | {v for t in tris for v in t.verts}
    limit = len(S)
    corners = []
    for v in centres:
        fan = _fan(v)
        if fan is None:
            return None
        faces, edges = fan
        best = None
        for pick in (edges[0::2], edges[1::2]):
            walks = [_straight_to_border(v, e, S, stop, limit) for e in pick]
            if any(w[0] is None for w in walks) or len({len(w[0]) for w in walks}) != 1:
                continue
            # (both sets reach the border: fillets as short as half their profile; the seams
            # fold outwards on a convex corner)
            key = (len(walks[0][0]), -sum(_convex(e) for e in pick))
            if best is None or key < best[0]:
                best = (key, walks)
        if best is None:
            return None
        corners.append((None, best[1]))
    for t in tris:
        walks = []
        for v in t.verts:
            fan = _fan(v)
            if fan is None:
                return None
            faces, edges = fan
            i = faces.index(t)
            # tri | middle face | wall | (seam) | wall | middle face | tri
            walks.append(_straight_to_border(v, edges[(i + 2) % 5], S, stop, limit))
        if any(w[0] is None for w in walks) or len({len(w[0]) for w in walks}) != 1:
            return None
        corners.append((t, walks))
    m = {len(w[0]) for _, walks in corners for w in walks}
    if len(m) != 1:
        return None
    n = 2 * m.pop() + (1 if tris else 0)
    return {"square": True, "count": n, "counts": [n], "strips": [], "corners": [],
            "_faces": ordered(S), "_tris": tris,
            "_seams": [e for _, walks in corners for chain, _ in walks for e in chain],
            "_points": [[w[1] for w in walks] for _, walks in corners],
            "_corner_tris": [t for t, _ in corners]}


def square_split(bm, net):
    """A network squared inward (from _square_network) cut along its seams (and around its
    triangles) into its fillets: fills in net's strips and corners as bevel_network does.
    Returns an error message or None; nothing to do for other networks. Inside guarded()."""
    if not net.get("square") or net.get("split"):
        return None
    net["split"] = True
    S = set(net["_faces"])
    tris = set(net["_tris"])
    cut = set(net["_seams"]) | {e for t in tris for e in t.edges}
    bmesh.ops.split_edges(bm, edges=ordered(cut))
    border_verts = {v for f in S for v in f.verts if any(g not in S for g in v.link_faces)}
    n = net["count"]
    strips = []
    for comp in _face_components(ordered(S - tris)):
        g, err = extract_grid(comp)
        if err:
            return err
        d = None
        for dd in (0, 1):
            if g.cyclic[dd]:
                continue
            profs = grid_profiles(g, dd)
            if all(len(p) == n + 1 and p[0] in border_verts and p[-1] in border_verts for p in profs):
                d = dd
                break
        if d is None:
            return "Couldn't find the profile of one of the fillets."
        strips.append((g, d))
    corners = []
    for pts, t in zip(net["_points"], net["_corner_tris"]):
        pv = set(pts)
        verts = set(t.verts) if t is not None else set()
        ref = None
        for g, d in strips:
            profs = grid_profiles(g, d)
            for p in (profs[0], profs[-1]):
                if p[0] in pv and p[-1] in pv:
                    verts.update(p)
                    ref = ref or next(iter(g.fset))
        if ref is None:
            return "Couldn't find the fillets around a corner."
        pts = ordered(pv)
        corners.append({"faces": [t] if t is not None else [], "verts": ordered(verts),
                        "points": [v.co.copy() for v in pts], "pverts": pts,
                        "material": ref.material_index, "smooth": ref.smooth})
    net["strips"], net["corners"] = strips, corners
    return None
