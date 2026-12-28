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

"""General engine, grid surfaces: a quad grid read in two directions (fillets, bevels, bands,
rings around a tube), its profiles across resampled, the end profiles held by outside geometry
kept, new rows built between them.

Phases, like the parts of revolution in engine.py:
  read      profiles across, rails along, UV seams, edge marks, old faces
  resample  the new points of every profile: Keep, Round, Custom, width
  border    what holds each end profile: resized in place, kept as it is, freed flat side,
            welded ring, band of triangles; the vertices that go
  build     delete, held profiles, new profiles, faces with UVs, edge marks

Same result as grid.plan_grid / execute_plan, which stay as fallback: grid_plan / grid_build
are what the modes call.
"""

import math
import traceback

import bmesh
from mathutils import Vector

from . import engine
from .core import (NO_CORNER_ERR, between_curves, bevel_corner, choose_ref_axis, custom_profile, edge_between, grid_profiles, keep_closed,
                   keep_open, ordered, polyline_param, round_profile, with_extras)
from .engine import held_chain
from .grid import (EDGE_FLOAT_LAYERS, MAX_JOIN_SPAN, _band_cut, _band_fill, _chain_with_extras,
                   _coplanar_faces, _corner_ok, _edge_attrs, _free_flat_side, _join_frozen, _merge_attrs,
                   _nearest_rail, _one_border_loop, _set_edge_attrs, _triangle_band, _uv_split, execute_plan,
                   plan_grid)

FAR = 20.0      # times the profile's chord: a corner further than that isn't one
RING_WIDTH_ERR = "Set the width in the other direction. This one goes around the part."
OVERLAP_ERR = "Clean this part first with Merge by Distance. It has overlapping vertices."


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------

def read_grid(bm, g, d, count):
    """The grid g read across direction d: (error, surface dict)."""
    closed = g.cyclic[d]
    rails_cyclic = g.cyclic[1 - d]
    if closed and count < 3:
        return "A closed loop needs at least 3 segments.", None
    if count < 1:
        return "Needs at least 1 segment.", None
    profs = grid_profiles(g, d)
    K = len(profs)
    M = len(profs[0]) if closed else len(profs[0]) - 1
    Q = [[v.co.copy() for v in p] for p in profs]
    for pts in Q:
        span = max((pts[i] - pts[0]).length for i in range(len(pts)))
        if span < 1e-9 or any((pts[(i + 1) % len(pts)] - pts[i]).length < span * 1e-5
                              for i in range(M)):
            return OVERLAP_ERR, None
    for k in range(K - 1 if not rails_cyclic else K):
        A, B = Q[k], Q[(k + 1) % K]
        span = max((A[i] - A[0]).length for i in range(len(A))) or 1.0
        if any((A[i] - B[i]).length < span * 1e-5 for i in range(len(A))):
            return OVERLAP_ERR, None
    s = dict(g=g, d=d, closed=closed, rails_cyclic=rails_cyclic, profs=profs, K=K, M=M, Q=Q,
             uv_layers=list(bm.loops.layers.uv.values()))
    s["seam_rails"] = _seam_rails(s)
    _read_marks(bm, s)
    s["old_faces"] = _old_faces(s)
    return None, s


def _seam_rails(s):
    """Rails across a closed profile where the faces on each side don't share UVs."""
    profs, K, M = s["profs"], s["K"], s["M"]
    out = []
    if not s["closed"]:
        return out
    for a in range(M):
        for k in range(K if s["rails_cyclic"] else K - 1):
            e = edge_between(profs[k][a], profs[(k + 1) % K][a])
            if e is None:
                continue
            if e.seam or _uv_split(e, s["uv_layers"]):
                out.append(a)
                break
    return out


def _read_marks(bm, s):
    """Edge marks: of each profile edge, and merged along each rail."""
    profs, K, M = s["profs"], s["K"], s["M"]
    rail_attr, prof_attr = {}, {}
    for k in range(K):
        p = profs[k]
        for a in range(M):
            e = edge_between(p[a], p[(a + 1) % len(p)])
            if e:
                prof_attr[(k, a)] = _edge_attrs(bm, e)
    for a in range(len(profs[0])):
        lst = []
        for k in range(K if s["rails_cyclic"] else K - 1):
            e = edge_between(profs[k][a], profs[(k + 1) % K][a])
            if e:
                lst.append(_edge_attrs(bm, e))
        rail_attr[a] = _merge_attrs(lst)
    s["rail_attr"], s["prof_attr"] = rail_attr, prof_attr


def _old_faces(s):
    """(a, k) -> (material, smooth, {(da, dk): [uv per layer]}) of every old face."""
    d, out = s["d"], {}
    for (fi, fj), (f, local) in s["g"].faces.items():
        a, k = (fi, fj) if d == 0 else (fj, fi)
        corners = {}
        for l in f.loops:
            if l.vert not in local:
                continue        # T-junction vertex on the border side of an n-gon
            di, dj = local[l.vert]
            key = (di, dj) if d == 0 else (dj, di)
            corners[key] = [l[lay].uv.copy() for lay in s["uv_layers"]]
        out[(a, k)] = (f.material_index, f.smooth, corners)
    return out


def _turned(g):
    """True when most faces of the grid go round the other way than the grid does: it was laid out from
    one face, and that one was the only one turned over."""
    votes = 0
    for f, local in g.faces.values():
        at = [local[l.vert] for l in f.loops if l.vert in local]
        area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(at, at[1:] + at[:1]))
        votes += 1 if area >= 0 else -1
    return votes < 0


# ---------------------------------------------------------------------------
# Resample
# ---------------------------------------------------------------------------

def resample_grid(s, count, op, ctx_profile):
    """New points of every profile (s["new_pts"]) and their parameters on the old profiles
    (s["params"], for UVs and marks). Returns an error or None."""
    profs, Q, K, M, closed = s["profs"], s["Q"], s["K"], s["M"], s["closed"]
    new_pts = []
    # a script or a fake operator may lack the profile values: the operator's defaults
    shape = getattr(op, "shape", "KEEP") if not closed else "KEEP"
    width = getattr(op, "width", 1.0)
    corners = None
    if not closed and (shape != "KEEP" or abs(width - 1.0) > 1e-6 or (M == 1 and count > 1)):
        corners = [bevel_corner(profs, k, s["g"].fset, s["rails_cyclic"]) for k in range(K)]
        # (an arc of half a turn or more has no corner in front of it)
        turns = [_net_turn([v.co for v in p]) for p in profs]
        corners = [c if t < math.radians(170) else None for c, t in zip(corners, turns)]
        # a half round: the faces on both sides are parallel, they meet nowhere near
        corners = [None if c is None or (c - p[0].co).length > FAR * (p[0].co - p[-1].co).length else c
                   for c, p in zip(corners, profs)]
    if shape == "KEEP" and M == 1 and count > 1 and corners and not between_curves(s["g"], s["d"]) and \
            all(_corner_ok(c, p) for c, p in zip(corners, profs)):
        # a chamfer (one straight segment between two faces) has no curve to keep: more
        # segments round it, like Blender's Bevel
        shape = "ROUND"
    if shape == "KEEP":
        ref = choose_ref_axis(Q) if closed else None
        # a closed profile cut by a UV seam keeps a new rail exactly on it
        anchor = s["seam_rails"][0] if s["seam_rails"] else None
        for pts in Q:
            new_pts.append(keep_closed(pts, count, ref, anchor) if closed else keep_open(pts, count))
        if closed and K > 1:
            new_pts = _same_start(Q, new_pts, count, M)
        if closed and abs(width - 1.0) > 1e-6:
            # a ring closed both ways (a torus): the radius of its tube
            if not s["rails_cyclic"] or not _tube_circles(Q):
                return RING_WIDTH_ERR
            mids = [sum(pts, Vector()) / len(pts) for pts in new_pts]
            new_pts = [[c + (p - c) * width for p in pts] for pts, c in zip(new_pts, mids)]
        if not closed and abs(width - 1.0) > 1e-6:
            # width in Keep: the kept shape is scaled around the corner
            if not corners or any(c is None for c in corners):
                return NO_CORNER_ERR
            new_pts = [[c + (p - c) * width for p in pts] for pts, c in zip(new_pts, corners)]
    else:
        if not corners or any(c is None for c in corners):
            return "Try Keep Silhouette. The corner can't be rebuilt from the faces around it."
        if shape == "CUSTOM" and ctx_profile is None:
            return "Set a custom profile in the Bevel tool first. None is available."
        for p, c in zip(profs, corners):
            a, b = p[0].co.copy(), p[-1].co.copy()
            if abs(width - 1.0) > 1e-6:
                a, b = c + (a - c) * width, c + (b - c) * width
            if shape == "CUSTOM":
                pts = custom_profile(a, b, c, ctx_profile, count)
            else:
                pts = round_profile(a, b, c, getattr(op, "profile_shape", 0.5), count)
            new_pts.append(pts)
    s["new_pts"] = new_pts
    s["params"] = [[polyline_param(Q[k], closed, p) for p in new_pts[k]] for k in range(K)]
    return None


def _net_turn(pts):
    """How much a line turns from its start to its end, what it turns back taken off."""
    dirs = [b - a for a, b in zip(pts, pts[1:])]
    n = sum((a.cross(b) for a, b in zip(dirs, dirs[1:])), Vector())
    return abs(sum(math.copysign(a.angle(b, 0.0), a.cross(b).dot(n)) for a, b in zip(dirs, dirs[1:])))


def _tube_circles(Q):
    """The closed profiles go around a tube: their centres are further apart than they are wide
    (the other direction's circles share one axis)."""
    mids = [sum(pts, Vector()) / len(pts) for pts in Q]
    size = max((p - mids[0]).length for p in Q[0])
    return max((m - mids[0]).length for m in mids) > 2.0 * size


def _same_start(Q, new_pts, count, M):
    """Same starting column on every closed profile (a tie on the first point could shift one
    profile by a column and twist the faces): matched to the first profile's positions."""
    p0 = [polyline_param(Q[0], True, p) for p in new_pts[0]]

    def cyc(x):
        x %= M
        return min(x, M - x)
    out = [new_pts[0]]
    for k in range(1, len(Q)):
        pk = [polyline_param(Q[k], True, p) for p in new_pts[k]]
        r = min(range(count), key=lambda r: sum(cyc(pk[(i + r) % count] - p0[i]) for i in range(count)))
        out.append(new_pts[k][r:] + new_pts[k][:r])
    return out


# ---------------------------------------------------------------------------
# Border
# ---------------------------------------------------------------------------

def border_grid(s, count):
    """What holds each end profile (s: chain_ks, frozen_ks, flat_ks, weld_ks, band_ks) and the
    vertices that go (delete_verts). Returns an error or None."""
    g, profs, K, M, closed = s["g"], s["profs"], s["K"], s["M"], s["closed"]
    grid_edges = {e for f in g.fset for e in f.edges}
    s["grid_edges"] = grid_edges
    end_ks = [] if s["rails_cyclic"] else [0, K - 1]
    chain_ks = set()
    for k in end_ks:
        inner = profs[k] if closed else profs[k][1:-1]
        p = profs[k]
        p_edges = [edge_between(p[a], p[(a + 1) % len(p)]) for a in range(M)]
        if (any(f not in g.fset for v in inner for f in v.link_faces) or
                any(f not in g.fset for e in p_edges if e for f in e.link_faces)):
            chain_ks.add(k)
    s.update(chain_ks=chain_ks, frozen_ks=set(), flat_ks=set(), weld_ks=set(), band_ks={})
    for k in chain_ks:
        err = _held_end(s, k, count, grid_edges)
        if err:
            return err
    delete_verts = []
    for k in range(K):
        if k in chain_ks:
            continue
        inner = profs[k] if closed else profs[k][1:-1]
        for v in inner:
            for e in v.link_edges:
                if e not in grid_edges:
                    return ("Select the whole bevel or cylinder band, or only the faces to rebuild. "
                            "Some geometry is attached to the inside of the selection.")
            delete_verts.append(v)
    s["delete_verts"] = delete_verts
    return None


def _fan_centres(inner, profs_k, outs_all):
    """The apexes of the fans holding an end profile, or None."""
    fan_centres = None
    out_set = set(outs_all)
    n_tris = sum(1 for f in out_set if len(f.verts) == 3)
    if outs_all and n_tris == len(out_set):
        common = set(outs_all[0].verts)
        for f in outs_all[1:]:
            common &= set(f.verts)
        fan_centres = common - set(inner)
    # mostly triangles (a few quads where the fans meet): still fans
    if outs_all and not fan_centres and n_tris >= 0.85 * len(out_set):
        # several fans side by side, each apex shared by several triangles
        pset = set(profs_k)
        apex = {}
        for f in ordered(set(outs_all)):
            for v in f.verts:
                if v not in pset:
                    apex[v] = apex.get(v, 0) + 1
        if apex and len(apex) <= max(2, len(inner) // 3) and min(apex.values()) >= 2:
            fan_centres = set(apex)
    return fan_centres


def _held_end(s, k, count, grid_edges):
    """Sorts the held end profile k into frozen / flat / weld / band, or refuses."""
    g, profs, M, closed = s["g"], s["profs"], s["M"], s["closed"]
    inner = profs[k] if closed else profs[k][1:-1]
    outs_all = [f for v in inner for f in v.link_faces if f not in g.fset]
    if closed:
        p = profs[k]
        ex = getattr(g, "extras", {}) or {}
        if not any(frozenset((p[a], p[(a + 1) % len(p)])) in ex for a in range(len(p))):
            ring = _triangle_band(p, set(outs_all), g.fset)
            if ring is not None:
                # held by a band of triangles from another loop: cut again around the new ring
                s["band_ks"][k] = ring
                return None
    fan_centres = _fan_centres(inner, profs[k], outs_all)
    if (not fan_centres and outs_all and _coplanar_faces(set(outs_all))
            and _one_border_loop(set(outs_all))):
        # held by a flat area cut into strips or triangles: its inner edges go first
        s["flat_ks"].add(k)
        return None
    anchors = sum(1 for v in inner if any(e not in grid_edges for e in v.link_edges))
    extras = getattr(g, "extras", {})
    p = profs[k]
    t_verts = [v for a in range(len(p) - 1) for v in extras.get(frozenset((p[a], p[a + 1])), [])[1:-1]]
    t_anchors = sum(1 for v in t_verts if any(e not in grid_edges and e.other_vert(v) not in t_verts
                                              and e.other_vert(v) not in p for e in v.link_edges))
    if (not closed and not fan_centres and t_verts and anchors + t_anchors > count - 1
            and math.ceil(M / count) <= MAX_JOIN_SPAN):
        # more T-junction vertices than the new count can keep: kept as it is, joined with n-gons
        s["frozen_ks"].add(k)
        return None
    if (not fan_centres and not closed and count < M and anchors > count - 1 and
            math.ceil(M / count) <= MAX_JOIN_SPAN and
            all(len([f for f in v.link_faces if f not in g.fset]) >= 2 for v in inner)):
        # every vertex carries an outside edge (the rows go on past the selection)
        s["frozen_ks"].add(k)
        return None
    if fan_centres or not any(len([f for f in v.link_faces if f not in g.fset]) >= 2 and
                              any(len(f.verts) == 3 for f in v.link_faces if f not in g.fset)
                              for v in inner):
        return None
    # more outside joined vertices than the new count allows (messy CAD corners)
    if count < M and anchors > (count if closed else count - 1):
        if closed:
            # a closed ring held by fans from far-off vertices: the vertices it loses are welded
            s["weld_ks"].add(k)
            return None
        if math.ceil(M / count) <= MAX_JOIN_SPAN:
            s["frozen_ks"].add(k)
            return None
        least = min(anchors + 1, math.ceil(M / MAX_JOIN_SPAN))
        return ("Use %d segments or more. The edge of this part meets other geometry in %d "
                "places." % (max(least, 1), anchors))
    return None


def plan_grid_surface(bm, g, d, count, op, ctx_profile):
    """read + resample + border: (error, plan), the plan of grid.plan_grid."""
    err, s = read_grid(bm, g, d, count)
    if err:
        return err, None
    err = resample_grid(s, count, op, ctx_profile)
    if err:
        return err, None
    err = border_grid(s, count)
    if err:
        return err, None
    plan = dict(turned=_turned(g), seam_rails=s["seam_rails"], Q=s["Q"], d=d, closed=s["closed"], rails_cyclic=s["rails_cyclic"],
                K=s["K"], M=s["M"], profs=s["profs"], new_pts=s["new_pts"], params=s["params"],
                rail_attr=s["rail_attr"], prof_attr=s["prof_attr"], old_faces=s["old_faces"],
                uv_layers=s["uv_layers"], chain_ks=s["chain_ks"], delete_verts=s["delete_verts"], count=count,
                fset=g.fset, frozen_ks=s["frozen_ks"], old_edges=ordered(s["grid_edges"]), flat_ks=s["flat_ks"],
                weld_ks=s["weld_ks"], band_ks=s["band_ks"], extras=getattr(g, "extras", {}), engine=True)
    if len(s["frozen_ks"]) >= s["K"]:
        return "This part can't be changed. Both of its sides are held by other geometry.", None
    return None, plan


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def _clear_grid(bm, plan):
    """Old faces, bands of triangles, inner vertices and orphan rungs removed. Returns the cut
    bands {k: (ring, old triangles)}."""
    profs, closed = plan["profs"], plan["closed"]
    bmesh.ops.delete(bm, geom=list(plan["fset"]), context="FACES_ONLY")
    bands = {k: (ring, _band_cut(bm, profs[k], ring)) for k, ring in plan.get("band_ks", {}).items()}
    dv = [v for v in plan["delete_verts"] if v.is_valid]
    if dv:
        bmesh.ops.delete(bm, geom=dv, context="VERTS")
    # rungs between two kept profiles left without faces: removed now, or every vertex of the
    # profiles would look joined to outside geometry
    keep_e = set()
    for k in set(plan["chain_ks"]) | set(plan.get("frozen_ks", ())):
        p = profs[k]
        for a in range(len(p) if closed else len(p) - 1):
            e = edge_between(p[a], p[(a + 1) % len(p)])
            if e is not None:
                keep_e.add(e)
    for e in [e for e in plan.get("old_edges", ()) if e.is_valid and not e.link_faces and e not in keep_e]:
        bm.edges.remove(e)
    return bands


def _slide_extras(profs, new_pts, frozen, extras):
    """Width: the T-junction vertices on the two long sides move with the ends of the profiles
    around them, in proportion of where they are."""
    moves = {}
    for end in (0, -1):
        shift = [Vector() if k in frozen else pts[end] - p[end].co
                 for k, (p, pts) in enumerate(zip(profs, new_pts))]
        for k in range(len(profs)):
            m = (k + 1) % len(profs)
            a, b = profs[k][end], profs[m][end]
            path = extras.get(frozenset((a, b)))
            if not path or max(shift[k].length, shift[m].length) < 1e-9:
                continue
            path = path if path[0] is a else path[::-1]
            at = [0.0]
            for u, v in zip(path, path[1:]):
                at.append(at[-1] + (v.co - u.co).length)
            for v, t in zip(path[1:-1], at[1:-1]):
                moves[v] = v.co + shift[k].lerp(shift[m], t / (at[-1] or 1.0))
    for v, co in moves.items():
        v.co = co


def _new_profiles(bm, plan, bands, old_endpoints):
    """Every profile on its new points: kept, held (resized in place), freed band ring, new."""
    profs, new_pts, closed, count = plan["profs"], plan["new_pts"], plan["closed"], plan["count"]
    frozen = plan.get("frozen_ks", set())
    # T-junction vertices on a resized end profile become vertices of its chain
    extras = dict(plan.get("extras") or {})
    kept = dict(extras)
    for k in plan["chain_ks"]:
        if k not in frozen:
            p = profs[k]
            for a in range(len(p) if closed else len(p) - 1):
                kept.pop(frozenset((p[a], p[(a + 1) % len(p)])), None)
    plan["extras"] = kept
    if not closed:
        _slide_extras(profs, new_pts, frozen, kept)
    new_profs = []
    for k in range(plan["K"]):
        if k in frozen:
            new_profs.append(list(profs[k]))      # kept as it is
            continue
        if k in bands:
            bmesh.ops.delete(bm, geom=[v for v in profs[k] if v.is_valid], context="VERTS")
            chain = [bm.verts.new(p) for p in new_pts[k]]
        elif k in plan["chain_ks"]:
            if k in plan.get("flat_ks", ()) and count < plan["M"]:
                _free_flat_side(bm, profs[k], closed)
            chain = held_chain(bm, _chain_with_extras(profs[k], closed, extras), closed, count, new_pts[k],
                               weld=k in plan.get("weld_ks", ()))
            new_profs.append(chain)
            continue
        elif closed:
            chain = [bm.verts.new(p) for p in new_pts[k]]
        else:
            a, b = old_endpoints[k]
            chain = [a] + [bm.verts.new(p) for p in new_pts[k][1:-1]] + [b]
        for v, p in zip(chain, new_pts[k]):
            v.co = p
        new_profs.append(chain)
    return new_profs


def _check_welds(plan, new_profs, folded):
    """Welding the vertices left out moved the outside faces: none may turn over."""
    for k in plan["weld_ks"]:
        for f in {f for v in new_profs[k] for f in v.link_faces}:
            c = f.calc_center_median()
            f.normal_update()
            ref = min(folded, key=lambda x: (x[0] - c).length)[1]
            if f.normal.length < 0.5 or f.normal.dot(ref) < 0.0:
                plan["error"] = "Use more segments. The faces around this part would fold over with fewer."
                raise ValueError(plan["error"])


def _face_uvs(plan, f, k, i, A, B, s0, s1, t0, t1):
    """Material, smooth and UVs of the new face f between profiles k, k+1 at segment i."""
    closed, M, uv_layers = plan["closed"], plan["M"], plan["uv_layers"]
    i1 = (i + 1) % len(A)
    if closed:
        def unwrap(x, ref):
            while x < ref - M / 2:
                x += M
            while x > ref + M / 2:
                x -= M
            return x
        s1, t0, t1 = unwrap(s1, s0), unwrap(t0, s0), unwrap(t1, s0)
        if s1 <= s0:
            s1 += M
        if t1 <= t0:
            t1 += M
    mid = (s0 + s1 + t0 + t1) / 4
    a_old = int(math.floor(mid))
    a_key = a_old % M if closed else max(0, min(M - 1, a_old))
    old = plan["old_faces"].get((a_key, k))
    if not old:
        return
    mat, smooth, corners = old
    f.material_index = mat
    f.smooth = smooth
    if not uv_layers or len(corners) != 4:
        return
    # each corner takes its UV inside the old face it lies in; a corner on an old rail takes the
    # old face on this face's side (the two sides of a UV seam differ)
    cuv = {}
    for v, s, kk in ((A[i], s0, 0), (A[i1], s1, 0), (B[i], t0, 1), (B[i1], t1, 1)):
        if abs(s - round(s)) < 0.01:
            s = float(round(s))      # on an old rail (31.999 is rail 32)
        a = int(math.floor(s))
        if s == a and mid < s:
            a -= 1
        # never take UVs across a UV seam
        for r in plan.get("seam_rails", ()) if closed else ():
            r = r + M * round((mid - r) / M)
            if mid < r <= s or (mid < r and a >= r):
                a = r - 1
            elif s <= r < mid or (mid > r and a < r):
                a = r
        if not closed:
            a = max(0, min(M - 1, a))
        src = plan["old_faces"].get((a % M if closed else a, k))
        src = src[2] if src and len(src[2]) == 4 else corners
        fr = s - a if src is not corners else s - (a_key if not closed else a_old)
        cuv[v] = [c0.lerp(c1, fr) for c0, c1 in zip(src[(0, kk)], src[(1, kk)])]
    loops = list(f.loops)
    for n_l, l in enumerate(loops):
        uvs = cuv.get(l.vert)
        if uvs is None:
            # T-junction vertex on a side: between the corners around it
            p = next(loops[n_l - q] for q in range(1, len(loops)) if loops[n_l - q].vert in cuv)
            nx = next(loops[(n_l + q) % len(loops)] for q in range(1, len(loops))
                      if loops[(n_l + q) % len(loops)].vert in cuv)
            da = (l.vert.co - p.vert.co).length
            db = (nx.vert.co - l.vert.co).length
            t = da / (da + db) if da + db > 1e-12 else 0.5
            uvs = [u0.lerp(u1, t) for u0, u1 in zip(cuv[p.vert], cuv[nx.vert])]
        for lay, uv in zip(uv_layers, uvs):
            l[lay].uv = uv


def _grid_faces(bm, plan, new_profs):
    """Faces between consecutive profiles: quads (with the T vertices put back), n-gons next to
    a profile kept as it is."""
    d, K, seg = plan["d"], plan["K"], plan["count"]
    frozen = plan.get("frozen_ks", set())
    new_faces = []
    for k in range(K if plan["rails_cyclic"] else K - 1):
        A, B = new_profs[k], new_profs[(k + 1) % K]
        pa, pb = plan["params"][k], plan["params"][(k + 1) % K]
        if k in frozen or (k + 1) % K in frozen:
            new_faces += _join_frozen(bm, plan, k, A, B, k in frozen)
            continue
        for i in range(seg):
            i1 = (i + 1) % len(A)
            vs = [A[i], A[i1], B[i1], B[i]] if d == 0 else [A[i], B[i], B[i1], A[i1]]
            vs = with_extras(vs, plan.get("extras"))
            try:
                f = bm.faces.new(vs)
            except ValueError:
                f = bm.faces.get(vs)
                if f is None:
                    continue
            new_faces.append(f)
            _face_uvs(plan, f, k, i, A, B, pa[i], pa[i1], pb[i], pb[i1])
    if plan["turned"]:
        bmesh.ops.reverse_faces(bm, faces=new_faces)
    return new_faces


def _grid_marks(bm, plan, new_profs):
    """Edge marks: profile edges from the old edge they lie on, strong marks of the rails on
    the nearest new rail only."""
    K, M, seg, closed, profs = plan["K"], plan["M"], plan["count"], plan["closed"], plan["profs"]
    frozen = plan.get("frozen_ks", set())
    n_faces_k = K if plan["rails_cyclic"] else K - 1
    for k in range(K):
        if k in frozen:
            continue
        P = new_profs[k]
        for i in range(seg):
            e = edge_between(P[i], P[(i + 1) % len(P)])
            mid = (plan["params"][k][i] + plan["params"][k][(i + 1) % len(P)]) / 2
            if closed and abs(plan["params"][k][(i + 1) % len(P)] - plan["params"][k][i]) > M / 2:
                mid = (mid + M / 2) % M
            a = int(math.floor(mid))
            a = a % M if closed else max(0, min(M - 1, a))
            _set_edge_attrs(bm, e, plan["prof_attr"].get((k, a)))
    n_rails = seg + (0 if closed else 1)
    for i in range(n_rails):
        if not closed and i in (0, n_rails - 1):
            continue  # original side rails kept as they were
        a = int(round(plan["params"][0][i]))
        a = a % len(profs[0]) if closed else max(0, min(len(profs[0]) - 1, a))
        attrs = plan["rail_attr"].get(a)
        if not attrs:
            continue
        for k in range(n_faces_k):
            if k in frozen or (k + 1) % K in frozen:
                continue
            e = edge_between(new_profs[k][i], new_profs[(k + 1) % K][i])
            if e is None:
                continue
            e.seam = attrs["seam"] and _nearest_rail(plan, i, a)
            e.smooth = attrs["smooth"] or not _nearest_rail(plan, i, a)
            for name in EDGE_FLOAT_LAYERS:
                lay = bm.edges.layers.float.get(name)
                if lay is not None and name in attrs:
                    e[lay] = attrs[name] if _nearest_rail(plan, i, a) else 0.0


def build_grid(bm, plan):
    """The plan applied: same as grid.execute_plan. Returns the new faces (selected)."""
    profs, closed = plan["profs"], plan["closed"]
    old_endpoints = [(p[0], p[-1]) for p in profs] if not closed else None
    bands = _clear_grid(bm, plan)
    folded = []      # (centre, normal) of the outside faces of welded chains, before
    for k in plan.get("weld_ks", ()):
        out = {f for v in profs[k] for f in v.link_faces}
        folded += [(f.calc_center_median(), f.normal.copy()) for f in out if f.normal.length > 0.5]
    new_profs = _new_profiles(bm, plan, bands, old_endpoints)
    plan["new_profs"] = new_profs
    for k, (ring, old) in bands.items():
        _band_fill(bm, new_profs[k], ring, old)
    if folded:
        _check_welds(plan, new_profs, folded)
    new_faces = _grid_faces(bm, plan, new_profs)
    _grid_marks(bm, plan, new_profs)
    # old edges no new face uses any more would be left loose
    for e in plan.get("old_edges", ()):
        if e.is_valid and not e.link_faces:
            bm.edges.remove(e)
    for f in new_faces:
        f.select = True
    return new_faces


# ---------------------------------------------------------------------------
# What the modes call
# ---------------------------------------------------------------------------

def grid_plan(bm, g, d, count, op, ctx_profile, infos=None):
    """The general engine's plan; grid.plan_grid if the engine breaks (nothing is touched yet)."""
    if engine.USE_ENGINE:
        try:
            return plan_grid_surface(bm, g, d, count, op, ctx_profile)
        except Exception:
            traceback.print_exc()
            if infos is not None:
                infos.append("general engine failed, old code used")
    return plan_grid(bm, g, d, count, op, ctx_profile)


def grid_build(bm, plan):
    """A plan of either: built by the code that made it."""
    if plan.get("engine"):
        return build_grid(bm, plan)
    return execute_plan(bm, plan)
