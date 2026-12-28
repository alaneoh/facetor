# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Alanéo Houssart
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See <https://www.gnu.org/licenses/>.
"""Band made of CAD patches (1.2.0): a fillet cut along its length into patches that don't have the
same number of segments across. The lines across the band go from one long side to the other; the
lines along it stop on them (T-junctions). The lines across are the profiles: each one is read as
it is, gets the same number of segments, and they're joined again. Nothing is carried along."""
import math

import bmesh

from .attributes import crosses_itself
from .core import direction_stats, edge_between, elem_key, ordered
from .engine import Look, held_chain
from .engine_curves import row_links
from .engine_grid import resample_grid
from .grid import resample_bands
from .selection import analyse

END_TURN = math.radians(30)     # a corner of the border sharper than this can end a long side
DENSE = 1.5                     # times the faces of the part: more than that is too heavy


def _border_loop(faces, fset):
    """The selection's border as one ordered loop of vertices, else None."""
    nxt = {}
    for f in faces:
        for l in f.loops:
            if sum(g in fset for g in l.edge.link_faces) == 1:
                if l.vert in nxt:
                    return None
                nxt[l.vert] = l.link_loop_next.vert
    if not nxt:
        return None
    v0 = min(nxt, key=elem_key)
    loop, v = [v0], nxt[v0]
    while v is not v0:
        loop.append(v)
        v = nxt.get(v)
        if v is None or len(loop) > len(nxt):
            return None
    return loop if len(loop) == len(nxt) else None


def _next_edge(e, v, inner):
    """The edge going on from e through v: across a vertex of 4 edges, straight on at a T-junction.
    None when the line e belongs to stops there."""
    es = [x for x in v.link_edges if x is not e and x in inner]
    if len(es) == 3:
        mine = set(e.link_faces)
        op = [x for x in es if not mine & set(x.link_faces)]
        return op[0] if len(op) == 1 else None
    if len(es) != 2:
        return None

    def bend(p, q):
        return (p.other_vert(v).co - v.co).angle(q.other_vert(v).co - v.co, 0.0)
    a, b = es
    ea, eb, ab = bend(e, a), bend(e, b), bend(a, b)
    if ab >= max(ea, eb):
        return None
    return a if ea > eb else b


def _lines(faces, border):
    """Lines of edges inside the selection: [vertices], and the set of their T-junction ends."""
    inner = {e for f in faces for e in f.edges if e not in border}
    on_border = {v for e in border for v in e.verts}
    seen, lines, stems = set(), [], set()
    for e in ordered(inner):
        if e in seen:
            continue
        seen.add(e)
        sides = []
        for v in e.verts:
            side, cur = [v], e
            while side[-1] not in on_border:
                nxt = _next_edge(cur, side[-1], inner)
                if nxt is None or nxt in seen:
                    stems.add(side[-1])
                    break
                seen.add(nxt)
                cur = nxt
                side.append(nxt.other_vert(side[-1]))
            sides.append(side)
        lines.append(sides[0][::-1] + sides[1])
    return lines, stems


def _nested(rungs, loop):
    """The lines across put in order from one end of the band to the other: [(i, j, line)], i going
    up and j going down the border loop, turned so that it starts inside the first end. None if
    they aren't side by side."""
    n = len(loop)
    at = {v: i for i, v in enumerate(loop)}
    ends = sorted(at[v] for r in rungs for v in (r[0], r[-1]))
    if len(set(ends)) != len(ends):
        return None
    mate = {}
    for r in rungs:
        i, j = at[r[0]], at[r[-1]]
        mate[i], mate[j] = j, i
    # an end of the band: a line whose two ends follow each other among all the ends
    m = len(ends)
    tips = [k for k in range(m) if mate[ends[k]] == ends[(k + 1) % m]]
    if len(tips) != 2:
        return None
    start = ends[(tips[0] + 1) % m]        # just past the first end, going up
    out = []
    for r in rungs:
        i, j = (at[r[0]] - start) % n, (at[r[-1]] - start) % n
        out.append((i, j, r) if i < j else (j, i, r[::-1]))
    out.sort(key=lambda x: x[0])
    if any(a[1] <= b[1] for a, b in zip(out, out[1:])):
        return None
    return start, out


def _cap(path):
    """Border path around an end of the band, from one long side to the other: (rest of the first
    side, end profile, rest of the other side), cut at its two sharp corners. None without them."""
    turns = []
    for k in range(1, len(path) - 1):
        a, b, c = path[k - 1].co, path[k].co, path[k + 1].co
        t = (b - a).angle(c - b, 0.0)
        if t > END_TURN:
            turns.append((t, k))
    if len(turns) < 2:
        return None
    p, q = sorted(k for _, k in sorted(turns, reverse=True)[:2])
    return path[:p + 1], path[p:q + 1], path[q:]


def read_band(faces):
    """{"profs": the lines across, from end to end (the two ends included), "sides": the border
    vertices of both long sides between two of them, "counts": segments of each patch} or None."""
    fset = set(faces)
    if len(faces) < 4:
        return None
    loop = _border_loop(faces, fset)
    if loop is None or len(loop) < 8:
        return None
    border = {edge_between(a, b) for a, b in zip(loop, loop[1:] + loop[:1])}
    lines, stems = _lines(faces, border)
    on_border = set(loop)
    whole = [l for l in lines if l[0] in on_border and l[-1] in on_border and len(l) > 2]
    # the lines the T-junctions stop on are the profiles; one of the other direction that goes
    # through from end to end crosses them. Without T-junctions: the short lines
    hits = [sum(v in stems for v in l[1:-1]) for l in whole]
    size = [sum((a.co - b.co).length for a, b in zip(l, l[1:])) for l in whole]
    rungs, used = [], set()
    for k in sorted(range(len(whole)), key=lambda k: (-hits[k], size[k])):
        if not used & set(whole[k]):
            rungs.append(whole[k])
            used |= set(whole[k])
    if len(rungs) < 2:
        return None
    # most T-junctions must stop on one of them
    if sum(v in used for v in stems) * 2 < len(stems):
        return None
    res = _nested(rungs, loop)
    if res is None:
        return None
    start, order = res
    n = len(loop)
    ring = [loop[(start + k) % n] for k in range(n)]
    first, last = order[0], order[-1]
    cap0 = _cap(ring[first[1]:] + ring[:first[0] + 1])
    cap1 = _cap(ring[last[0]:last[1] + 1])
    if cap0 is None or cap1 is None:
        return None
    # cap0 goes from the j side to the i side, cap1 from the i side to the j side
    profs = [cap0[1][::-1]] + [r for _, _, r in order] + [cap1[1]]
    up = [cap0[2]] + [ring[a[0]:b[0] + 1] for a, b in zip(order, order[1:])] + [cap1[0]]
    down = [cap0[0][::-1]] + [ring[b[1]:a[1] + 1][::-1] for a, b in zip(order, order[1:])] + [cap1[2][::-1]]
    for k in range(len(profs) - 1):
        if (up[k][0], up[k][-1], down[k][0], down[k][-1]) != \
                (profs[k][0], profs[k + 1][0], profs[k][-1], profs[k + 1][-1]):
            return None
    return {"faces": faces, "loop": loop, "profs": profs, "sides": (up, down),
            "counts": _patch_counts(faces, profs)}


def _patch_counts(faces, profs):
    """The faces between two profiles, for each patch: those with an edge on both."""
    fset, out = set(faces), []
    for p, q in zip(profs, profs[1:]):
        a = {f for u, v in zip(p, p[1:]) for f in edge_between(u, v).link_faces if f in fset}
        b = {f for u, v in zip(q, q[1:]) for f in edge_between(u, v).link_faces if f in fset}
        out.append(a & b)
    return out


def own_count(band, active=None):
    """The number of segments proposed: the patch holding the active face, else the most common
    one along the band."""
    for c in band["counts"]:
        if active is not None and active in c:
            return len(c)
    tally = {}
    for c, p, q in zip(band["counts"], band["profs"], band["profs"][1:]):
        if c:
            tally[len(c)] = tally.get(len(c), 0.0) + (p[0].co - q[0].co).length
    return max(sorted(tally), key=lambda k: tally[k]) if tally else None


def _params(row):
    s = [0.0]
    for a, b in zip(row, row[1:]):
        s.append(s[-1] + (b.co - a.co).length)
    return [x / (s[-1] or 1.0) for x in s]


def _row_faces(bm, A, B, side0, side1):
    """Faces between two profiles, the border vertices of the long sides in the first and the last
    one. Same number of vertices: quads; else each vertex of the shorter one linked to the nearest
    of the other. Two vertices a hair apart that would share a link get one face, no needle."""
    if len(A) == len(B):
        links = [(i, i) for i in range(len(A))]
    else:
        fewer = len(A) < len(B)
        links = [(0, 0)]
        for a, b in row_links(_params(A), _params(B), fewer)[1:-1]:
            if links[-1][0] < a < len(A) - 1 and links[-1][1] < b < len(B) - 1:
                links.append((a, b))
        links.append((len(A) - 1, len(B) - 1))
    out = []
    for n, ((a0, b0), (a1, b1)) in enumerate(zip(links, links[1:])):
        vs = A[a0:a1 + 1]
        vs += side1[1:-1] if n == len(links) - 2 else []
        vs += B[b0:b1 + 1][::-1]
        vs += side0[1:-1][::-1] if n == 0 else []
        out.append(bm.faces.new(vs))
    return out


def _held(bm, prof, fset):
    """Inner vertices of an end profile that an outside edge or a second face holds."""
    pset = set(prof)
    return [v for v in prof[1:-1]
            if any(e.other_vert(v) not in pset and not any(f in fset for f in e.link_faces)
                   for e in v.link_edges)]


def _too_narrow(prof, pts, fset):
    """A face outside, along an end profile, would cross itself with the new points on it."""
    inner = set(prof[1:-1])
    for f in {f for v in inner for f in v.link_faces if f not in fset}:
        vs = list(f.verts)
        if prof[0] not in vs or prof[-1] not in vs:
            continue
        i = vs.index(prof[0])
        vs = vs[i:] + vs[:i]
        up = vs[1] in inner
        rest = [v.co for v in vs[1:] if v not in inner and v is not prof[-1]]
        mid = list(pts[1:-1])
        out = [prof[0].co] + mid + [prof[-1].co] + rest if up else \
            [prof[0].co] + rest + [prof[-1].co] + mid[::-1]
        if crosses_itself(f, out):
            return True
    return False


def widest(band, points, width):
    """The largest width that keeps the lines across the band apart (inside a bend, or next to a
    slanted end, their ends come closer as it grows), from the `points` made for `width`. None
    without a limit."""
    if width <= 1.0:
        return None
    lim = None
    for end in (0, -1):
        # each end moves in a straight line with the width
        rate = [(pts[end] - p[end].co) / (width - 1.0) for p, pts in zip(band["profs"], points)]
        for p, q, a, b in zip(band["profs"], band["profs"][1:], rate, rate[1:]):
            e = q[end].co - p[end].co
            closing = -(b - a).dot(e)
            if closing > 1e-12:
                w = 1.0 + e.length_squared / closing
                lim = w if lim is None else min(lim, w)
    return lim


def _slide_sides(profs, points, sides):
    """Width: the two long sides moved onto the new ends of the profiles. The border vertices
    between two profiles move like them, in proportion of where they are."""
    moves = {}
    for end, side in zip((0, -1), sides):
        shift = [pts[end] - p[end].co for p, pts in zip(profs, points)]
        for k, row in enumerate(side):
            for v, t in zip(row, _params(row)):
                moves[v] = v.co + shift[k].lerp(shift[k + 1], t)
    for v, co in moves.items():
        v.co = co


def band_change(bm, band, points, trace=None, width=1.0):
    """Rebuild the band on `points` (new points of each profile, its two ends included)."""
    faces, profs = band["faces"], band["profs"]
    up, down = band["sides"]
    fset, count = set(faces), len(points[0]) - 1
    look = Look(faces)
    # an end with other lines ending on it, or running along a face too narrow for the new
    # points, stays as it is: the first patch is joined to it
    frozen = {k for k in (0, len(profs) - 1)
              if _held(bm, profs[k], fset) or _too_narrow(profs[k], points[k], fset)}
    if abs(width - 1.0) > 1e-6:
        for k in frozen:
            # an end kept as it is still follows the width: its points between its moved ends
            p, a, b = profs[k], points[k][0], points[k][-1]
            a0, b0 = p[0].co.copy(), p[-1].co.copy()
            for v, t in zip(p[1:-1], _params(p)[1:-1]):
                v.co = a.lerp(b, t) + (v.co - a0.lerp(b0, t)) * width
        _slide_sides(profs, points, (up, down))
    keep = set(band["loop"])
    gone = [v for v in {v for f in faces for v in f.verts} if v not in keep]
    bmesh.ops.delete(bm, geom=list(faces), context="FACES_ONLY")
    bmesh.ops.delete(bm, geom=gone, context="VERTS")
    # edges left between two border vertices, inside the band
    border = {edge_between(a, b) for a, b in zip(band["loop"], band["loop"][1:] + band["loop"][:1])}
    loose = [e for v in keep for e in v.link_edges if e not in border and not e.link_faces
             and e.other_vert(v) in keep]
    if loose:
        bmesh.ops.delete(bm, geom=ordered(set(loose)), context="EDGES")
    rows = []
    for k, p in enumerate(profs):
        if k in frozen:
            rows.append(list(p))
        elif k in (0, len(profs) - 1):
            chain = held_chain(bm, list(p), False, count, points[k])
            if len(chain) != count + 1:
                return False
            rows.append(chain)
        else:
            rows.append([p[0]] + [bm.verts.new(x) for x in points[k][1:-1]] + [p[-1]])
    new = []
    for k in range(len(rows) - 1):
        new += _row_faces(bm, rows[k], rows[k + 1], up[k], down[k])
    look.apply(bm, new)
    if trace is not None:
        trace.append((rows[len(rows) // 2], False))
    return True


def too_dense(carried, faces):
    """Carrying the lines that stop at the T-junctions along the whole band gives a far heavier
    grid than the part: the patches don't line up, they're read as a band instead."""
    return len(carried) > DENSE * len(faces)


def curved_along(bm, carried):
    """Segments of the longest curve along the band, once its lines are carried (S)."""
    grids, errs = analyse(bm, True, carried, record=False)
    if errs or not grids:
        return 0
    g, dirn = grids[0]
    bands = resample_bands(g, dirn)
    if bands[0] is None:
        return direction_stats(g, dirn)[0]
    return max(hi - lo for lo, hi in bands)


def one_way(band, along):
    """The band is a row of patches: no curve goes along more than half of them, so there is
    nothing to change in that direction. A rounded corner has one."""
    return 2 * along <= len(band["profs"]) - 1


def band_points(band, count, op=None, profile=None):
    """New points of each profile, by the grid mode's rules: its own shape, a round or a custom
    one. Returns (points, None) or (None, err)."""
    s = {"profs": band["profs"], "Q": [[v.co.copy() for v in p] for p in band["profs"]],
         "K": len(band["profs"]), "M": max(len(p) - 1 for p in band["profs"]), "closed": False,
         "rails_cyclic": False, "seam_rails": None, "g": _Faces(band["faces"])}
    err = resample_grid(s, count, op, profile)
    return (None, err) if err else (s["new_pts"], None)


class _Faces:
    """What resample_grid reads of a grid."""

    def __init__(self, faces):
        self.fset = set(faces)
