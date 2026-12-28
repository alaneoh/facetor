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


"""Ragged open end of a part of revolution: a border loop going once round the axis that isn't
a ring (a wall stopping on a step, a slanted cut). Found by revolution._ragged_ends; rebuilt
here: the new columns end on the loop, the gaps between them are filled with convex faces and
the fans of outside triangles on the loop are rebuilt."""

import math

from .attributes import E_ID
from .core import TAU, edge_between


CORNER_COS = math.cos(math.radians(30))     # a loop turning more than this at a vertex: a corner
FOLLOW_ANGLE = math.radians(150)            # an n-gon's corner this open on the loop: it follows
SNAP = 0.05         # of a step: a column point closer than this to a loop vertex on its ring is that vertex


def _ragged_plan(loop, fset, c, a, u, w, base, step, count, follow=False):
    """How a ragged open end is rebuilt: its loop's vertices held by other geometry (an outside
    face that isn't a fan triangle, an edge to elsewhere) stay; the others go and the new columns
    end on the loop at their angle (height and radius taken along it). Fans from a few far-off
    vertices (a plate triangulated from its corners) are rebuilt on the new vertices. follow: a flat
    n-gon running along the loop follows the new loop instead of holding it, one-row ends only."""
    n = len(loop)
    lset = set(loop)

    def ang(p):
        d = p - c
        return math.atan2(d.dot(w), d.dot(u))
    t = [ang(loop[0].co)]
    for i in range(1, n):
        t.append(t[-1] + ((ang(loop[i].co) - ang(loop[i - 1].co) + math.pi) % TAU) - math.pi)
    t.append(t[0] + TAU)
    if any(t[i + 1] < t[i] - 0.02 for i in range(n)):
        return "This part of revolution can't be rebuilt. Its open end turns back on itself."
    hr = []
    for v in loop:
        d = v.co - c
        h = d.dot(a)
        hr.append((h, (d - a * h).length))
    hr.append(hr[0])
    # fan triangles on the loop's edges: their apex is shared by several of them
    cand = {}
    for i in range(n):
        e = edge_between(loop[i], loop[(i + 1) % n])
        for f in (e.link_faces if e else ()):
            if f not in fset and len(f.verts) == 3:
                apex = [x for x in f.verts if x not in e.verts][0]
                if apex not in lset:
                    cand[i] = (apex, f)
    uses = {}
    for apex, _ in cand.values():
        uses[apex] = uses.get(apex, 0) + 1
    fans = {i: (apex, f.material_index, f.smooth, f.normal.copy())
            for i, (apex, f) in cand.items() if uses[apex] >= 2}
    fan_faces = {cand[i][1] for i in fans}
    apexes = {x[0] for x in fans.values()}
    hard = []
    for i, v in enumerate(loop):
        outs = [f for f in v.link_faces if f not in fset and f not in fan_faces]
        # a flat n-gon whose outline only goes along the loop there (the face the part stands
        # on) doesn't hold the vertex: it follows the new loop
        keep = bool(outs) and not (follow and all(_follows(f, v) for f in outs))
        for e in v.link_edges:
            if not keep and not any(f in fset for f in e.link_faces) and e.other_vert(v) not in apexes:
                keep = True
        hard.append(keep)
    # a corner of the loop (it turns sharply in the unrolled picture: a notch, a dip) stays,
    # or the border would cut across it
    rm = sum(r for _, r in hr[:n]) / n
    for i in range(n):
        p0 = (t[i - 1] - (TAU if i == 0 else 0.0)) * rm, hr[i - 1][0]
        p1, p2 = (t[i] * rm, hr[i][0]), (t[i + 1] * rm, hr[i + 1][0])
        d0 = (p1[0] - p0[0], p1[1] - p0[1])
        d1 = (p2[0] - p1[0], p2[1] - p1[1])
        l0, l1 = math.hypot(*d0), math.hypot(*d1)
        if l0 > 1e-12 and l1 > 1e-12 and (d0[0] * d1[0] + d0[1] * d1[1]) / (l0 * l1) < CORNER_COS:
            hard[i] = True
    # the new columns' ends on the loop: s = position along it (edge index + fraction)
    cols = []
    for k in range(count):
        th = t[0] + ((base + step * k - t[0]) % TAU)
        i = next((j for j in range(n) if t[j] <= th <= t[j + 1] and t[j + 1] - t[j] > 1e-9), None)
        if i is None:
            return "This part of revolution can't be rebuilt. Its open end can't be followed all the way round."
        f = (th - t[i]) / (t[i + 1] - t[i])
        h = hr[i][0] + (hr[i + 1][0] - hr[i][0]) * f
        r = hr[i][1] + (hr[i + 1][1] - hr[i][1]) * f
        cols.append([i + f, th, c + a * h + r * (math.cos(th) * u + math.sin(th) * w), None])
    # a held vertex close to a column (in angle) is that column's end
    for k, col in enumerate(cols):
        near = [i for i in range(n) if hard[i] and
                abs(((t[i] - col[1] + math.pi) % TAU) - math.pi) < 0.35 * step and
                min(range(count), key=lambda q: abs(((t[i] - cols[q][1] + math.pi) % TAU) - math.pi)) == k]
        if near:
            i = min(near, key=lambda i: (loop[i].co - col[2]).length)
            col[0], col[3] = float(i), loop[i]
    # flat n-gons following the loop: each run of free vertices in them must go from a vertex
    # that stays to another one, else they stay
    follow = []
    changed = True
    while changed:
        changed = False
        follow = []
        for f in {f for i, v in enumerate(loop) if not hard[i] for f in v.link_faces
                  if f not in fset and f not in fan_faces}:
            vs = list(f.verts)
            ends_ok = all(not (vs[j] in lset and not hard[loop.index(vs[j])]) or
                          (vs[j - 1] in lset and vs[(j + 1) % len(vs)] in lset)
                          for j in range(len(vs)))
            if not ends_ok:
                for v in vs:
                    if v in lset:
                        hard[loop.index(v)] = True
                changed = True
                break
            follow.append(f)
    snapped = {col[3] for col in cols if col[3] is not None}
    entries = [(col[0], k, col[3] if col[3] is not None else col[2]) for k, col in enumerate(cols)]
    entries += [(float(i), None, loop[i]) for i in range(n) if hard[i] and loop[i] not in snapped]
    entries.sort(key=lambda x: x[0])
    return dict(entries=entries, fans=fans, n=n, t=t, hr=hr, col_th=[col[1] for col in cols], step=step,
                fan_faces=fan_faces, frame=(c, a, u, w),
                free=[v for i, v in enumerate(loop) if not hard[i]],
                held=[v for i, v in enumerate(loop) if hard[i]],
                follow=[dict(face=f, verts=list(f.verts), mat=f.material_index, smooth=f.smooth,
                             normal=f.normal.copy()) for f in follow],
                loop_verts=list(loop))


def _follows(f, v):
    """f is a flat n-gon whose outline goes straight on through v (an arc on its border)."""
    if len(f.verts) < 5:
        return False
    corner = next(l for l in f.loops if l.vert is v)
    if corner.calc_angle() < FOLLOW_ANGLE:
        return False
    n, c = f.normal, f.calc_center_median()
    size = max((x.co - c).length for x in f.verts)
    return n.length > 0.5 and all(abs((x.co - c).dot(n)) <= 1e-3 * size for x in f.verts)


def _follow_faces(bm, plan, chain):
    """The flat n-gons following the loop, made again on the new loop: each run of their old
    free vertices replaced by the chain's vertices between the same two kept ones."""
    loop = plan["loop_verts"]
    n = len(loop)
    idx = {v: i for i, v in enumerate(loop)}
    at = {v: j for j, (_, v) in enumerate(chain)}
    m = len(chain)
    made = []
    for rec in plan["follow"]:
        old, out, j = rec["verts"], [], 0
        k = len(old)
        while j < k:
            v = old[j]
            out.append(v)
            nxt = old[(j + 1) % k]
            if v in at and nxt in idx and nxt not in at:
                # a run of free vertices from v: up or down the loop, to the next kept vertex
                up = loop[(idx[v] + 1) % n] is nxt
                r = j + 1
                while old[r % k] not in at:
                    r += 1
                b = old[r % k]
                run, q = [], at[v]
                while True:
                    q = (q + (1 if up else -1)) % m
                    if chain[q][1] is b:
                        break
                    run.append(chain[q][1])
                    if len(run) > m:
                        return None
                out += run
                j = r
                continue
            j += 1
        out = [v for i, v in enumerate(out) if v is not out[i - 1]]
        if len(out) < 3 or len(set(out)) != len(out) or any(not v.is_valid for v in out):
            return None
        f = bm.faces.get(out) or bm.faces.new(out)
        f.normal_update()
        if f.normal.dot(rec["normal"]) < 0:
            f.normal_flip()
        f.material_index, f.smooth, f.select = rec["mat"], rec["smooth"], False
        made.append(f)
    return made


def _ragged_band(bm, plan, top):
    """Faces from the end ring (top, the new columns) to the ragged loop. Returns (faces, chain);
    chain: the loop's new vertices with their positions s along the old loop."""
    if plan.get("extra"):
        return _rows_band(bm, plan, top)
    entries = plan["entries"]
    chain, col_at = [], {}
    for s, k, x in entries:
        v = x if hasattr(x, "co") else bm.verts.new(x)
        chain.append((s, v))
        if k is not None:
            col_at[k] = len(chain) - 1
    m, count = len(chain), len(top)
    polys = []
    for k in range(count):
        k1 = (k + 1) % count
        j0, j1 = col_at[k], col_at[k1]
        pts = [chain[j0][1]]
        j = j0
        while j != j1:
            j = (j + 1) % m
            pts.append(chain[j][1])
        # the held vertices between two columns: fans of triangles from each column's top, the
        # first way round whose faces are all convex once unrolled (a step below a column)
        A, B = top[k], top[k1]
        polys += _gap_faces(plan, A, B, pts)
    # a triangle along a straight line (a step right below a column) joins its neighbour
    polys = _merge_slivers(polys)
    faces = []
    for vs in polys:
        f = bm.faces.get(vs)
        faces.append(f if f is not None else bm.faces.new(vs))
    return faces, chain


def _gap_faces(plan, A, B, pts):
    """Faces between two columns' tops A, B and the loop's vertices pts (from A's end to B's)."""
    m = len(pts) - 2
    if m == 0:
        return [[A, B, pts[1], pts[0]]]
    c, a, u, w = plan["frame"]
    d0 = A.co - c
    t0 = math.atan2(d0.dot(w), d0.dot(u))
    R = (d0 - a * d0.dot(a)).length

    def flat(v):
        d = v.co - c
        t = ((math.atan2(d.dot(w), d.dot(u)) - t0 + math.pi) % TAU) - math.pi
        return (t * R, d.dot(a))

    def signed(P):
        n = len(P)
        return sum(P[i][0] * P[(i + 1) % n][1] - P[(i + 1) % n][0] * P[i][1] for i in range(n))
    # every face turns the same way as the whole gap (else two of them overlap)
    whole = signed([flat(v) for v in [A, B] + pts[::-1]])

    def convex(poly):
        P = [flat(v) for v in poly]
        n = len(P)
        area = signed(P)
        if abs(area) < 1e-18 or area * whole < 0:
            return False
        for i in range(n):
            (x0, y0), (x1, y1), (x2, y2) = P[i - 1], P[i], P[(i + 1) % n]
            cr = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
            if cr * area < -1e-9 * abs(area):
                return False
        return True

    def build(j, quad):
        out = [[A, pts[i + 1], pts[i]] for i in range(j)]
        if quad:
            out.append([A, B, pts[j + 1], pts[j]])
            out += [[B, pts[i + 1], pts[i]] for i in range(j + 1, m + 1)]
        else:
            out.append([A, B, pts[j]])
            out += [[B, pts[i + 1], pts[i]] for i in range(j, m + 1)]
        return out
    def merged(faces):
        # neighbouring triangles joined into quads where they stay convex
        out = [list(p) for p in faces]
        i = 0
        while i < len(out) - 1:
            p, q = out[i], out[i + 1]
            if len(p) + len(q) == 6:
                shared = [v for v in p if v in q]
                if len(shared) == 2:
                    a0 = next(v for v in p if v not in q)
                    k = p.index(a0)
                    # p = a0, x, y with (x, y) shared; q holds y, x in reverse: insert q's other vertex
                    x, y = p[(k + 1) % 3], p[(k + 2) % 3]
                    b0 = next(v for v in q if v not in p)
                    cand = [a0, x, b0, y]
                    if convex(cand):
                        out[i:i + 2] = [cand]
                        continue
            i += 1
        return out
    near = sum(1 for v in pts[1:-1] if (v.co - A.co).length <= (v.co - B.co).length)
    for quad in (True, False):
        for j in sorted(range(m + 1 if quad else m + 2), key=lambda j: abs(j - near)):
            faces = build(j, quad)
            if all(convex(p) for p in faces):
                return merged(faces)
    return build(near, True)


def _merge_slivers(polys, min_sin=math.sin(math.radians(2))):
    out = [list(p) for p in polys]
    changed = True
    while changed:
        changed = False
        for p in out:
            if len(p) != 3:
                continue
            x, y, z = (q.co for q in p)
            e = [(y - x), (z - y), (x - z)]
            longest = max(range(3), key=lambda i: e[i].length)
            l1, l2 = e[(longest + 1) % 3], e[(longest + 2) % 3]
            if l1.length < 1e-12 or l2.length < 1e-12 or l1.cross(l2).length > min_sin * l1.length * l2.length:
                continue
            ea, eb = p[longest], p[(longest + 1) % 3]
            other = next((q for q in out if q is not p and any(
                {q[i], q[(i + 1) % len(q)]} == {ea, eb} for i in range(len(q)))), None)
            if other is None:
                continue
            apex = p[(longest + 2) % 3]
            i = next(i for i in range(len(other)) if {other[i], other[(i + 1) % len(other)]} == {ea, eb})
            other.insert(i + 1, apex)
            out.remove(p)
            changed = True
            break
    return out


def _ragged_fans(bm, plan, chain):
    """The fan triangles under the loop's new edges, each to the apex of the old edge it lies on."""
    n, fans = plan["n"], plan["fans"]
    m = len(chain)
    id_layer = bm.edges.layers.int.get(E_ID)
    for j in range(m):
        (s0, p), (s1, q) = chain[j], chain[(j + 1) % m]
        if s1 <= s0:
            s1 += n
        seg = int(math.floor((s0 + s1) / 2)) % n
        if seg not in fans:
            continue
        apex, mat, smooth, nrm = fans[seg]
        e = edge_between(p, q)
        if e is not None and len(e.link_faces) >= 2:
            continue        # still there (both its vertices are held)
        if not apex.is_valid:
            return False
        f = bm.faces.new([p, q, apex])
        if id_layer is not None:
            # the fan's edges from its apex lie almost along the plate's marked outline (the
            # edges to the held vertices): the Keeper would mark them; they stay unmarked
            for e in f.edges:
                if apex in e.verts and e[id_layer] == 0:
                    e[id_layer] = -1
        f.normal_update()
        if f.normal.dot(nrm) < 0:
            f.normal_flip()
        f.material_index = mat
        f.smooth = smooth
        f.select = False
    # old edges of the loop no face uses any more
    for v in plan["held"]:
        for e in [e for e in v.link_edges if not e.link_faces]:
            bm.edges.remove(e)
    return True


# ---------------------------------------------------------------------------
# Ragged end across several rows (a slanted cut): cells between the new columns and the
# partial rings, clipped by the loop
# ---------------------------------------------------------------------------

def _loop_at(plan, s):
    """Angle, height and radius at position s along the old loop."""
    n, t, hr = plan["n"], plan["t"], plan["hr"]
    i = min(int(math.floor(s)), n - 1)
    f = s - i
    return (t[i] + (t[i + 1] - t[i]) * f, hr[i][0] + (hr[i + 1][0] - hr[i][0]) * f,
            hr[i][1] + (hr[i + 1][1] - hr[i][1]) * f)


def _ragged_rows_plan(plan, loop, extra, h0):
    """A ragged end cut across several rows: the partial rings (h, r), from the end ring at
    height h0 outwards, meet the loop at new vertices (a free column end close to one in angle
    goes there). New loop vertices lie on the old loop's edges. Every entry gets its unrolled
    place: angle, height from the end ring. Returns an error or None."""
    n, hr, step, col_th = plan["n"], plan["hr"], plan["step"], plan["col_th"]
    sgn = 1.0 if extra[0][0] > h0 else -1.0
    ys = [(h - h0) * sgn for h, _ in extra]
    tol = 1e-6 * max(max(abs(h - h0) for h, _ in hr), max(r for _, r in hr))
    ly = [(h - h0) * sgn for h, _ in hr]
    if min(ly) <= tol:
        return "Select more of this part. The cut reaches its last whole ring."
    entries = {s: [k, x, None] for s, k, x in plan["entries"]}
    cross = []
    for i in range(n):
        y0, y1 = ly[i], ly[i + 1]
        for yr in ys:
            if abs(y0 - yr) <= tol:
                if float(i) in entries:
                    entries[float(i)][2] = yr
                else:
                    cross.append((float(i), loop[i].co.copy(), yr))
            elif (y0 - yr) * (y1 - yr) < 0 and abs(y1 - yr) > tol:
                f = (yr - y0) / (y1 - y0)
                cross.append((i + f, loop[i].co.lerp(loop[(i + 1) % n].co, f), yr))
    # new loop vertices on the old loop's edges (the cut stays where it is)
    for s, ent in entries.items():
        if not hasattr(ent[1], "co"):
            i = min(int(math.floor(s)), n - 1)
            ent[1] = loop[i].co.lerp(loop[(i + 1) % n].co, s - i)
    free_cols = {k: s for s, (k, x, _) in entries.items() if k is not None and not hasattr(x, "co")}
    for s, pos, yr in cross:
        th = _loop_at(plan, s)[0]
        near = [k for k in free_cols
                if abs(((col_th[k] - th + math.pi) % TAU) - math.pi) < 0.1 * step]
        if near:
            k = min(near, key=lambda k: abs(((col_th[k] - th + math.pi) % TAU) - math.pi))
            entries.pop(free_cols.pop(k))
            entries[s] = [k, pos, yr]
        elif s not in entries:
            entries[s] = [None, pos, yr]
    out = []
    for s in sorted(entries):
        k, x, y = entries[s]
        th, h, _ = _loop_at(plan, s)
        out.append((s, k, x, (h - h0) * sgn if y is None else y, th))
    plan.update(entries=out, extra=extra, ys=ys, tol=tol, loop=loop)
    return None


def _rows_band(bm, plan, top):
    """Faces from the end ring (top, the new columns) to the loop across the partial rings:
    each cell between two columns and two rings, in the unrolled picture (angle, height),
    clipped by the loop; a cell that isn't convex is cut into convex pieces."""
    c, a, u, w = plan["frame"]
    extra, col_th, tol = plan["extra"], plan["col_th"], plan["tol"]
    ys = [0.0] + plan["ys"]
    entries = plan["entries"]
    count, m = len(top), len(entries)
    chain, col_at = [], {}
    for j, (s, k, x, _, _) in enumerate(entries):
        chain.append((s, x if hasattr(x, "co") else bm.verts.new(x)))
        if k is not None:
            col_at[k] = j
    if len(col_at) != count:
        raise ValueError("a column has no end on the loop")
    made = {}

    def vert(tag):
        if tag[0] == "top":
            return top[tag[1]]
        if tag[0] == "chain":
            return chain[tag[1]][1]
        k, r = tag[1], tag[2]
        if (k, r) not in made:
            h, rad = extra[r - 1]
            th = col_th[k]
            made[(k, r)] = bm.verts.new(c + a * h + rad * (math.cos(th) * u + math.sin(th) * w))
        return made[(k, r)]

    def near(th, ref):
        return ref + ((th - ref + math.pi) % TAU) - math.pi

    # a column crossing a partial ring a hair beside where the loop meets that ring would leave a
    # needle between the two points: the column goes through the loop's vertex there
    alias = {}
    for j, (_, k, _, y, th) in enumerate(entries):
        r = next((r for r in range(1, len(ys)) if abs(ys[r] - y) <= tol), None) if k is None else None
        if r is not None:
            for kk in range(count):
                if abs(((col_th[kk] - th + math.pi) % TAU) - math.pi) < SNAP * plan["step"]:
                    alias[("col", kk, r)] = ("chain", j)

    polys = []
    for k in range(count):
        k1 = (k + 1) % count
        J = [col_at[k]]
        while J[-1] != col_at[k1]:
            J.append((J[-1] + 1) % m)
        X = [entries[J[0]][4]]
        for j in J[1:]:
            th = entries[j][4]
            while th < X[-1] - math.pi:
                th += TAU
            X.append(th)
        xk, xk1 = near(col_th[k], X[0]), near(col_th[k1], X[-1])
        rows_k = [r for r in range(1, len(ys)) if ys[r] < entries[J[0]][3] - tol]
        rows_k1 = [r for r in range(1, len(ys)) if ys[r] < entries[J[-1]][3] - tol]
        P = [(xk, 0.0, ("top", k)), (xk1, 0.0, ("top", k1))]
        P += [(xk1, ys[r], ("col", k1, r)) for r in rows_k1]
        P += [(X[i], entries[j][3], ("chain", j)) for i, j in reversed(list(enumerate(J)))]
        P += [(xk, ys[r], ("col", k, r)) for r in reversed(rows_k)]
        for r in range(len(ys)):
            q = _clip(P, ys[r], True, tol)
            if q is not None and r + 1 < len(ys):
                q = _clip(q, ys[r + 1], False, tol)
            if q is None:
                raise ValueError("the loop crosses a cell")
            q = [p for i, p in enumerate(q) if p[2] != q[i - 1][2]] if len(q) > 1 else q
            if len(q) < 3 or abs(_area(q)) <= tol * tol:
                continue
            pieces = [q]
            for line in ys[r:r + 2]:
                pieces = [z for pc in pieces for z in _split_on_line(pc, line, tol)]
            for pc in pieces:
                if len(pc) < 3 or abs(_area(pc)) <= tol * tol:
                    continue
                if any(_bridges(pc, line, tol) for line in ys[r:r + 2]):
                    raise ValueError("the loop goes up and down inside a cell")
                for piece in _convex_pieces(pc):
                    vs = [vert(alias.get(p[2], p[2])) for p in piece]
                    vs = [v for i, v in enumerate(vs) if v is not vs[i - 1]]
                    if len(set(vs)) == len(vs) >= 3:
                        polys.append(vs)
    faces = []
    for vs in polys:
        f = bm.faces.get(vs)
        faces.append(f if f is not None else bm.faces.new(vs))
    _split_outside(bm, plan["loop"], chain, set(faces))
    return faces, chain


def _split_outside(bm, loop, chain, new_faces):
    """New loop vertices on old loop edges that outside faces still use (a cap closing the cut):
    put into those faces, their UVs taken along the edge."""
    nl, lset = len(loop), set(loop)
    by_edge = {}
    for s, v in chain:
        i = int(math.floor(s))
        if s - i > 1e-9 and v not in lset:
            by_edge.setdefault(i % nl, []).append((s - i, v))
    uv_layers = list(bm.loops.layers.uv.values())
    for i in sorted(by_edge):
        a0, a1 = loop[i], loop[(i + 1) % nl]
        if not (a0.is_valid and a1.is_valid):
            continue        # free vertices, gone with their faces
        e = edge_between(a0, a1)
        if e is None:
            continue
        for f in [f for f in e.link_faces if f not in new_faces]:
            ls = list(f.loops)
            vs = [lp.vert for lp in ls]
            j = next(j for j in range(len(vs)) if {vs[j], vs[(j + 1) % len(vs)]} == {a0, a1})
            fwd = vs[j] is a0
            add = sorted(by_edge[i], key=lambda x: x[0], reverse=not fwd)
            l0, l1 = ls[j], ls[(j + 1) % len(ls)]
            uvs = [[lp[lay].uv.copy() for lay in uv_layers] for lp in ls]
            add_uv = [[l0[lay].uv.lerp(l1[lay].uv, x if fwd else 1.0 - x) for lay in uv_layers] for x, _ in add]
            g = bm.faces.new(vs[:j + 1] + [v for _, v in add] + vs[j + 1:], f)
            for lp, uv in zip(g.loops, uvs[:j + 1] + add_uv + uvs[j + 1:]):
                for lay, x in zip(uv_layers, uv):
                    lp[lay].uv = x
            g.select = f.select
            bm.faces.remove(f)
        if e.is_valid and not e.link_faces:
            bm.edges.remove(e)


def _split_on_line(P, line, tol):
    """A clipped cell whose part on one side of a ring line is in several pieces (the loop goes
    down past the line and up again inside the cell): Sutherland-Hodgman joins them by edges
    along the line. The points on the line, by angle, bound the pieces two by two: every edge
    along the line goes to its partner instead, and the cycles are the pieces."""
    P = list(P)
    spike = True
    while spike and len(P) > 3:
        # a point on the line reached and left along it on the same side: no area, dropped
        spike = False
        for i, p in enumerate(P):
            a, b = P[i - 1], P[(i + 1) % len(P)]
            if all(abs(z[1] - line) <= tol for z in (a, p, b)) and (a[0] - p[0]) * (b[0] - p[0]) > 0:
                del P[i]
                spike = True
                break
    on = [i for i, p in enumerate(P) if abs(p[1] - line) <= tol]
    if len(on) <= 2 or len(on) % 2 or not _bridges(P, line, tol):
        return [P]
    order = sorted(on, key=lambda i: P[i][0])
    partner = {}
    for a, b in zip(order[::2], order[1::2]):
        partner[a], partner[b] = b, a
    n = len(P)
    nxt = {}
    for i in range(n):
        j = (i + 1) % n
        nxt[i] = partner[i] if i in partner and j in partner else j
    pieces, seen = [], set()
    for i0 in range(n):
        if i0 in seen:
            continue
        cyc, i = [], i0
        while i not in seen:
            seen.add(i)
            cyc.append(P[i])
            i = nxt[i]
        if i != i0:
            return [P]      # not cycles: left as it was
        pieces.append(cyc)
    return pieces


def _bridges(P, line, tol):
    """Two edges of P along the height `line` overlap: pieces joined along the line."""
    segs = []
    for i in range(len(P)):
        p, q = P[i - 1], P[i]
        if abs(p[1] - line) <= tol and abs(q[1] - line) <= tol:
            segs.append(sorted((p[0], q[0])))
    return any(min(a[1], b[1]) - max(a[0], b[0]) > tol for k, a in enumerate(segs) for b in segs[k + 1:])


def _clip(P, line, above, tol):
    """The polygon P [(x, y, tag)] on one side of the height `line` (points on it are kept).
    Its edges only cross the line at points it already has: else None."""
    def inside(p):
        return p[1] >= line - tol if above else p[1] <= line + tol
    out = []
    for i in range(len(P)):
        p, q = P[i - 1], P[i]
        pin, qin = inside(p), inside(q)
        if qin:
            if not pin and abs(q[1] - line) > tol:
                return None
            out.append(q)
        elif pin and abs(p[1] - line) > tol:
            return None
    return out


def _area(P):
    n = len(P)
    return sum(P[i][0] * P[(i + 1) % n][1] - P[(i + 1) % n][0] * P[i][1] for i in range(n)) / 2


def _is_convex(P):
    area = _area(P)
    if abs(area) < 1e-18:
        return False
    n = len(P)
    for i in range(n):
        (x0, y0), (x1, y1), (x2, y2) = P[i - 1][:2], P[i][:2], P[(i + 1) % n][:2]
        cr = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        if cr * area < -1e-9 * abs(area):
            return False
    return True


def _convex_pieces(P):
    """P itself if convex, else ear-clipped triangles joined again where they stay convex."""
    if _is_convex(P):
        return [P]
    pts = list(P) if _area(P) > 0 else list(P)[::-1]
    tris = _ear_clip(list(pts))
    between = {}
    if tris is None or any(abs(_area(t)) <= 1e-6 * max((t[i][0] - t[i - 1][0]) ** 2 + (t[i][1] - t[i - 1][1]) ** 2
                                                         for i in range(3)) for t in tris):
        # points in a straight line along the cell's side (a cut ending a hair beyond a column, a
        # column along a step of the cut) block every ear or leave a flat triangle: clipped
        # without them, put back on their side afterwards
        red = _drop_straight(pts)
        tris = _ear_clip(list(red)) if len(red) >= 3 else None
        if tris is None:
            raise ValueError("a cell can't be cut into convex pieces")
        pos = [next(k for k, q in enumerate(pts) if q is p) for p in red]
        for k, p in enumerate(red):
            i0, i1 = pos[k], pos[(k + 1) % len(red)]
            mid, i = [], (i0 + 1) % len(pts)
            while i != i1:
                mid.append(pts[i])
                i = (i + 1) % len(pts)
            if mid:
                between[(id(p), id(red[(k + 1) % len(red)]))] = mid
    # neighbouring triangles joined where the result stays convex
    out = [list(t) for t in tris]
    joined = True
    while joined:
        joined = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                p, q = out[i], out[j]
                for s in range(len(p)):
                    e0, e1 = p[s], p[(s + 1) % len(p)]
                    if e1 in q and e0 in q and q[(q.index(e1) + 1) % len(q)] is e0:
                        t = q.index(e0)
                        cand = p[:s + 1] + [q[(t + 1 + z) % len(q)] for z in range(len(q) - 2)] + p[s + 1:]
                        if _is_convex(cand):
                            out[i] = cand
                            del out[j]
                            joined = True
                        break
                if joined:
                    break
            if joined:
                break
    if between:
        out = [[z for k, p in enumerate(pc) for z in [p] + between.get((id(p), id(pc[(k + 1) % len(pc)])), [])]
               for pc in out]
    return out


def _ear_clip(pts):
    """Triangles of the polygon pts (counter-clockwise) by ear clipping, None if it gets stuck."""
    tris = []
    while len(pts) > 3:
        n = len(pts)
        for i in range(n):
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
            cr = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if cr <= 0:
                continue
            tri = [a, b, c]
            if any(_in_triangle(p, tri) for p in pts if p not in tri):
                continue
            tris.append(tri)
            del pts[i]
            break
        else:
            return None
    tris.append(pts)
    return tris


def _drop_straight(pts):
    """pts without the points lying straight between their neighbours."""
    out = list(pts)
    scale = max(max(abs(p[0]) for p in pts), max(abs(p[1]) for p in pts), 1e-12)
    k = 0
    while k < len(out) and len(out) > 3:
        a, b, c = out[k - 1], out[k], out[(k + 1) % len(out)]
        cr = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        dot = (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1])
        if abs(cr) <= 1e-12 * scale * scale and dot > 0:
            del out[k]
            k = max(k - 1, 0)
        else:
            k += 1
    return out


def _in_triangle(p, tri):
    (x0, y0), (x1, y1), (x2, y2) = tri[0][:2], tri[1][:2], tri[2][:2]
    d1 = (p[0] - x1) * (y0 - y1) - (x0 - x1) * (p[1] - y1)
    d2 = (p[0] - x2) * (y1 - y2) - (x1 - x2) * (p[1] - y2)
    d3 = (p[0] - x0) * (y2 - y0) - (x2 - x0) * (p[1] - y0)
    return min(d1, d2, d3) > 0 or max(d1, d2, d3) < 0
