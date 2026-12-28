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

"""General engine, a part turned around one axis with details cut into it (slot, hexagon, Torx, flat).

The turned surfaces become a true regular polygon at every height, the same angles everywhere, and
the details follow it: each of their flat faces is cut again, in its own plane, where it now meets
the polygon.

  read    the axis from the normals, the turned faces, their rings (r, h) joined into profiles, and
          the rims: the borders of the turned faces, cut into chains, one per face beside
  place   the rings on the new columns: flat facets
  trace   every chain drawn again on the facets: the plane of the face beside, facet after facet. A
          vertex where an edge of the detail ends slides along that edge. The other points are where
          a new line meets the rim: nothing else is left on it
  build   the facets cut along the rims, the faces beside given their new outline
"""

import math

import bmesh
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

from .core import TAU, edge_between, elem_key, keep_open, ordered
from .engine import Look
from .engine_field import DEBUG, Refuse, _surface, corner_normals
from .grid import collapse_tiny_edges, tiny_edges
from .recess import RECESS_KEY, _circle2d, revolution_clip_setup
from .revolution import _angles_frame, _axis_candidates, profile_runs
from .safety import _restore, guarded

MEETS = 0.03            # sine: a normal closer than this to a plane through the axis meets it
BEND = math.radians(0.5) # between two faces of a round surface beside, at least
ROUND = math.radians(30) # and at most
FLAT = 0.9999           # cosine: faces across the axis are flat faces beside, not turned ones
CLOSE = 0.1             # of a segment: a new line nearer than this to a corner of a detail is badly placed
CARVED_ERR = "Try another number of sides. The details of this part can't follow this one."
FEW_ERR = "Use more sides. A detail of this part would sit inside one face, or pass its outline."


class Few(Refuse):
    """Too few sides for a detail."""


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------

def _smooth_patches(faces, normals):
    """The faces joined where the normals go on over the edge, the largest first."""
    left, out = set(faces), []
    for f0 in faces:
        if f0 not in left:
            continue
        left.discard(f0)
        part, stack = [], [f0]
        while stack:
            f = stack.pop()
            part.append(f)
            for e in f.edges:
                for g in e.link_faces:
                    if g in left and all(normals[f.index, v.index].dot(normals[g.index, v.index]) > 0.9994
                                         for v in e.verts):
                        left.discard(g)
                        stack.append(g)
        out.append(part)
    return sorted(out, key=lambda p: -sum(f.calc_area() for f in p))


def _axes(faces, normals):
    """[(point, direction)] the curved faces may turn around."""
    curved = [f for f in faces if any(normals[f.index, f.verts[0].index].dot(normals[f.index, v.index]) < 0.99999
                                      for v in f.verts)]
    out = []
    for part in _smooth_patches(curved, normals)[:8]:
        if len(part) < 3:
            continue
        P = np.array([v.co[:] for f in part for v in f.verts])
        N = np.array([normals[f.index, v.index][:] for f in part for v in f.verts])
        try:
            kind, c, a = _surface(P, N)
        except (Refuse, np.linalg.LinAlgError):
            continue
        if kind == "turn" and not any(abs(a.dot(b)) > 0.99999 and (c - d).cross(b).length < 1e-4 * (P.max() - P.min())
                                      for d, b in out):
            out.append((c, a.normalized()))
    return out


def _turned(faces, normals, c, a):
    """The faces turned around the axis: every normal meets it, and they do turn."""
    on = set()
    for f in faces:
        flat = True
        for v in f.verts:
            n, d = normals[f.index, v.index], v.co - c
            rad = d - a * d.dot(a)
            flat = flat and abs(n.dot(a)) > FLAT
            if rad.length > 1e-9 and abs(n.dot(a.cross(rad))) > MEETS * rad.length:
                break
        else:
            if not flat:
                on.add(f)
    # one narrow flat face looking at the axis (the end of a slot) isn't a turned surface
    out, seen = set(), set()
    for f0 in faces:
        if f0 not in on or f0 in seen:
            continue
        part, stack = [], [f0]
        seen.add(f0)
        while stack:
            f = stack.pop()
            part.append(f)
            for e in f.edges:
                for g in e.link_faces:
                    if g in on and g not in seen:
                        seen.add(g)
                        stack.append(g)
        ns = [normals[f.index, v.index] for f in part for v in f.verts]
        if min(ns[0].dot(n) for n in ns) < 0.9998:
            out.update(part)
    return out


class _Chain:
    """A stretch of a rim along one face beside (None: open border), between two vertices where an edge
    of the detail ends. verts: the old ones, in the direction that has the turned surface on its left."""

    def __init__(self, face, verts, closed):
        self.face, self.verts, self.closed = face, verts, closed
        self.ring = None        # index of the ring it lies along
        self.keep = 0.0         # side of the face's plane the turned surface is on
        self.points = None      # the new points, ends included


class Carved:
    """The part as it is: axis, turned faces, rings, profiles, rims."""

    def __init__(self, bm, normals, sel, c, a, on, known=None):
        self.bm = bm
        self.normals = normals
        self.c, self.a = c, a
        self.faces = [f for f in sel if f in on]
        self.flats = []         # the flat faces across the axis taken with them (_widened)
        self.sel = set(sel)
        self.on = on
        self.u, self.w = _angles_frame(self.a)
        self.verts = ordered({v for f in self.faces for v in f.verts})
        self.pos = {v: self.rh(v.co) for v in self.verts}
        self.size = max(max(r for r, _ in self.pos.values()),
                        max(h for _, h in self.pos.values()) - min(h for _, h in self.pos.values()))
        self.tol = 3e-4 * self.size
        self._rims()
        self.known = known
        if known:
            self._known_rings(known)
        else:
            self._rings()
            self.runs = [(i, lo, hi, [q[:2] for q in self.rows[i][lo:hi + 1]]) for i, lo, hi in self.rounded()]
        if all(ch.ring is not None for ch in self.chains) and not self.guide:
            raise Refuse("nothing cuts it")

    def rh(self, p):
        d = p - self.c
        h = d.dot(self.a)
        return (d - self.a * h).length, h

    def angle(self, p):
        d = p - self.c
        return math.atan2(d.dot(self.w), d.dot(self.u))

    def at(self, r, h, t):
        return self.c + self.a * h + (self.u * math.cos(t) + self.w * math.sin(t)) * r

    def _rims(self):
        """The borders of the turned faces as loops of chains."""
        on = self.on
        out = {}                # vertex -> its border loop going out
        for f in self.faces:
            for l in f.loops:
                if any(g not in on for g in l.edge.link_faces) or l.edge.is_boundary:
                    if l.vert in out:
                        raise Refuse("a rim that touches itself")
                    if len(l.edge.link_faces) > 2:
                        raise Refuse("an edge of more than two faces")
                    out[l.vert] = l
        self.guide = {}         # vertex -> the edge of the detail that ends there
        for v in out:
            es = [e for e in v.link_edges if not any(f in on for f in e.link_faces)]
            if len(es) > 1:
                raise Refuse("several edges of a detail end at one point")
            if es:
                self.guide[v] = es[0]
        self.rim = set(out)
        self.loops, left = [], dict.fromkeys(ordered(out))
        while left:
            v0 = next((v for v in left if v in self.guide), next(iter(left)))
            loop, v = [], v0
            while v in left:
                del left[v]
                loop.append(v)
                v = out[v].link_loop_next.vert
            if v is not v0:
                raise Refuse("a rim that isn't closed")
            beside = [next((g for g in out[v].edge.link_faces if g not in on), None) for v in loop]
            chains, start = [], [i for i, v in enumerate(loop) if v in self.guide]
            n = len(loop)
            if not start:
                if len(set(beside)) > 1:
                    raise Refuse("faces beside that only touch")
                chains.append(_Chain(beside[0], loop, True))
            for k, i in enumerate(start):
                j = start[(k + 1) % len(start)]
                m = (j - i) % n or n
                idx = [(i + q) % n for q in range(m + 1)]
                if len({beside[q] for q in idx[:-1]}) > 1:
                    raise Refuse("faces beside that only touch")
                chains.append(_Chain(beside[i], [loop[q] for q in idx], False))
            self.loops.append(chains)
        self.out = out
        self.chains = [ch for loop in self.loops for ch in loop]

    def _rings(self):
        """The rings (r, h), those that follow each other joined into profiles."""
        tol, pos = self.tol, self.pos
        clusters, cell = [], {}
        for v in self.verts:
            r, h = pos[v]
            i, j = round(r / tol / 2), round(h / tol / 2)
            hit = next((k for x in (i - 1, i, i + 1) for y in (j - 1, j, j + 1) for k in cell.get((x, y), ())
                        if abs(clusters[k][0][0] - r) < tol and abs(clusters[k][0][1] - h) < tol), None)
            if hit is None:
                hit = len(clusters)
                clusters.append([(r, h), []])
                cell.setdefault((i, j), []).append(hit)
            clusters[hit][1].append(v)
        of = {v: k for k, (_, vs) in enumerate(clusters) for v in vs}
        along = [0.0] * len(clusters)   # how far around rim edges run along the ring
        for ch in self.chains:
            vs = ch.verts + ch.verts[:1] if ch.closed else ch.verts
            for p, q in zip(vs, vs[1:]):
                if of[p] == of[q]:
                    along[of[p]] += abs((self.angle(q.co) - self.angle(p.co) + math.pi) % TAU - math.pi)
        most = max(len(vs) for _, vs in clusters)
        rings, self.ring_of = [], {}
        for k, ((r, h), vs) in enumerate(clusters):
            inner = [v for v in vs if v not in self.rim]
            pole = r < tol
            if pole and not inner or not pole and along[k] < math.pi and (not inner or len(vs) < min(3, most)):
                continue        # (the arc at the end of a slot's floor is no ring)
            for v in vs:
                self.ring_of[v] = len(rings)
            m = len(vs)
            rings.append(dict(r=0.0 if pole else math.fsum(pos[v][0] for v in vs) / m,
                              h=math.fsum(pos[v][1] for v in vs) / m, verts=vs))
        self.rings = rings
        for ch in self.chains:
            ks = {self.ring_of.get(v) for v in ch.verts}
            if len(ks) == 1 and None not in ks and rings[min(ks)]["r"] > 0 and \
                    (ch.closed or len(ch.verts) > 2 or self._runs_along(ch)):
                ch.ring = ks.pop()
        self._full_rings()
        # which rings follow each other
        near = {k: set() for k in range(len(rings))}
        for f in self.faces:
            ks = {self.ring_of[v] for v in f.verts if v in self.ring_of}
            for i in ks:
                near[i] |= ks - {i}

        def gap(i, j):
            return math.hypot(rings[i]["r"] - rings[j]["r"], rings[i]["h"] - rings[j]["h"])
        # (a face that skips a ring: the long way goes)
        for i, j in sorted(((i, j) for i in near for j in near[i] if i < j), key=lambda e: -gap(*e)):
            if any(gap(i, k) < gap(i, j) and gap(k, j) < gap(i, j) for k in near[i] & near[j]):
                near[i].discard(j)
                near[j].discard(i)
        if any(len(n) > 2 for n in near.values()):
            raise Refuse("rings that don't follow each other")
        self.profiles, seen = [], set()
        for k in sorted(near, key=lambda k: len(near[k])):
            if k in seen:
                continue
            if len(near[k]) == 2:
                raise Refuse("a profile that closes on itself")
            path = [k]
            seen.add(k)
            while True:
                nxt = [j for j in sorted(near[path[-1]]) if j not in seen]
                if not nxt:
                    break
                path.append(nxt[0])
                seen.add(nxt[0])
            self.profiles.append(path)
        self._ends()
        last = {p[end] for p, hid in zip(self.profiles, self.past) for end in (0, -1) if not hid[end]}
        for ch in self.chains:
            if ch.ring not in last:
                ch.ring = None      # beside a ring in the middle: a detail that stops at that height

    def _known_rings(self, known):
        """The rings of a part changed here before: its profile is known, also where a detail hides it."""
        self.sides, self.base0, self.runs = [known["sides"]], known["base"], known["runs"]
        step = TAU / known["sides"]
        self.rings, self.ring_of, self.rows, self.profiles = [], {}, [], []
        last = set()
        for prof in known["rows"]:
            rows = []
            for r, h in prof:
                vs = []
                for v in self.verts:
                    x, y = self.pos[v]
                    if abs(y - h) < self.tol and v not in self.ring_of:
                        t = (self.angle(v.co) - known["base"]) % step - step / 2
                        if abs(x - r * math.cos(step / 2) / math.cos(t)) < self.tol:
                            vs.append(v)
                if not vs:
                    rows.append((r, h, None))
                    continue
                k = len(self.rings)
                self.ring_of.update(dict.fromkeys(vs, k))
                vs.sort(key=lambda v: self.angle(v.co) % TAU)
                whole = len(vs) > 2 and all(edge_between(v, vs[i - 1]) is not None for i, v in enumerate(vs))
                self.rings.append(dict(r=r, h=h, verts=vs, full=known["sides"] if whole else 0,
                                       corners=[known["base"] + j * step for j in range(known["sides"])]))
                rows.append((r, h, k))
            self.rows.append(rows)
            self.profiles.append([k for _, _, k in rows if k is not None])
            last |= {rows[0][2], rows[-1][2]} - {None}
        for ch in self.chains:
            ks = {self.ring_of.get(v) for v in ch.verts}
            if len(ks) == 1 and ks <= last and self.rings[min(ks)]["r"] > 0 and \
                    (ch.closed or len(ch.verts) > 2 or self._runs_along(ch)):
                ch.ring = ks.pop()

    def _runs_along(self, ch):
        """A chain of one edge follows the ring, rather than crossing a hidden part of it (the middle of
        a slot's side): the faces on the other side of it are flat across the axis, or there are none."""
        return ch.face is None or abs(ch.face.normal.dot(self.a)) > FLAT

    def _full_rings(self):
        """Marks the rings that go all the way round, and how many sides they have."""
        self.sides = []
        for r in self.rings:
            r["full"] = 0
            if r["r"] <= 0 or len(r["verts"]) < 3:
                continue
            ts = sorted((self.angle(v.co) % TAU, i) for i, v in enumerate(r["verts"]))
            vs = [r["verts"][i] for _, i in ts]
            m = len(vs)
            linked = sum(edge_between(vs[i - 1], vs[i]) is not None for i in range(m))
            if linked < m:
                continue
            # its corners: the points of a detail on a straight side aren't
            turn = []
            for i in range(m):
                d0, d1 = vs[i].co - vs[i - 1].co, vs[(i + 1) % m].co - vs[i].co
                turn.append(d0.angle(d1, 0.0))
            big = sorted(turn)[-max(1, m // 4)]
            corners = [ts[i][0] for i in range(m) if turn[i] > 0.3 * big]
            r["full"], r["corners"] = len(corners), corners
        self.sides = [r["full"] for r in self.rings if r["full"]]
        if not self.sides:
            self.sides = [n for n in map(self._cut_ring, self.rings) if n]

    def _cut_ring(self, r):
        """The sides a ring would have all the way round, when a detail right across the part leaves none
        whole: its lines are as far apart as in a whole one, and no opening is as wide as a quarter turn."""
        vs = sorted(r["verts"], key=lambda v: self.angle(v.co) % TAU)
        if r["r"] <= 0 or len(vs) < 5:
            return 0
        gaps, opened = [], []
        for v, w in zip(vs, vs[1:] + vs[:1]):
            gap = (self.angle(w.co) - self.angle(v.co)) % TAU
            (gaps if edge_between(v, w) is not None else opened).append(gap)
        if not gaps or not opened or max(opened) > 0.24 * TAU:
            return 0
        n = round(TAU / sorted(gaps)[len(gaps) // 2])
        even = sum(abs(g - TAU / n) < 0.03 * TAU / n for g in gaps)
        return n if n >= 3 and even >= 0.6 * len(gaps) else 0

    def dividers(self):
        """The ends of the lines that only cut a flat ring in two."""
        on = {v for ch in self.chains if ch.ring is not None and not ch.closed for v in (ch.verts[0], ch.verts[-1])}
        out = set()
        for v in on & set(self.guide):
            e = self.guide[v]
            w = e.other_vert(v)
            if w in on and self.guide.get(w) is e and len(e.link_faces) == 2 and \
                    e.link_faces[0].normal.dot(e.link_faces[1].normal) > FLAT:
                out.add(v)
        return out

    def count(self):
        """The sides of the part now: those of most of its whole rings."""
        return max(set(self.sides), key=lambda n: (self.sides.count(n), n)) if self.sides else None

    def base(self, count):
        """The angle of the part's own columns, when it has `count` sides at even angles, else None."""
        if self.known:
            return self.base0 if count == self.sides[0] else None
        step = TAU / count
        for r in self.rings:
            if r["full"] == count:
                x = sum(math.cos(t * count) for t in r["corners"]), sum(math.sin(t * count) for t in r["corners"])
                base = math.atan2(x[1], x[0]) / count
                if all(abs((t - base + step / 2) % step - step / 2) < 0.02 * step for t in r["corners"]):
                    return base
        return None

    def _ends(self):
        """The profile goes on past its last ring where the details cut what comes next: up to the axis
        on a dome, straight on otherwise. self.rows: per profile, its rings as [(r, h, ring or None)]."""
        rings, pos, ring_of = self.rings, self.pos, self.ring_of
        path_of = {k: i for i, p in enumerate(self.profiles) for k in p}
        pts = [[(rings[k]["r"], rings[k]["h"]) for k in p] for p in self.profiles]
        past = {}
        for f in self.faces:
            free = [pos[v] for v in f.verts if v not in ring_of]
            if not free:
                continue
            ks = sorted({ring_of[v] for v in f.verts if v in ring_of})
            for q in free:
                if ks:
                    i = path_of[ks[0]]
                else:
                    i = min(range(len(pts)), key=lambda i: min(math.hypot(q[0] - x, q[1] - y) for x, y in pts[i]),
                            default=None)
                    if i is None:
                        raise Refuse("no ring")
                p, tol = pts[i], 3 * self.tol
                if len(p) == 1:
                    if math.hypot(q[0] - p[0][0], q[1] - p[0][1]) > tol:
                        past.setdefault((i, 1), []).append(q)
                    continue
                for end, (e, b) in enumerate(((p[0], p[1]), (p[-1], p[-2]))):
                    if self.profiles[i][-end] in ks or not ks:
                        d = (e[0] - b[0], e[1] - b[1])
                        if (q[0] - e[0]) * d[0] + (q[1] - e[1]) * d[1] > tol * math.hypot(*d) and \
                                min(range(len(p)), key=lambda k: math.hypot(q[0] - p[k][0], q[1] - p[k][1])) \
                                == (len(p) - 1 if end else 0):
                            past.setdefault((i, end), []).append(q)
        self.rows, self.hidden, self.past = [], [], []
        for i, path in enumerate(self.profiles):
            self.past.append([past.get((i, 0)), past.get((i, 1))])
            rows = [(rings[k]["r"], rings[k]["h"], k) for k in path]
            hid = [None, None]
            for end in (1, 0):
                more = past.get((i, end))
                if not more:
                    continue
                own = [q[:2] for q in (rows if end else rows[::-1])]
                q, hid[end] = self._go_on(own, more)
                rows.insert(len(rows) if end else 0, (*q, None))
            if len(rows) < 2:
                raise Refuse("a surface of one ring")
            self.rows.append(rows)
            self.hidden.append(hid)

    def _go_on(self, own, more):
        """Where the profile `own` ends, `more` being what is seen of it past its last ring:
        ((r, h), circle or None)."""
        e = own[-1]
        far = max(more, key=lambda q: math.hypot(q[0] - e[0], q[1] - e[1]))
        inward = far[0] < e[0] - self.tol
        if inward:
            # a rounded end: the arc the last rings and these points are on
            for start in range(max(0, len(own) - 6), len(own)):
                fit = [Vector((*q, 0.0)) for q in own[start:] + sorted(more, key=lambda q: -q[0])]
                circ = _circle2d(fit) if len(fit) >= 3 else None
                if circ and circ[2] < 1e3 * self.size and \
                        all(abs(math.hypot(q.x - circ[0], q.y - circ[1]) - circ[2]) < 0.004 * circ[2] for q in fit) \
                        and circ[2] ** 2 > circ[0] ** 2:
                    k = math.sqrt(circ[2] ** 2 - circ[0] ** 2)
                    h = min((circ[1] + k, circ[1] - k), key=lambda y: abs(y - far[1]))
                    return (0.0, h), circ
        t = 1.5
        q = (e[0] + (far[0] - e[0]) * t, e[1] + (far[1] - e[1]) * t)
        if inward:
            # straight on to the axis
            t = e[0] / (e[0] - far[0])
            q = (0.0, e[1] + (far[1] - e[1]) * t)
        return q, None

    def rounded(self):
        """[(profile, first row, last row)] the rounded parts of the profiles."""
        return [(i, lo, hi) for i, rows in enumerate(self.rows)
                for lo, hi in profile_runs([Vector((r, h, 0.0)) for r, h, _ in rows])]

    def profile_count(self):
        """The segments of the rounded profile now. The ones hidden in a detail count too."""
        if self.known:
            return self.known["shown"] or None
        best = None
        for i, lo, hi, _ in self.runs:
            rows, n = self.rows[i], hi - lo
            ends = [k for k in (lo, hi) if rows[k][2] is None]
            seen = [math.dist(rows[k][:2], rows[k + 1][:2]) for k in range(lo, hi) if k not in ends and k + 1 not in ends]
            if ends and seen:
                k = ends[0]
                last = math.dist(rows[k][:2], rows[k + 1 if k == lo else k - 1][:2])
                n = len(seen) + max(1, round(last * len(seen) / math.fsum(seen)))
            best = max(best or 0, n)
        return best

    def resampled(self, segments):
        """(rows, runs) with `segments` in every rounded part."""
        out, runs = [], []
        if not self.runs:
            raise Refuse("no rounded profile")
        for i, rows in enumerate(self.rows):
            new, last = [], 0
            for _, lo, hi, shape in (x for x in self.runs if x[0] == i):
                pts = [Vector((*q, 0.0)) for q in shape]
                circ = _circle2d(pts) if len(pts) >= 3 else None
                if circ and max(abs((p - Vector((circ[0], circ[1], 0))).length - circ[2]) for p in pts) < 0.004 * circ[2]:
                    x, y, r = circ
                    a0, a1 = (math.atan2(p.y - y, p.x - x) for p in (pts[0], pts[-1]))
                    da = (a1 - a0 + math.pi) % TAU - math.pi
                    mid = [(x + r * math.cos(a0 + da * k / segments), y + r * math.sin(a0 + da * k / segments))
                           for k in range(1, segments)]
                else:
                    mid = [(p.x, p.y) for p in keep_open(pts, segments)[1:-1]]
                new += rows[last:lo + 1] + [(*q, None) for q in mid]
                runs.append((i, len(new) - 1 - len(mid), len(new), shape))
                last = hi
            out.append(new + rows[last:])
        return out, runs


# ---------------------------------------------------------------------------
# Place and trace
# ---------------------------------------------------------------------------

class _Point:
    """A vertex to come: where, and the old vertex it takes over (the end of a detail's edge)."""
    __slots__ = ("co", "vert")

    def __init__(self, co, vert=None):
        self.co, self.vert = co, vert


class Plan:
    """The part with `count` sides, the first column at angle `base`: facets, rims, new faces."""

    def __init__(self, part, count, base, rows):
        self.s, self.count, self.base, self.rows = part, count, base, rows
        self.step = TAU / count
        self.sharp = 1.0        # the sharpest edge left between a facet and a flat face that cuts it
        self.grid = {}
        self.facets, self.sharing = [], {}
        self.flat = {}          # band across the axis -> a flat face it was
        self.row_of = {}
        for i, prof in enumerate(rows):
            for k, (r, h, ring) in enumerate(prof):
                if ring is not None:
                    self.row_of[ring] = (i, k)
                for j in range(count):
                    if r > 1e-9 or j == 0:
                        self.grid[i, k, j] = _Point(part.at(r, h, base + j * self.step))
            for k in range(len(prof) - 1):
                self._band(i, k, prof)
        self.extras = {}        # edge -> [(place along it, point)]: ends of edges of the faces beside
        self.chords = {}        # facet -> [[points]] with their places on its outline
        for ch in part.chains:
            ch.points = None
        self.on_columns = self._dividers()
        self.ends = {}          # vertex where an edge of a detail ends -> (point, facet or None, edge, place)
        for ch in part.chains:
            if ch.ring is not None and not ch.closed:
                for v in (ch.verts[0], ch.verts[-1]):
                    if v not in self.ends:
                        self.ends[v] = self._on_ring(ch.ring, v)
        for v in part.guide:
            if v not in self.ends:
                self.ends[v] = self._on_facet(v)
        for loop in part.loops:
            self._trace(loop)
        self._assemble()

    # -- facets

    def key(self, i, k, j):
        return (i, k, j % self.count) if (i, k, 1) in self.grid else (i, k, 0)

    def _band(self, i, k, prof):
        """The facets between two rows, turned like the old faces there."""
        s, n = self.s, self.count
        (r0, h0, _), (r1, h1, _) = prof[k], prof[k + 1]
        out = Vector((h1 - h0, r0 - r1))        # (r, h) normal, for a band whose corners go k, k+1
        if out.length < 1e-12:
            raise Refuse("two rings at one place")
        same = self._same_way(i, k, (r0, h0), (r1, h1), out)
        for j in range(n):
            keys = [self.key(i, k, j), self.key(i, k, j + 1), self.key(i, k + 1, j + 1), self.key(i, k + 1, j)]
            keys = [x for q, x in enumerate(keys) if x != keys[q - 1]]
            if len(keys) < 3:
                raise Refuse("two poles")
            if not same:
                keys.reverse()
            P = [self.grid[x].co for x in keys]
            nrm = (P[1] - P[0]).cross(P[-1] - P[0])
            if nrm.length < 1e-20:
                raise Refuse("a facet without area")
            f = len(self.facets)
            self.facets.append(dict(keys=keys, normal=nrm.normalized(), P=P, band=(i, k)))
            for q in range(len(keys)):
                e = self.edge(keys[q], keys[(q + 1) % len(keys)])
                self.sharing.setdefault(e, []).append((f, q))

    @staticmethod
    def edge(x, y):
        return (x, y) if x <= y else (y, x)

    def _same_way(self, i, k, p, q, out):
        """True when the corners k, k + 1 turn like the old faces around there."""
        s = self.s
        flat = next((f for f in s.flats if max(abs(s.rh(f.verts[0].co)[1] - x[1]) for x in (p, q)) < s.tol), None)
        if flat is not None:
            self.flat[i, k] = flat
            return out.y * flat.normal.dot(s.a) > 0
        memo = s.__dict__.setdefault("ways", {})
        if i not in memo:
            memo[i] = []
            rings = set(s.profiles[i])
            for f in s.faces:
                if any(s.ring_of.get(v) in rings for v in f.verts):
                    m = f.calc_center_median()
                    d = m - s.c
                    rad = (d - s.a * d.dot(s.a)).normalized()
                    nn = sum((s.normals[f.index, v.index] for v in f.verts), Vector())
                    memo[i].append((s.rh(m), Vector((nn.dot(rad), nn.dot(s.a))).normalized()))
        mid = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
        near = sorted(memo[i], key=lambda x: math.hypot(x[0][0] - mid[0], x[0][1] - mid[1]))[:6]
        if not near:
            raise Refuse("a band without faces")
        # corners p(j), p(j+1), q(j+1): normal = tangent x (q - p), tangent x radius = -axis, x axis = radius
        return sum(n.dot(out) for _, n in near) > 0

    # -- where the edges of the details end now

    def _dividers(self):
        """The dividers of the part that can go to the nearest columns, both ends to the same one."""
        s = self.s
        out, taken = set(), {}
        for v in ordered(s.dividers()):
            w = s.guide[v].other_vert(v)
            t = [round((s.angle(x.co) - self.base) / self.step) % self.count for x in (v, w)]
            if t[0] == t[1]:
                taken.setdefault((s.ring_of[v], t[0]), []).append(v)
        for vs in taken.values():
            if len(vs) == 1:
                out.add(vs[0])
        return {v for v in out if s.guide[v].other_vert(v) in out}

    def _on_ring(self, ring, v):
        """The end of a detail's edge on a ring: (point, None, edge of the grid, place along it)."""
        s = self.s
        i, k = self.row_of[ring]
        e = s.guide[v]
        d = (e.other_vert(v).co - v.co).normalized()
        t = (s.angle(v.co) - self.base) / self.step
        if v in self.on_columns:
            j = round(t)
            x, y = self.key(i, k, j), self.key(i, k, j + 1)
            ed = self.edge(x, y)
            return _Point(self.grid[x].co.copy(), v), None, ed, 0.0 if x == ed[0] else 1.0
        best = None
        for j in {math.floor(t) + q for q in (-1, 0, 1)}:
            x, y = self.key(i, k, j), self.key(i, k, j + 1)
            p, q = self.grid[x].co, self.grid[y].co
            m = q - p
            nrm = d.cross(m)
            if nrm.length < 1e-6 * m.length:
                continue
            w = p - v.co
            along = w.cross(d).dot(nrm) / nrm.length_squared     # on the ring's edge
            slide = w.cross(m).dot(nrm) / nrm.length_squared     # on the detail's edge
            hit = p + m * along
            if -1e-6 <= along <= 1 + 1e-6 and (hit - (v.co + d * slide)).length < 3 * s.tol and \
                    (best is None or abs(slide) < best[0] - 1e-9 * s.size):
                best = (abs(slide), hit, x, y, min(max(along, 0.0), 1.0))
        if best is None or best[0] > 0.7 * s.size:
            raise Few("the end of an edge misses its ring")
        _, hit, x, y, at = best
        snap = 1e-5 * s.size / max((self.grid[x].co - self.grid[y].co).length, 1e-12)
        ed = self.edge(x, y)
        if x != ed[0]:
            at = 1 - at
        return _Point(hit, v), None, ed, 0.0 if at < snap else 1.0 if at > 1 - snap else at

    def _on_facet(self, v):
        """The end of a detail's edge on the facets, along its own line: (point, facet, None, None)."""
        s = self.s
        e = s.guide[v]
        d = (e.other_vert(v).co - v.co).normalized()
        best = None
        for f, F in enumerate(self.facets):
            dn = d.dot(F["normal"])
            if abs(dn) < 1e-4:
                continue
            t = (F["P"][0] - v.co).dot(F["normal"]) / dn
            if best is not None and abs(t) >= abs(best[0]) or abs(t) > 0.7 * s.size:
                continue
            p = v.co + d * t
            if self._holds(F, p):
                best = (t, f, p)
        if best is None:
            raise Few("the end of an edge misses the facets")
        return _Point(best[2], v), best[1], None, None

    def _holds(self, F, p):
        """True when p is on facet F."""
        P, m, tol = F["P"], len(F["P"]), 1e-7 * self.s.size ** 2
        return abs((p - P[0]).dot(F["normal"])) < 1e-6 * self.s.size and \
            all((P[(q + 1) % m] - P[q]).cross(p - P[q]).dot(F["normal"]) > -tol for q in range(m))

    # -- the rims on the facets

    def _trace(self, loop):
        """One rim: its chains one after the other, the facets it crosses cut along it."""
        pieces = []             # (facet, [points]), in order; a piece starts and ends on the outline
        cur = None              # the piece under way
        first = None            # its start, when the rim starts inside a facet
        for ch in loop:
            if ch.ring is not None:
                self._along_ring(ch)
                continue
            if ch.face is None:
                raise Refuse("an open border that is no ring")
            plane = self._plane(ch)
            if ch.closed:
                self._closed(ch, plane, pieces)
                continue
            p0, f0, e0, t0 = self.ends[ch.verts[0]]
            p1, f1, e1, t1 = self.ends[ch.verts[-1]]
            if f0 is None:
                f0, q = self.sharing[e0][0]
                cur = [f0, [p0], (q, t0 if self.facets[f0]["keys"][q] == e0[0] else 1 - t0), None]
            elif cur is None:
                cur = [f0, [p0], None, None]
                first = cur
            ch.points = [p0]
            f = cur[0]
            if self._through(self.facets[f], plane, ch)[1] is None:
                # right on the line between two facets: the other one
                f = next((g for g, F in enumerate(self.facets) if g != f and self._holds(F, p0.co)
                          and self._through(F, plane, ch)[1]), f)
                if len(cur[1]) == 1:
                    cur[0] = f
            for _ in range(4 * self.count + len(self.facets)):
                F = self.facets[f]
                d, exit_ = self._through(F, plane, ch)
                here = cur[1][-1].co
                inside = f == f1 or f1 is not None and self._holds(F, p1.co)
                if f1 is None:
                    inside = any(self.edge(F["keys"][q], F["keys"][(q + 1) % len(F["keys"])]) == e1
                                 for q in range(len(F["keys"])))
                if inside and (p1.co - here).dot(d) > -1e-7 * self.s.size and (exit_ is None or (exit_[1] - p1.co).dot(d)
                                                                               > -1e-6 * self.s.size):
                    break
                if exit_ is None:
                    raise Few("a rim that leaves the facets")
                q, co, t = exit_
                f, cur = self._cross(F, f, q, co, t, ch, cur, pieces)
            else:
                raise Few("a rim that never comes back")
            cur[1].append(p1)
            ch.points.append(p1)
            if f1 is None:
                keys = self.facets[f]["keys"]
                q = next(q for q in range(len(keys)) if self.edge(keys[q], keys[(q + 1) % len(keys)]) == e1)
                cur[3] = (q, t1 if keys[q] == e1[0] else 1 - t1)
                pieces.append(cur)
                cur = None
        if cur is not None:
            if first is None or cur is first:
                raise Few("a detail inside one facet")
            if cur[0] != first[0]:
                raise Refuse("a rim that doesn't meet itself")
            pieces.remove(first) if first in pieces else None
            pieces.append([cur[0], cur[1][:-1] + first[1], cur[2], first[3]])
        for f, pts, start, stop in pieces:
            self.chords.setdefault(f, []).append((start[0] + start[1], stop[0] + stop[1], pts))

    def _cross(self, F, f, q, co, t, ch, cur, pieces):
        """From one facet to the next over edge q."""
        e = self.edge(F["keys"][q], F["keys"][(q + 1) % len(F["keys"])])
        nxt = [x for x in self.sharing[e] if x[0] != f]
        if not nxt:
            raise Few("a rim that leaves the turned surface")
        p = _Point(co)
        cur[1].append(p)
        cur[3] = (q, t)
        pieces.append(cur)
        ch.points.append(p)
        g, q2 = nxt[0]
        return g, [g, [p], (q2, 1 - t), None]

    def _plane(self, ch):
        f = ch.face
        p0, n = f.calc_center_median(), f.normal.copy()
        if n.length < 0.5 or max(abs((v.co - p0).dot(n)) for v in f.verts) > 1e-3 * self.s.size:
            raise Refuse("a face beside that isn't flat")
        if not ch.keep:
            side = 0.0
            vs = ch.verts + ch.verts[:1] if ch.closed else ch.verts
            for x, y in zip(vs, vs[1:]):
                t = self.s.out[x].face
                nn = (self.s.normals[t.index, x.index] + self.s.normals[t.index, y.index])
                side += nn.cross(y.co - x.co).dot(n)
            ch.keep = 1.0 if side > 0 else -1.0
        return p0, n

    def _through(self, F, plane, ch):
        """The way the rim goes on facet F, and where it leaves it: (direction, (edge, point, place))."""
        p0, n = plane
        d = F["normal"].cross(n)
        if d.length < 1e-6:
            raise Refuse("a facet in the plane of a detail")
        if F["normal"].cross(d).dot(n) * ch.keep < 0:
            d = -d
        P, m = F["P"], len(F["P"])
        side = [(p - p0).dot(n) for p in P]
        best = None
        for q in range(m):
            x, y = side[q], side[(q + 1) % m]
            if (x >= 0) != (y >= 0):
                t = x / (x - y)
                co = P[q].lerp(P[(q + 1) % m], t)
                along = co.dot(d)
                if best is None or along > best[0]:
                    best = (along, (q, co, t))
        return d.normalized(), best and best[1]

    def _closed(self, ch, plane, pieces):
        """A rim along one face, all the way round."""
        p0, n = plane
        v = ch.verts[0]
        best = None
        for f, F in enumerate(self.facets):
            side = [(p - p0).dot(n) for p in F["P"]]
            if min(side) < 0 <= max(side):
                m = sum(F["P"], Vector()) / len(F["P"])
                if best is None or (m - v.co).length < best[0]:
                    best = ((m - v.co).length, f)
        if best is None:
            raise Few("a face beside that misses the facets")
        start = f = best[1]
        d, exit_ = self._through(self.facets[f], plane, ch)
        ch.points = []
        cur = [f, [], None, None]
        first = cur
        for _ in range(4 * self.count + len(self.facets)):
            q, co, t = exit_
            f, cur = self._cross(self.facets[f], f, q, co, t, ch, cur, pieces)
            if f == start:
                break
            exit_ = self._through(self.facets[f], plane, ch)[1]
            if exit_ is None:
                raise Few("a rim that leaves the facets")
        else:
            raise Few("a rim that never comes back")
        pieces.remove(first)
        pieces.append([start, cur[1] + first[1], cur[2], first[3]])

    def _along_ring(self, ch):
        """A stretch of rim along a ring: the ring's corners between its two ends."""
        i, k = self.row_of[ch.ring]
        x, y = self.key(i, k, 0), self.key(i, k, 1)
        # the way round: the facet on this ring has it on its outline, turned surface on the left
        shared = self.sharing[self.edge(x, y)]
        if len(shared) != 1:
            raise Refuse("a border in the middle of the turned surface")
        f, q = shared[0]
        way = 1 if self.facets[f]["keys"][q] == x else -1
        n = self.count
        if ch.closed:
            ch.points = [self.grid[self.key(i, k, way * j)] for j in range(n)]
            return
        ends = []
        for v in (ch.verts[0], ch.verts[-1]):
            p, _, e, t = self.ends[v]
            j = e[0][2]
            if {e[0][2], e[1][2]} == {0, n - 1} and n > 2:
                j, t = n - 1, 1 - t
            ends.append((way * (j + t), p))
            self.extras.setdefault(e, {})[id(p)] = (t if j == e[0][2] else 1 - t, p)
        (s0, p0), (s1, p1) = ends
        if ch.verts[0] is ch.verts[-1]:
            s1 = s0 + n
        while s1 <= s0 + 1e-9:
            s1 += n
        # (more than the ring they had: they crossed)
        a0, a1 = self.s.angle(ch.verts[0].co), self.s.angle(ch.verts[-1].co)
        was = (way * (a1 - a0)) % TAU
        if ch.verts[0] is not ch.verts[-1] and abs((s1 - s0) * self.step - was) > 0.6 * TAU:
            raise Few("two edges that crossed")
        ch.points = [p0] + [self.grid[self.key(i, k, way * j)]
                            for j in range(math.floor(s0 + 1e-9) + 1, math.ceil(s1 - 1e-9))] + [p1]
        self._weld_corner(p0, s0, i, k, way)
        self._weld_corner(p1, s1, i, k, way)

    def _weld_corner(self, p, s, i, k, way):
        """The end of a detail's edge right on a corner of the ring: one point."""
        if abs(s - round(s)) < 1e-9:
            self.grid[self.key(i, k, way * round(s))] = p

    # -- the new faces

    def _outline(self, f):
        """[(place, point)] around facet f: corners and the ends of edges on its sides."""
        F = self.facets[f]
        keys, m = F["keys"], len(F["keys"])
        out = []
        for q in range(m):
            x, y = keys[q], keys[(q + 1) % m]
            out.append((float(q), self.grid[x], x))
            e = self.edge(x, y)
            for t, p in sorted(self.extras.get(e, {}).values(), key=lambda z: z[0]):
                if 0 < t < 1:
                    out.append((q + (t if x == e[0] else 1 - t), p, None))
        return sorted(out, key=lambda z: z[0])

    def _assemble(self):
        """self.polys: the facets kept, those a rim crosses cut along it."""
        self.polys, state = [], {}
        for f, chords in self.chords.items():
            around, m = self._outline(f), len(self.facets[f]["keys"])
            left, kept = list(range(len(chords))), set()
            while left:
                poly, c = [], left[0]
                while c in left:
                    left.remove(c)
                    _, stop, pts = chords[c]
                    poly += pts
                    c = min(range(len(chords)), key=lambda k: (chords[k][0] - stop) % m)
                    span = (chords[c][0] - stop) % m
                    for place, p, key in sorted(around, key=lambda z: (z[0] - stop) % m):
                        if 1e-9 < (place - stop) % m < span - 1e-9:
                            poly.append(p)
                            if key is not None:
                                kept.add(key)
                self.polys.append((f, poly))
            for q, key in enumerate(self.facets[f]["keys"]):
                if any(min((q - x) % m, (x - q) % m) < 1e-9 for c in chords for x in c[:2]):
                    continue        # a rim right through this corner
                if state.setdefault(key, key in kept) != (key in kept):
                    raise Few("a corner on both sides of a rim")
        # the facets no rim crosses: like the corners they share with the others
        rest = [f for f in range(len(self.facets)) if f not in self.chords]
        again = True
        while again:
            again = False
            for f in rest:
                known = {state[x] for x in self.facets[f]["keys"] if x in state}
                if len(known) > 1:
                    raise Few("a facet half in a detail")
                if known and any(x not in state for x in self.facets[f]["keys"]):
                    for x in self.facets[f]["keys"]:
                        state[x] = min(known)
                    again = True
        for f in rest:
            if state.get(self.facets[f]["keys"][0], True):
                self.polys.append((f, [p for _, p, _ in self._outline(f)]))
        self.state = state
        self._welded()

    def _welded(self):
        """Points a hair apart are one; then the quality of the new faces (self.worst: the smallest of
        shortest side / size and smallest corner)."""
        tiny = 1e-6 * self.s.size
        polys, self.worst = [], 1.0
        same = {}

        def rep(p):
            while id(p) in same:
                p = same[id(p)]
            return p
        for f, poly in self.polys:
            for p, q in zip(poly, poly[1:] + poly[:1]):
                p, q = rep(p), rep(q)
                if p is not q and (p.co - q.co).length < tiny:
                    if q.vert is not None and p.vert is not None:
                        raise Few("two corners of a detail at one point")
                    if q.vert is not None:
                        p, q = q, p
                    same[id(q)] = p
        for f, poly in self.polys:
            poly = [rep(p) for p in poly]
            poly = [p for k, p in enumerate(poly) if p is not poly[k - 1]]
            if len(poly) < 3:
                continue
            if len({id(p) for p in poly}) != len(poly):
                raise Few("a face that touches itself")
            n = self.facets[f]["normal"]
            area = sum((poly[k].co - poly[0].co).cross(poly[k + 1].co - poly[0].co).dot(n) for k in range(1, len(poly) - 1))
            if area <= 1e-10 * self.s.size ** 2:
                raise Few("a face turned over")
            for k, p in enumerate(poly):
                x, y = poly[k - 1].co - p.co, poly[(k + 1) % len(poly)].co - p.co
                self.worst = min(self.worst, x.length / self.s.size * 20, y.angle(x, 0.0))
            polys.append((f, poly))
        self.polys = polys
        self.rep = rep


def _openings(part):
    """[(first angle, last angle)] where a detail opens the outline, on the widest rings: two points of
    the ring that follow each other without an edge between them."""
    out = []
    most = max(r["r"] for r in part.rings)
    for r in part.rings:
        if r["full"] or r["r"] < 0.9 * most:
            continue
        vs = sorted(r["verts"], key=lambda v: part.angle(v.co) % TAU)
        out += [(t0, t0 + (part.angle(v1.co) - t0) % TAU) for v0, v1 in zip(vs, vs[1:] + vs[:1])
                for t0 in [part.angle(v0.co)] if v0 in part.rim and v1 in part.rim and edge_between(v0, v1) is None]
    return out


def _bases(part, count):
    """The angles to try for the first column, the best first. A detail that opens the outline comes out
    through the middle of a side; when it is wider than a side, or that would leave a line right beside
    one of its corners, the lines fall where they are the furthest from its corners. Without an opening:
    on the ends of the edges of the faces beside, then like the part's own columns."""
    own = part.base(count)
    if own is not None and count == part.count():
        return [own]
    step = TAU / count
    marks = [part.angle(v.co) for v in part.guide]
    on_ring = {v for ch in part.chains if ch.ring is not None for v in (ch.verts[0], ch.verts[-1]) if v in part.guide}
    sides = [part.angle(v.co) for v in part.guide if v not in on_ring]
    opened, lines = _openings(part), part.dividers()
    old = min((t for r in part.rings if r["full"] for t in r["corners"]),
              key=lambda t: abs((t + math.pi / 4) % (math.pi / 2) - math.pi / 4), default=0.0)
    wide = sorted({round((lo + hi) / 2, 5) for lo, hi in opened})
    cands = [m + step / 2 for m in wide] + [m for m in wide] + [m + step / 4 for m in wide]
    cands += [part.angle(v.co) for v in ordered(on_ring)][:8] + [old, old + step / 2, old + step / 4, old + 3 * step / 4]

    def off(t, base):
        return abs((t - base + step / 2) % step - step / 2) / step

    def score(k):
        base = cands[k]
        near = min((off(t, base) for t in sides), default=0.5)
        inside = sum(math.floor((hi - base) / step) - math.floor((lo - base) / step) for lo, hi in opened)
        ends = [off(part.angle(v.co), base) for v in on_ring - lines]
        return (near < CLOSE, inside, any(1e-3 < x < CLOSE for x in ends), sum(x > 1e-3 for x in ends),
                sum(off(part.angle(v.co), base) > 1e-3 for v in lines), k)
    out = []
    for k in sorted(range(len(cands)), key=score):
        if not any(off(cands[k], b) < 1e-3 for b in out):
            out.append(cands[k])
    return out[:6]


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def _away(p, a, b):
    """The distance from p to the segment a b."""
    d = b - a
    t = (p - a).dot(d) / max(d.length_squared, 1e-30)
    return (p - a - d * min(max(t, 0.0), 1.0)).length


def _build(bm, part, plan):
    """The change (inside guarded)."""
    rep = plan.rep
    beside = ordered({ch.face for ch in part.chains if ch.face is not None})
    look = Look(part.faces)
    chains = {}                 # (face, first old vertex in the face's own direction) -> chain
    for ch in part.chains:
        if ch.face is not None:
            chains[ch.face, ch.verts[-1]] = ch
    outlines = []
    for f in beside:
        own = {v for ch in part.chains if ch.face is f for v in ch.verts}
        closed = next((ch for ch in part.chains if ch.face is f and ch.closed), None)
        if closed:
            pts = [rep(p) for p in reversed(closed.points)]
            if len(own) != len(f.verts):
                raise Refuse("a face with two outlines")
        else:
            pts = []
            for l in f.loops:
                v = l.vert
                if v in part.guide and (v in own or v in plan.ends):
                    pts.append(rep(plan.ends[v][0]))
                elif v not in own:
                    pts.append(v)
                ch = chains.get((f, v))
                if ch is not None and any(g in part.on for g in l.edge.link_faces):
                    pts += [rep(p) for p in reversed(ch.points[1:-1])]
        pts = [p for k, p in enumerate(pts) if p is not pts[k - 1]]
        outlines.append((f, pts, f.normal.copy(), f.material_index, f.smooth, f.select))
    old = {v for f in part.faces + beside for v in f.verts}
    # the marks of each rim, for its new edges: too far from the old ones for the Keeper at low counts
    weights = list(bm.edges.layers.float.values())

    def marks_of(edges):
        return [(e.verts[0].co.copy(), e.verts[1].co.copy(), e.smooth, e.seam, [e[w] for w in weights]) for e in edges]

    def mark(e, olds):
        m = (e.verts[0].co + e.verts[1].co) / 2
        *_, e.smooth, e.seam, vals = min(olds, key=lambda x: _away(m, x[0], x[1]))
        for w, x in zip(weights, vals):
            e[w] = x
    marks = [marks_of(e for e in f.edges if any(g in part.on for g in e.link_faces)) for f in beside]
    # and of each ring between two turned faces, by its height
    rings = [(part.rh(x[0])[1], x) for x in marks_of(
        e for e in ordered({e for f in part.on for e in f.edges}) if len(e.link_faces) == 2 and
        all(g in part.on for g in e.link_faces) and
        part.ring_of.get(e.verts[0], -1) == part.ring_of.get(e.verts[1], -2))]
    # a facet leans up to half a side more than the round surface did where a flat face cuts it
    beside_dots = [f.normal.dot(g.normal) for f in beside for e in f.edges for g in e.link_faces if g in part.on]
    lean = math.acos(max(-1.0, min(1.0, min(beside_dots, default=1.0)))) + math.pi / plan.count
    flats = {f: (f.material_index, f.smooth, f.select) for f in part.flats}
    bmesh.ops.delete(bm, geom=part.faces + beside, context="FACES_ONLY")
    made = {}

    def V(p):
        if not isinstance(p, _Point):
            return p
        if id(p) not in made:
            if p.vert is not None:
                p.vert.co = p.co
                made[id(p)] = p.vert
            else:
                made[id(p)] = bm.verts.new(p.co)
        return made[id(p)]
    new = [bm.faces.new([V(p) for p in poly]) for _, poly in plan.polys]
    level = {}
    for f, (k, _) in zip(new, plan.polys):
        f.normal_update()
        f.material_index, f.smooth, f.select = look.mat, look.smooth, True
        was = plan.flat.get(plan.facets[k]["band"])
        if was is not None:
            f.material_index, f.smooth, f.select = flats[was]
            level.setdefault(plan.facets[k]["band"], []).append(f)
    plan.area = math.fsum(f.calc_area() for f in new if not any(f in fs for fs in level.values()))
    turned = set(new)
    for e in ordered({e for f in new for e in f.edges}):
        if len(e.link_faces) == 2:
            h0, h1 = (part.rh(v.co)[1] for v in e.verts)
            olds = [x for h, x in rings if abs(h - h0) < part.tol] if abs(h0 - h1) < part.tol else ()
            if olds:
                mark(e, olds)
    for (_, pts, normal, mat, smooth, picked), rim in zip(outlines, marks):
        if len(pts) < 3:
            continue
        f = bm.faces.new([V(p) for p in pts])
        f.material_index, f.smooth = mat, smooth
        f.select = picked
        f.normal_update()
        if picked:
            new.append(f)
        if f.normal.dot(normal) < 0:
            raise Refuse("a face beside turned over")
        for e in f.edges if rim else ():
            if any(g in turned for g in e.link_faces):
                mark(e, rim)
        for d in [f.normal.dot(g.normal) for e in f.edges for g in e.link_faces if g in turned]:
            if d >= math.cos(min(lean, 0.95 * math.pi)) - 1e-3:
                plan.sharp = min(plan.sharp, d)
    wire = list({e for v in old if v.is_valid for e in v.link_edges if not e.link_faces})
    if wire:
        bmesh.ops.delete(bm, geom=ordered(wire), context="EDGES")
    loose = [v for v in old if v.is_valid and not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=ordered(loose), context="VERTS")
    new = [f for f in new if f.select]
    for fs in level.values():
        picked = fs[0].select
        got = _one_flat(bm, part, fs)
        new = [f for f in new if f.is_valid] + (got if picked else [])
    for f in new:
        f.select_set(True)
    return True


def _one_flat(bm, part, faces):
    """The facets of a flat ring joined into two halves, as they were. Returns them."""
    group = {f: k for k, f in enumerate(faces)}
    inner = [e for e in ordered({e for f in faces for e in f.edges}) if all(f in group for f in e.link_faces)
             and len(e.link_faces) == 2]
    if len(inner) < 3:
        return faces
    way = {e: part.angle((e.verts[0].co + e.verts[1].co) / 2) for e in inner}
    a0 = way[inner[0]]
    left, out = len(faces), []
    # (the two lines that stay face each other)
    for e in sorted(inner, key=lambda e: round(abs(math.cos(way[e] - a0)), 4)):
        i, j = (group[f] for f in e.link_faces)
        if i == j or left <= 2 or sum({group[f] for f in x.link_faces} == {i, j} for x in inner) > 1:
            continue
        for f in faces:
            if group[f] == j:
                group[f] = i
        left -= 1
        out.append(e)
    ends = {v for e in out for v in e.verts}
    side = {}                   # group -> an edge that stays, the face on its other side
    for f in faces:
        for e in f.edges:
            if e not in inner and group[f] not in side:
                side[group[f]] = e, next((g for g in e.link_faces if g is not f), None)
    sides = list(side.values())
    if len(sides) != len(set(group.values())):
        return faces
    bmesh.ops.dissolve_edges(bm, edges=out, use_verts=False, use_face_split=False)
    kept = [next(f for f in e.link_faces if f is not g) for e, g in sides]
    for v in ordered(v for v in ends if v.is_valid):
        if len(v.link_edges) == 2 and len(v.link_faces) == 2:
            x, y = (e.other_vert(v).co - v.co for e in v.link_edges)
            if x.angle(y, 0.0) > math.pi - 1e-3:
                bmesh.utils.vert_dissolve(v)
    return kept


def _widened(part):
    """The part with the flat faces across the axis that join two of its rings taken as turned ones: with
    few sides, a detail that stopped before such a ring goes past it. None without any."""
    flats, seen = [], set()
    for ch in part.chains:
        g = ch.face
        if ch.ring is None or g is None or g in seen or abs(g.normal.dot(part.a)) < FLAT:
            continue
        group, stack = {g}, [g]
        while stack:
            for e in stack.pop().edges:
                for x in e.link_faces:
                    if x not in group and x not in part.on and abs(x.normal.dot(part.a)) > FLAT and \
                            abs((x.verts[0].co - g.verts[0].co).dot(part.a)) < part.tol:
                        group.add(x)
                        stack.append(x)
        seen |= group
        rings = [c.ring for c in part.chains if c.face in group and c.ring is not None]
        if len(set(rings)) == 2:
            flats.append((ordered(group), sorted(set(rings))))
    if not flats:
        return None
    more = [f for fs, _ in flats for f in fs]
    normals = dict(part.normals)
    normals.update({(f.index, v.index): f.normal.copy() for f in more for v in f.verts})
    known = part.known
    if known:
        known = dict(known)
        profs = [[list(rows), [r[1:] for r in part.runs if r[0] == i]] for i, rows in enumerate(part.rows)]

        def turned(p):
            m = len(p[0]) - 1
            return [p[0][::-1], [(m - hi, m - lo, shape[::-1]) for lo, hi, shape in p[1][::-1]]]
        for _, (x, y) in flats:
            i = next((i for i, p in enumerate(profs) if x in (p[0][0][2], p[0][-1][2])), None)
            j = next((j for j, p in enumerate(profs) if y in (p[0][0][2], p[0][-1][2])), None)
            if i is None or j is None or i == j:
                return None
            p, q = profs[i], profs[j]
            p = p if p[0][-1][2] == x else turned(p)
            q = q if q[0][0][2] == y else turned(q)
            m = len(p[0])
            profs = [z for k, z in enumerate(profs) if k not in (i, j)]
            profs.append([p[0] + q[0], p[1] + [(lo + m, hi + m, shape) for lo, hi, shape in q[1]]])
        known["rows"] = [[q[:2] for q in p[0]] for p in profs]
        known["runs"] = [(i, *r) for i, p in enumerate(profs) for r in p[1]]
    sel = ordered(part.sel | set(more))
    try:
        out = Carved(part.bm, normals, sel, part.c, part.a, part.on | set(more), known)
    except Refuse as why:
        if DEBUG:
            print("engine_carved: widened,", why)
        return None
    out.flats, out.sel = more, part.sel
    return out


# ---------------------------------------------------------------------------
# The change
# ---------------------------------------------------------------------------

def _to_join(bm, on, sel):
    """The edges to take out so that every flat face of the details an exporter cut in triangles or strips
    is one: their lines would hold points on the rim for nothing. (A list per face of the selection, a list
    per face around it: there only the lines that end on the rim, the rest isn't part of the change.)"""
    near = {g for f in on for e in f.edges for g in e.link_faces if g not in on}
    near |= {g for f in near for e in f.edges for g in e.link_faces if g not in on}
    uvs = bm.loops.layers.uv.values()
    tol = 1e-4 * max((max(v.co[k] for f in on for v in f.verts) - min(v.co[k] for f in on for v in f.verts))
                     for k in range(3))

    def goes_on(e, f, g):
        if e.seam or f.material_index != g.material_index or f.select != g.select or f.normal.dot(g.normal) < 0.999:
            return False
        if max(abs((v.co - e.verts[0].co).dot(f.normal)) for v in g.verts) > tol:
            return False
        for l in e.link_loops:
            for o in e.link_loops:
                m = o if o.vert is l.vert else o.link_loop_next
                if any((l[uv].uv - m[uv].uv).length > 1e-4 for uv in uvs):
                    return False
        return True
    seen, groups, around = set(), [], []
    for f0 in ordered(near):
        if f0 in seen:
            continue
        seen.add(f0)
        part, stack = [], [f0]
        while stack:
            f = stack.pop()
            part.append(f)
            for e in f.edges:
                if len(e.link_faces) == 2:
                    g = e.link_faces[0] if e.link_faces[1] is f else e.link_faces[1]
                    if g not in seen and g not in on and goes_on(e, f, g):
                        seen.add(g)
                        stack.append(g)
        if len(part) < 2:
            continue
        inner = {e for f in part for e in f.edges if all(g in part for g in e.link_faces)}
        vs, es = {v for f in part for v in f.verts}, {e for f in part for e in f.edges}
        if len(vs) - len(es) + len(part) != 1:
            continue            # (a ring of them can't be one face)
        if part[0] in sel:
            groups.append(ordered(inner))
        else:
            ends = {e for e in inner if any(g in on for v in e.verts for g in v.link_faces)}
            if ends:
                around.append(ordered(ends))
    return groups, around


def _held(part):
    """True when geometry that isn't part of the change holds a rim: a round surface of something larger than
    this part, not selected. A flat face follows in its own plane, with the edges that end on the rim, and so
    do the walls of a recess, which belong to the part."""

    most = max(r for r, _ in part.pos.values())
    hs = [h for _, h in part.pos.values()]
    lo, hi, tol = min(hs), max(hs), 3 * part.tol
    fine = set()
    for g in ordered({ch.face for ch in part.chains if ch.face is not None and ch.face not in part.sel}):
        if g in fine or not any(
                x is not g and x not in part.on and BEND < x.normal.angle(g.normal, 0.0) < ROUND
                for e in g.edges for x in e.link_faces):
            continue
        seen, stack = {g}, [g]
        while stack:
            f = stack.pop()
            for v in f.verts:
                r, h = part.rh(v.co)
                if r > most + tol or not lo - tol <= h <= hi + tol:
                    return True
            for e in f.edges:
                for x in e.link_faces:
                    if x not in seen and x not in part.on:
                        seen.add(x)
                        stack.append(x)
            if len(seen) > 2000:
                return True
        fine |= seen
    return False


def _elsewhere(part):
    """True when a selected face isn't linked to the turned ones."""
    seen, stack = set(part.faces), list(part.faces)
    while stack:
        for e in stack.pop().edges:
            for g in e.link_faces:
                if g not in seen:
                    seen.add(g)
                    stack.append(g)
    return not part.sel <= seen


def _part_turn(part):
    """True when a piece of the selection that touches no other one only turns a part of the way round: it has
    its own number of segments, not the sides of the rest."""
    left = set(part.sel)
    while left:
        stack = [left.pop()]
        ks, turned = set(), False
        while stack:
            f = stack.pop()
            turned |= f in part.on
            ks |= {part.ring_of[v] for v in f.verts if v in part.ring_of}
            for v in f.verts:
                for g in v.link_faces:
                    if g in left:
                        left.discard(g)
                        stack.append(g)
        if turned and not any(part.rings[k]["full"] or part._cut_ring(part.rings[k]) for k in ks):
            return True
    return False


def _more_round(part):
    """True when another round surface is selected past what this one encloses: it would keep its own number.
    (The curved walls of a recess are details.)"""
    most = max(r for r, _ in part.pos.values()) + 3 * part.tol
    hs = [h for _, h in part.pos.values()]
    lo, hi = min(hs) - 3 * part.tol, max(hs) + 3 * part.tol
    for f in part.sel - part.on:
        if any(r > most or not lo <= h <= hi for r, h in (part.rh(v.co) for v in f.verts)):
            ns = [part.normals.get((f.index, v.index)) for v in f.verts]
            if None not in ns and min(ns[0].dot(n) for n in ns) < 0.9999:
                return True
    return False


def _round_beside(part):
    """True when a face beside, not selected, is turned around the same axis: its columns hold the rim."""
    near = {ch.face for ch in part.chains if ch.face is not None and ch.face not in part.sel}
    near = {f for f in near if all((f.index, v.index) in part.normals for v in f.verts)}    # (not a joined one)
    return bool(near and _turned(ordered(near), part.normals, part.c, part.a))


def remember(me, part, plan, runs, area, shown):
    """Keeps on the mesh what this change made, before what earlier ones did to other parts of it: what a
    detail hides, or an outline of four sides, can't be read back from the faces. shown: the segments of its
    rounded profile, with the ones a detail hides. A list of numbers, each part starting with its length."""
    profs = []                  # (first row, rows): a flat ring isn't one of its surfaces
    where = {}
    for i, rows in enumerate(plan.rows):
        cuts = [0] + [k + 1 for k in range(len(rows) - 1) if (i, k) in plan.flat] + [len(rows)]
        for lo, hi in zip(cuts, cuts[1:]):
            where.update({(i, k): (len(profs), k - lo) for k in range(lo, hi)})
            profs.append(rows[lo:hi])
    runs = [(where[i, lo][0], where[i, lo][1], where[i, hi][1], shape) for i, lo, hi, shape in runs]
    rec = [plan.count, plan.base, *part.c, *part.a, area, shown or 0, len(profs)]
    for rows in profs:
        rec += [len(rows)] + [x for r, h, _ in rows for x in (r, h)]
    rec.append(len(runs))
    for i, lo, hi, shape in runs:
        rec += [i, lo, hi, len(shape)] + [x for q in shape for x in q]
    out = [float(len(rec))] + [float(x) for x in rec]
    for old in _remembered(me)[:20]:
        if abs(old["a"].dot(part.a)) < 0.9999 or (old["c"] - part.c).cross(part.a).length > part.tol:
            out += [float(len(old["rec"]))] + old["rec"]
    me[RECESS_KEY] = out


def _remembered(me):
    """What `remember` kept, the last change first."""
    data, out, at = list(me.get(RECESS_KEY, [])), [], 0
    while len(data) > 2 and at < len(data):
        rec = data[at + 1:at + 1 + int(data[at])]
        at += 1 + int(data[at])
        it = iter(rec)

        def some(n):
            return [next(it) for _ in range(int(n))]

        def pairs(n):
            q = some(2 * n)
            return list(zip(q[::2], q[1::2]))
        try:
            sides, base = some(2)
            c, a = Vector(some(3)), Vector(some(3))
            area, shown, n = some(3)
            rows = [pairs(next(it)) for _ in range(int(n))]
            runs = [(*(int(x) for x in some(3)), pairs(next(it))) for _ in range(int(next(it)))]
        except (StopIteration, RuntimeError):
            break
        out.append(dict(sides=int(sides), base=base, c=c, a=a.normalized(), area=area, shown=int(shown), rows=rows,
                        runs=runs, rec=rec))
    return out


def _by_memory(bm, me, sel, normals):
    """The same for a part changed here before and left as it was since: every facet is where it was put."""
    for known in _remembered(me):
        c, a, n = known["c"], known["a"], known["sides"]
        u, w = _angles_frame(a)
        step = TAU / n
        size = max(max(r for r, _ in rows) for rows in known["rows"])
        bands = [((r0 * math.cos(step / 2), h0), (r1 * math.cos(step / 2), h1))
                 for rows in known["rows"] for (r0, h0), (r1, h1) in zip(rows, rows[1:])]
        on, area, tol = set(), 0.0, 3e-4 * size
        for f in sel:
            d = f.calc_center_median() - c
            t = known["base"] + (math.floor((math.atan2(d.dot(w), d.dot(u)) - known["base"]) / step) + 0.5) * step
            way = u * math.cos(t) + w * math.sin(t)
            pts = [((v.co - c).dot(way), (v.co - c).dot(a)) for v in f.verts]
            for (x0, h0), (x1, h1) in bands:
                dx, dh = x1 - x0, h1 - h0
                m = math.hypot(dx, dh)
                if m > 1e-12 and all(abs((x - x0) * dh - (h - h0) * dx) < tol * m and
                                     -tol * m < (x - x0) * dx + (h - h0) * dh < m * m + tol * m for x, h in pts) \
                        and abs(f.normal.dot(way * dh - a * dx)) > 0.999 * m:
                    on.add(f)
                    area += f.calc_area()
                    break
        if on and abs(area - known["area"]) < 1e-3 * area:
            return c, a, on, known
    return None


def _by_normals(bm, me, sel, normals):
    """(point, axis, turned faces) from the exporter's normals, or None."""
    best = None
    for c, a in _axes(sel, normals):
        on = _turned(sel, normals, c, a)
        area = sum(f.calc_area() for f in on)
        if on and (best is None or area > best[0] * 1.001):
            best = (area, c, a, on)
    return best and best[1:]


def _by_rings(bm, me, sel, normals):
    """The same from the rings alone, for a part whose normals were averaged or lost."""
    S, err = revolution_clip_setup(bm, sel)
    if err:
        # (what the details are made of isn't selected)
        whole, stack = set(sel), list(sel)
        while stack and len(whole) <= 6000:
            for e in stack.pop().edges:
                for g in e.link_faces:
                    if g not in whole:
                        whole.add(g)
                        stack.append(g)
        if len(sel) < len(whole) <= 6000:
            S, err = revolution_clip_setup(bm, ordered(whole))
            if not err and not set(S["surface"]) <= set(sel):
                err = "Not all of the turned faces are selected."
    if err and DEBUG:
        print("engine_carved: _by_rings", err)
    return None if err else (S["c"], S["a"], set(S["surface"]))


def _by_faces(bm, me, sel, normals):
    """The same from how the faces themselves turn: a mesh without the normals of an exporter, or a dish that
    is a part of a ball, which has no axis of its own."""
    best = None
    for c, a in _axis_candidates(bm, sel):
        a = a.normalized()
        at, size = {}, 0.0
        for v in {v for f in sel for v in f.verts}:
            d = v.co - c
            h = d.dot(a)
            at[v] = ((d - a * h).length, h)
            size = max(size, at[v][0])
        tol, count = 3e-4 * size, {}
        for r, h in at.values():
            k = round(r / tol / 4), round(h / tol / 4)
            count[k] = count.get(k, 0) + 1
        most = max(count.values())
        if most < 5 or size <= 0:
            continue
        lean = math.sin(min(math.pi / most * 1.5, 0.5)) + 0.01

        def leans(f):
            d = f.calc_center_median() - c
            rad = d - a * d.dot(a)
            return abs(f.normal.dot(a.cross(rad))) / max(rad.length, 1e-3 * size)
        lone = {f for f in sel if abs(f.normal.dot(a)) <= FLAT and leans(f) < lean}
        on, seeds = set(), [f for f in sel if f in lone and leans(f) < 0.01 and
                            sum(count[round(at[v][0] / tol / 4), round(at[v][1] / tol / 4)] >= 3 for v in f.verts) > 2]
        for f0 in seeds:
            if f0 in on:
                continue
            part, stack = {f0}, [f0]
            while stack:
                f = stack.pop()
                for e in f.edges:
                    for g in e.link_faces:
                        if g in lone and g not in part and f.normal.dot(g.normal) > 0.8:
                            part.add(g)
                            stack.append(g)
            if len(part) > 4:
                on |= part
        area = sum(f.calc_area() for f in on)
        if on and (best is None or area > best[0] * 1.001):
            best = area, c, a, on
    return best and best[1:]


READERS = (_by_memory, _by_normals, _by_rings, _by_faces)


def _read(bm, normals, sel, found):
    try:
        part = Carved(bm, normals, sel, *found)
        if not part.sides:
            raise Refuse("no ring goes all the way round")
        if _elsewhere(part) or _more_round(part) or not part.known and _part_turn(part):
            raise Refuse("other round surfaces selected too")
        if not part.known and (_round_beside(part) or _held(part)):     # (changed before with what is around)
            raise Refuse("held by what is around")
        return part
    except Refuse as why:
        if DEBUG:
            print("engine_carved:", why)
        return None


def read(bm, obj, sel, readers=None):
    """The part as it is, or None when the selection isn't one."""
    found = _joined_part(bm, obj, sel, True, readers or READERS)
    return found and found[0]


def rings_now(part, me):
    """The segments of its rounded profile: the number set last time while its sides are the same, the
    rings hidden in a detail can't be counted from the mesh."""
    stored = list(me.get(RECESS_KEY, []))
    if not part.known and len(stored) == 2 and stored[0] == part.count() and stored[1] > 0:
        return int(stored[1])
    return part.profile_count()


def counts(bm, obj, sel, known=False):
    """(sides, segments of the rounded profile or None) now, or None when the selection isn't such a part.
    known: only for a part changed here before."""
    part = read(bm, obj, sel, READERS[:1] if known else None)
    if part is None:
        return None
    rings = rings_now(part, obj.data)
    if rings and not known:
        try:                    # (rings it could not make again belong to the other modes)
            Plan(part, part.count(), part.base(part.count()) or 0.0, part.rows)
        except Refuse:
            rings = None
    return part.count(), rings


def is_known(bm, obj, sel):
    """True for a part changed here before and left as it was since."""
    return RECESS_KEY in obj.data and read(bm, obj, sel, READERS[:1]) is not None


def change(bm, obj, sel, count=None, segments=None):
    """The part with `count` sides, or its own with `segments` in its rounded profile. Returns (error or
    None, sides and rings it had, the sharpest edge a detail cuts now: the dot of its normals, None when it
    has this number already), or None when the selection isn't such a part. The mesh is left as it was unless it is done, its elements may be new
    ones."""
    found = _joined_part(bm, obj, sel)
    if found is None:
        return None
    part, snap = found
    try:
        sides, rings = part.count(), rings_now(part, obj.data)
        same = segments == rings if segments else all(n == count for n in part.sides)
        if same:
            err, sharp = None, None     # nothing to change
        else:
            err, sharp = _change(bm, obj.data, part, count or sides, segments)
        if (err or same) and snap is not None:
            _restore(bm, snap)
        return err, sides, rings, sharp
    finally:
        if snap is not None:
            snap.free()


def _joined_part(bm, obj, sel, only_read=False, readers=READERS):
    """(part, copy of the mesh before the faces of its details were joined, or None), or None.
    only_read: joined on a copy, the mesh stays as it is."""
    if not 3 <= len(sel) <= 6000:
        return None
    bm.normal_update()          # (a mesh put back has none)
    bm.faces.index_update()
    bm.verts.index_update()
    near = {g for f in sel for e in f.edges for g in e.link_faces}
    normals = corner_normals(obj, ordered(near | set(sel)))
    cracks = _cracks(near | set(sel))
    if not cracks and not tiny_edges(sel):
        return _first_read(bm, obj.data, sel, normals, only_read, readers)
    snap = bm.copy()
    work = snap if only_read else bm
    if only_read:
        work.faces.ensure_lookup_table()
        sel = [work.faces[f.index] for f in sel]
    sel, normals = _without_tiny(work, sel, normals, bool(cracks))
    found = _first_read(work, obj.data, sel, normals, False, readers)
    if found is None:
        if not only_read:
            _restore(bm, snap)
            bm.normal_update()
        snap.free()
        return None
    if found[1] is not None:
        found[1].free()
    return found[0], snap


def _cracks(faces):
    """{vertex: vertex at the same place}: open edges of these an exporter left on each other."""
    vs = ordered({v for f in faces for e in f.edges if e.is_boundary for v in e.verts})
    if len(vs) < 2:
        return {}
    size = max(max(v.co[k] for v in vs) - min(v.co[k] for v in vs) for k in range(3))
    tree = KDTree(len(vs))
    for i, v in enumerate(vs):
        tree.insert(v.co, i)
    tree.balance()
    out = {}
    for i, v in enumerate(vs):
        for _, j, _ in tree.find_range(v.co, 1e-4 * size):
            if j < i and vs[j] not in out:
                out[v] = vs[j]
                break
    return out


def _without_tiny(bm, sel, normals, cracks):
    """The faces and the normals once the edges far too short are merged and the open edges on each other
    joined: an exporter ends a line on two points where there is one."""
    was = {}
    for (f, v), n in normals.items():
        was.setdefault(f, []).append((v, n))
    bm.verts.ensure_lookup_table()
    was = {f: [(bm.verts[v].co.copy(), n) for v, n in x] for f, x in was.items()}
    picked = {f.index for f in sel}
    lay = bm.faces.layers.int.new("_facetor_was")
    bm.faces.ensure_lookup_table()
    for f in bm.faces:
        f[lay] = f.index + 1
    if cracks:
        bmesh.ops.weld_verts(bm, targetmap=_cracks([bm.faces[i] for i in sorted(picked | set(was))]))
        lay = bm.faces.layers.int["_facetor_was"]
        for f in bm.faces:
            f.select = f[lay] - 1 in picked
    collapse_tiny_edges(bm, [f for f in bm.faces if f.select])
    lay = bm.faces.layers.int["_facetor_was"]
    bm.faces.index_update()
    of = {f.index: f[lay] - 1 for f in bm.faces}
    bm.faces.layers.int.remove(lay)
    bm.normal_update()
    bm.verts.index_update()
    normals = {}
    for f in bm.faces:
        old = was.get(of[f.index])
        for v in f.verts if old else ():
            normals[f.index, v.index] = min(old, key=lambda x: (x[0] - v.co).length_squared)[1]
    return [f for f in bm.faces if of[f.index] in picked], normals


def _first_read(bm, me, sel, normals, only_read, readers):
    """_joined_part, on a mesh without tiny edges."""
    more = False                # what is around the selection has flat faces cut in several too
    for reader, far in ((r, far) for r in readers for far in (False, True)):
        if far and not more:
            continue            # (joined only when the part can't be read otherwise)
        more = False
        bm.faces.index_update()
        bm.verts.index_update()
        S = set(sel)
        found = reader(bm, me, sel, normals)
        if reader is _by_faces:
            normals = {(f.index, v.index): f.normal.copy()
                       for f in {g for x in sel for e in x.edges for g in e.link_faces} | S for v in f.verts}
        if found is None or not found[2]:
            continue
        groups, around = _to_join(bm, found[2], S)
        work, snap, given, more = bm, None, normals, bool(around)
        mine = len(groups)
        if far:
            groups += around
        if groups:
            bm.edges.index_update()
            snap = bm.copy()
            if only_read:
                work = snap
                for seq in (work.faces, work.edges):
                    seq.ensure_lookup_table()
                groups = [[work.edges[e.index] for e in es] for es in groups]
                found = (*found[:2], {work.faces[f.index] for f in found[2]}, *found[3:])
                S = {work.faces[f.index] for f in sel}
            # (joining changes the numbers: the normals, read once, follow the faces)
            own = {(f, v): normals[f.index, v.index] for f in work.faces for v in f.verts
                   if (f.index, v.index) in normals}
            for k, es in enumerate(groups):
                # (the operator doesn't tell the face it makes: found again by an edge of its outline)
                inner = set(es)
                rim = next(l for e in es for f in e.link_faces for l in f.loops if l.edge not in inner)
                edge, first = rim.edge, rim.vert
                bmesh.ops.dissolve_edges(work, edges=es, use_verts=False, use_face_split=False)
                if k < mine:
                    f = next(l.face for l in edge.link_loops if l.vert is first)
                    S.add(f)
                    f.select = True
            work.normal_update()
            work.faces.index_update()
            work.verts.index_update()
            given = {(f.index, v.index): n for (f, v), n in own.items() if f.is_valid and v.is_valid}
        part = _read(work, given, ordered(f for f in S if f.is_valid) if groups else sel, found)
        if part is not None:
            return part, snap
        if snap is not None:
            if not only_read:
                _restore(bm, snap)
                bm.normal_update()
                sel = [f for f in bm.faces if f.select]
            snap.free()
    return None


def _change(bm, me, part, count, segments):
    if count < 3:
        return "Needs at least 3 sides.", 1.0
    best, why, shown = None, None, part.profile_count()
    for wide in (False, True):
        if wide:
            part = _widened(part) if isinstance(why, Few) else None
            if part is None:
                break
        try:
            rows, runs = part.resampled(segments) if segments else (part.rows, part.runs)
        except Refuse:
            return "This part has no rounded profile to change.", 1.0
        for base in _bases(part, count):
            try:
                plan = Plan(part, count, base, rows)
            except Refuse as x:
                why = why or x
                if DEBUG:
                    print("engine_carved: %d sides at %.1f:" % (count, math.degrees(base)), x)
                continue
            if best is None or plan.worst > 4 * best.worst:
                best = plan
            if best.worst > 0.05:
                break
        if best is not None:
            break
    if best is None:
        return FEW_ERR if isinstance(why, Few) else CARVED_ERR, 1.0
    # (the chains hold the points of the last plan tried)
    plan = best if best is plan else Plan(part, count, best.base, rows)
    trouble = []

    def do():
        try:
            return _build(bm, part, plan)
        except Refuse as x:
            trouble.append(x)
            return False
    ok, _ = guarded(bm, do)
    if not ok:
        if DEBUG:
            print("engine_carved: not built", trouble)
        return CARVED_ERR, 1.0
    remember(me, part, plan, runs, plan.area, segments or shown)
    return None, plan.sharp
