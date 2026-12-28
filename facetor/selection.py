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

"""Selection analysis: which faces to process and how."""

import collections
import contextlib
import math

import mathutils.kdtree
from mathutils import Vector

from .memo import cached
from .core import (
    _face_components,
    auto_direction,
    direction_stats,
    extract_grid,
    fit_circle,
    quad_components,
    quad_corners,
    flat_regions,
    grid_profiles,
    ordered,
    rolls_into_sides,
    side_tangency,
)
from .grid import SHARP, STRAIGHT_TURN as FLAT, resample_bands, sharp_line


# ---------------------------------------------------------------------------
# Operator
# ---------------------------------------------------------------------------

def grid_faces_of(faces):
    """The quads of `faces`, and the n-gons that are quads with T-junction vertices on the
    border of `faces` (see quad_corners)."""
    fset = set(faces)
    return [f for f in faces if len(f.verts) == 4 or (len(f.verts) > 4 and quad_corners(f, fset))]


def faces_in_rims(bm):
    """The flat faces selected only because all their edges are: in edge mode the rim around them was
    picked. [] when faces are selected for themselves."""
    if "FACE" in bm.select_mode:
        return []
    sel = [f for f in bm.faces if f.select]
    return sel if sel and sum(len(f.verts) for f in sel) == sum(e.select for e in bm.edges) else []


def gather_faces(bm):
    quads = grid_faces_of([f for f in bm.faces if f.select])
    if not quads:
        quads = [f for f in bm.faces if len(f.verts) == 4 and all(v.select for v in f.verts)]
    return quads


class Directions:
    """Which way a part counts by default, remembered while it is changed. The default direction is
    read from the shape (auto_direction), and a changed part can read otherwise: 17 x 13 counts
    its 17, 17 x 2 would count its 2, so S twice came back to the same direction. On the part as
    it was the direction is recorded, as vectors at the middle of the faces; on a part already
    changed it is taken from them."""

    def __init__(self):
        self.samples = {}       # object -> [(point, vector along the counted direction)]
        self.follow = False     # the mesh is already changed in one direction
        self.known = set()      # objects whose samples come from an earlier change (made.seed)

    def record(self, name, grids):
        out = []
        for g, d in grids:
            cells = [(i, j) for i in range(g.n[0] - 1) for j in range(g.n[1] - 1)]
            for i, j in cells[::max(1, len(cells) // 200)]:
                out.append(_cell(g, i, j, d))
        if out:
            self.samples[name] = out

    def of(self, name, g, d):
        """The counted direction of grid g: `d` when the record doesn't say."""
        near = self.near(name)
        if near is None:
            return d
        cells = [(i, j) for i in range(g.n[0] - 1) for j in range(g.n[1] - 1)]
        score = [0.0, 0.0]
        for i, j in cells[::max(1, len(cells) // 40)]:
            for k in (0, 1):
                p, e = _cell(g, i, j, k)
                score[k] += abs(near(p).dot(e))
        if min(score) > 0.8 * max(score):
            return d
        return 0 if score[0] > score[1] else 1

    def near(self, name):
        """f(point) -> the vector recorded nearest to it, or None without a record."""
        samples = self.samples.get(name)
        if not samples:
            return None
        kd = mathutils.kdtree.KDTree(len(samples))
        for i, (p, _) in enumerate(samples):
            kd.insert(p, i)
        kd.balance()
        return lambda p: samples[kd.find(p)[1]][1]


def _cell(g, i, j, d):
    """(middle, unit vector along direction d) of one face of a grid."""
    a, b, c, e = (g.V[(i + x, j + y)].co for x, y in ((0, 0), (1, 0), (1, 1), (0, 1)))
    v = (b - a) + (c - e) if d == 0 else (e - a) + (c - b)
    return (a + b + c + e) / 4, v.normalized()


_ACTIVE = [None, None]      # (Directions, object name) while an operator works on that object


@contextlib.contextmanager
def directions(op, obj):
    """Inside: analyse() records or follows the directions of this object."""
    if getattr(op, "_dirs", None) is None:
        op._dirs = Directions()
    was = list(_ACTIVE)
    _ACTIVE[:] = [op._dirs, obj.name]
    try:
        yield op._dirs
    finally:
        _ACTIVE[:] = was


def main_direction():
    """f(point) -> the vector the part counts along near that point, or None when no grid said it."""
    dirs, name = _ACTIVE
    return dirs.near(name) if dirs is not None else None


def analyse(bm, swap, faces=None, record=True):
    """Return (grids [(grid, direction)], errors) for the current selection (or the given faces).
    record=False: the mesh is the result of a change, only to look at it."""
    grids, errors = _analyse(bm, faces)
    dirs, name = _ACTIVE
    if dirs is not None:
        if dirs.follow or not record or name in dirs.known:
            grids = [(g, dirs.of(name, g, d)) for g, d in grids]
        else:
            dirs.record(name, grids)
    return [(g, 1 - d if swap else d) for g, d in grids], errors


def _round_direction(g, d):
    """The default direction d, or the other one when d only goes from one sharp corner to the next: the
    rim of a box has the segments of its bevel, not four sides. A round wall with its fillet starts on
    its sides, whatever its height; a fillet alone, on its segments."""
    other = 1 - d
    if g.cyclic[other] and not g.cyclic[d] and resample_bands(g, d) not in ([None], []) \
            and resample_bands(g, other) == [None] and not sharp_line(g, other):
        return other
    if resample_bands(g, d) == []:
        return other if g.cyclic[d] or resample_bands(g, other) != [] else d
    if g.cyclic[d] and not g.cyclic[other] and sharp_line(g, d) and resample_bands(g, other) != []:
        # as many sides as a coarse cylinder: its wall counts them, a dome too, a bevel or a chamfer doesn't
        for end in (0, -1):
            ring = [p[end] for p in grid_profiles(g, other)]
            fan = [{v for f in r.link_faces if len(f.verts) == 3 and f not in g.fset for v in f.verts} for r in ring]
            pole = set.intersection(*fan) - set(ring)
            centre = sum((r.co for r in ring), Vector()) / len(ring)
            if len(pole) == 1 and (pole.pop().co - centre).length > 0.02 * (ring[0].co - centre).length:
                return d
        if direction_stats(g, other)[1] >= math.radians(3) or side_tangency(g, other) < math.radians(60):
            return other
    return d


@cached
def leave_flat_sides(bm, faces):
    """The flat faces selected with round surfaces but no part of them: the sides of a box, of a
    hexagon, and the flat faces around. Their edges in the selection are all sharp corners, they
    meet each other (the flat end of a cylinder, a step, only meet round surfaces), and the part
    is all on one side of some of them (not the flat walls of a screw's recess). None without any."""
    S = set(faces)
    region, flat, round_faces = {}, [], False

    def of_round(f):
        # a face of a round surface: it goes on nearly in line with the next one
        return any(g is not f and g in S and FLAT <= f.normal.angle(g.normal, 0.0) < SHARP / 2
                   for e in f.edges for g in e.link_faces)
    for f0 in faces:
        if f0 in region:
            continue
        part, stack, plain = [f0], [f0], True
        region[f0] = len(flat)
        while stack:
            f = stack.pop()
            for e in f.edges:
                for g in e.link_faces:
                    if g is f or g not in S:
                        continue
                    a = f.normal.angle(g.normal, 0.0)
                    if a < FLAT:
                        if g not in region:
                            region[g] = len(flat)
                            part.append(g)
                            stack.append(g)
                    elif a < SHARP / 2 or a < SHARP and (of_round(f) or not of_round(g)):
                        plain = False
        flat.append((part, plain))
        round_faces |= not plain
    if not round_faces:
        return None
    meets = {k: {region[g] for f in part for e in f.edges for g in e.link_faces
                 if g in S and region[g] != k and flat[region[g]][1]}
             for k, (part, plain) in enumerate(flat) if plain}
    points = [v.co for v in {v for f in faces for v in f.verts}]
    tol = 1e-4 * max((p - points[0]).length for p in points)

    def outer(part):
        n, c = part[0].normal, part[0].verts[0].co
        side = [(p - c).dot(n) for p in points]
        return max(side) < tol or min(side) > -tol
    out, seen = [], set()
    for k in meets:
        if k in seen or not meets[k]:
            continue
        group, stack = [], [k]
        seen.add(k)
        while stack:
            i = stack.pop()
            group.append(i)
            stack += meets[i] - seen
            seen |= meets[i]
        if any(outer(flat[i][0]) for i in group):
            out += [f for i in group for f in flat[i][0]]
    if 0 < len(out) < len(faces):
        return out
    return _around_rim(bm, S, [part for part, _ in flat], region)


def _around_rim(bm, S, parts, region):
    """A whole box with the bevel around one of its faces: its flat faces, or None. The biggest flat
    faces go one after the other until what is left is that rim: rings with sharp corners, round or
    slanted the other way."""
    big = sorted(parts, key=lambda p: -sum(f.calc_area() for f in p))[:12]
    ids = {region[p[0]] for p in big}

    def corners(p):
        return {region[g] for f in p for e in f.edges for g in e.link_faces
                if g in S and region[g] in ids and f.normal.angle(g.normal, 0.0) >= SHARP}
    if sum(len(corners(p)) >= 2 for p in big) < 3:
        return None
    grids, errs = _analyse(bm, ordered(S))
    if not errs and sum(len(g.fset) for g, _ in grids) == len(S):
        return None             # it is that rim, nothing more
    out = []
    for p in big:
        out += p
        gone = set(out)
        rest = ordered(f for f in S if f not in gone)
        if len(rest) < 3:
            return None
        grids, errs = _analyse(bm, rest)
        if errs or not grids or sum(len(g.fset) for g, _ in grids) != len(rest):
            continue
        if all(any(g.cyclic[k] and not g.cyclic[1 - k] and sharp_line(g, k) and d != k
                   and resample_bands(g, d) != [] for k in (0, 1))
               for g, d in grids):
            return out
    return None


@cached
def _analyse(bm, faces=None):
    """The grids with their default direction."""
    quads = gather_faces(bm) if faces is None else grid_faces_of(faces)
    active = bm.faces.active if bm is not None else None
    grids, errors = [], []
    for comp in quad_components(quads):
        g, err = extract_grid(comp, active)
        if err:
            errors.append(err)
            continue
        dirn = _round_direction(g, auto_direction(g))
        if not any(g.cyclic) and min(g.n) > 2:
            # rounded corner of a box (a fillet patch and the round wall under it): the profile
            # holds a fillet plus a straight part, the other direction is all one arc -> by
            # default the corner's sides change, S gives the fillet
            other = 1 - dirn
            bands = resample_bands(g, dirn)
            if (bands and bands[0] is not None and resample_bands(g, other) == [None]
                    and direction_stats(g, other)[0] * direction_stats(g, other)[1] > math.radians(30)):
                dirn = other
            else:
                # rounded corner of a frame made of a wall and a chamfer (CAD): the profile is
                # two flat faces at an angle (a crease, nothing round), the other direction is
                # the round corner -> the corner's segments change
                s_d, t_d, _ = direction_stats(g, dirn)
                s_o, t_o, _ = direction_stats(g, other)
                if s_d <= 2 and s_o >= 4 and s_o * t_o > math.radians(30) and t_d > 2 * t_o \
                        and (bands == [None] or not bands) and not rolls_into_sides(g, dirn):
                    dirn = other
        grids.append((g, dirn))
    return grids, errors


def band_core(faces):
    """Clean part of a band whose ends are messy (CAD corners with triangles and poles): the face
    columns that cross the whole band, from one long side to the other. None if there is none."""
    S = {f for f in faces if len(f.verts) == 4}
    if len(S) < 4:
        return None
    border = [e for f in ordered(S) for e in f.edges if sum(1 for g in e.link_faces if g in S) == 1]
    strips = []
    for e in border:
        f = next(g for g in e.link_faces if g in S)
        strip, cur, ok = [], e, False
        while f is not None and f in S and f not in strip:
            strip.append(f)
            lp = next((l for l in f.loops if l.edge is cur), None)
            if lp is None:
                break
            cur = lp.link_loop_next.link_loop_next.edge
            others = [g for g in cur.link_faces if g is not f]
            if not any(g in S for g in others):
                ok = True
                break
            f = others[0] if len(others) == 1 else None
        if ok:
            strips.append(strip)
    if not strips:
        return None
    lengths = collections.Counter(len(st) for st in strips)
    L = max(lengths, key=lambda n: (lengths[n], -n))
    if lengths[L] < 4:
        return None
    keep = {f for st in strips if len(st) == L for f in st}
    comps = _face_components(ordered(keep))
    core = max(comps, key=len) if comps else []
    if len(core) < 4 or len(core) == len(S):
        return None
    grids, errs = analyse(None, False, core)
    if errs or len(grids) != 1:
        return None
    return core


def find_round_part(bm, grids):
    """Largest round n-gon touching the selection whose rim isn't simply the end of a closed tube."""
    closed_verts = {v for g, _ in grids if any(g.cyclic) for v in g.V.values()}
    sel = [f for f in bm.faces if f.select] or gather_faces(bm)
    sel_verts = {v for f in sel for v in f.verts}
    cands = {f for v in sel_verts for f in v.link_faces if len(f.verts) >= 8}
    best = None
    # one clean piece of a round wall (half of it hidden) is that arc, not the whole part
    arc = len(grids) == 1 and not any(grids[0][0].cyclic) and all(f in grids[0][0].fset for f in sel)
    share = 0.75 if arc else 0.5
    for f in sorted(ordered(cands), key=lambda f: -len(f.verts)):
        if all(v in closed_verts for v in f.verts):
            continue
        if not f.select and sum(1 for v in f.verts if v in sel_verts) < share * len(f.verts):
            continue  # only touches the selection: it isn't the part being edited
        fit = fit_circle([v.co for v in f.verts])
        if fit and fit[3] < 0.01 * fit[2] and _spread_round(f, fit):
            best = f
            break
    return best


def _spread_round(f, fit):
    """The n-gon's vertices go round its circle without big gaps: a square face whose corner
    was given a small fillet has every vertex on the square's circumscribed circle too (the
    four corners and the tiny arc, Problem.blend), but three gaps of a quarter turn."""
    centre, nrm, _, _ = fit
    ref = next((v.co - centre for v in f.verts if (v.co - centre).length > 1e-12), None)
    if ref is None:
        return False
    ex = (ref - nrm * ref.dot(nrm)).normalized()
    ey = nrm.cross(ex)
    angs = sorted(math.atan2((v.co - centre).dot(ey), (v.co - centre).dot(ex)) % (2 * math.pi)
                  for v in f.verts)
    gaps = sorted(b - a for a, b in zip(angs, angs[1:] + [angs[0] + 2 * math.pi]))
    # (uneven CAD caps: a few T vertices halve some gaps, tiny edges add short ones)
    return gaps[-1] <= 4.0 * gaps[len(gaps) // 2] + 1e-9


def tri_count(bm):
    return sum(len(f.verts) - 2 for f in bm.faces)


# reasons from the grid and round part tries: true but they don't say what to do
_GRID_REASONS = ("quad patch", "Unexpected topology", "No round face found", "isn't round enough")


def _curved_shading(obj, f, turn=0.99995):
    """True when the export's own normals say a face is a facet of a round surface."""
    me = obj.data if obj is not None else None
    if me is None or not me.has_custom_normals or f.index >= len(me.polygons):
        return False
    ns = [me.corner_normals[i].vector for i in me.polygons[f.index].loop_indices]
    return any(n.dot(ns[0]) < turn for n in ns[1:])


def ball(sel):
    """True for a closed surface, round everywhere (an ico sphere, a subdivided cube): nothing says
    where its sides start."""
    S = set(sel)
    if len(S) < 12 or any(len(e.link_faces) != 2 or any(g not in S for g in e.link_faces)
                          or not 1e-4 < e.calc_face_angle(0.0) < SHARP for f in S for e in f.edges):
        return False
    areas = sorted(f.calc_area() for f in S)
    return areas[-1] < 6.0 * areas[len(areas) // 2]


BALL_ERR = "Use a UV Sphere here instead. This round shape has no poles to count its sides from."


def refusal(sel, reason, obj=None):
    """The message when no mode takes the selection: what to select instead, then the reason as
    a second sentence (for bug reports). Flat faces selected with the curved ones are the usual
    slip."""
    reason = (reason or "").rstrip(".")
    S = set(sel)
    if ball(sel):
        return BALL_ERR
    # fan triangles (a cap, a flat face of a CAD export) don't count: their centre has many edges
    tris = sum(1 for f in S if len(f.verts) == 3 and all(len(v.link_edges) <= 8 for v in f.verts))
    if len(S) >= 8 and tris > 0.5 * len(S):
        # a triangulated export: a bevelled box made of triangles came back whole once its
        # triangles were joined into quads. The usual reason would only confuse here.
        return "Join the triangles into quads first with Triangles to Quads. Most of the selection is triangles."
    if reason and not any(k in reason for k in _GRID_REASONS):
        return reason + "."
    regions = flat_regions(S)
    hint = None
    if len(regions) >= 3:
        areas = sorted(a for a, _ in regions)
        med = areas[len(areas) // 2]
        # a flat side: a CAD n-gon, or several faces in one plane, well above the usual face
        flats = {f for a, reg in regions if a > 2.0 * med and
                 (len(reg) >= 4 or any(len(f.verts) > 4 for f in reg)) for f in reg}
        flats = {f for f in flats if not _curved_shading(obj, f)}
        if flats and len(flats) < len(S) and any(
                g in S and g not in flats for f in flats for e in f.edges for g in e.link_faces):
            hint = ("Flat faces are selected with the rounded part: select only its curved faces, "
                    "the flat faces around adapt")
    if hint is None:
        hint = ("This isn't a part Facetor can read: select only the curved faces of one round part, "
                "like a fillet, a bevel, a cylinder side or a dome, or the edge loop of a hole")
    if not reason:
        return hint + "."
    return "%s. %s." % (hint, reason[0].upper() + reason[1:])
