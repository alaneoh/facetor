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

"""The change itself: the modes tried in order on the selection (`_process`), the round wall
width / count (`_wall_change`), and the run wrapped with the attributes kept (`process`).
The functions take the operator `op` (its properties and modal state); `modal` calls them."""

import math
import traceback
from types import SimpleNamespace

import bpy
import bmesh
import mathutils.kdtree
from mathutils import Vector

from . import areas, engine, engine_band, engine_carved, engine_curves, engine_field, engine_fixed, engine_loop, engine_patches, engine_round, engine_thread, grid, memo, normals, overlay_direction
from .engine_grid import grid_build, grid_plan
from .attributes import (Keeper, _region, bad_faces, fold_worst, join_flat_triangles, split_concave_quads,
                         triangulate_ngons, weld_needles)
from .corners import (bevel_network, network_first, network_without_flats, has_bevel_poles, network_collapse,
                      network_rebuild, network_scale, square_in_corners)
from .core import (
    AXES, _face_components, apply_profile, direction_stats, edge_between, grid_profiles, profile_reduce,
    ordered,
)
from .dome import dome_cut_rebuild, dome_cut_setup, dome_cut_split
from .grid import (
    NOT_ROUND, _subgrid, collapse_ring, collapse_tiny_edges, collapse_to_corners, extend_t_columns, merge_caps,
    resample_bands, tiny_edges,
)
from .holes import (_cutter_sides, cut_sides, flat_rims, hole_rebuild, selected_loops, tube_loop, wall_frame,
                    wall_radius, wall_recut)
from .outline import outline_arc_rebuild, outline_arcs
from .recess import (RECESS_KEY, _clip_cache, _revolution_clip_rebuild, recess_counts, revolution_clip_count,
                     revolution_clip_rebuild)
from .revolution import (
    revolution_count,
    revolution_cut_count,
    revolution_cut_profile_count,
    revolution_cut_rebuild,
    revolution_cut_rings,
    revolution_details,
    revolution_profile_count,
    revolution_rebuild,
    revolution_rings,
)
from .safety import _restore, guarded
from .selection import (BALL_ERR, analyse, ball, band_core, faces_in_rims, find_round_part, gather_faces, grid_faces_of,
                        leave_flat_sides, main_direction, refusal)
from .strips import (
    STRIPS_TOUCH,
    chain_only_columns,
    chain_only_rebuild,
    edge_chain_region,
    stacked_rebuild,
    stacked_strips,
    strip_check,
    strip_rebuild,
)


# ---------------------------------------------------------------------------
# Helpers of the modes (some also used by the count proposed in modal)
# ---------------------------------------------------------------------------

def _no_width(op, what):
    """Header error when a width is asked for in a mode that can't change it, else None."""
    if abs(getattr(op, "width", 1.0) - 1.0) < 1e-6:
        return None
    return "Set the width back to 1. It can't change on %s." % what


def _recess_change(op, bm, me, sel, infos):
    """Part of revolution with a recess: (err, did, infos), or None if it isn't one."""
    rc = recess_counts(me, bm, sel)
    if rc:
        werr = _no_width(op, "a part of revolution with a recess")
        if werr:
            return werr, False, infos
        sides_now, rings_now = rc
        if op.swap:
            if rings_now and op.segments == rings_now:
                overlay_direction.note(op, None, "walk", op.segments)
                infos.append("rounded profile %d -> %d" % (rings_now, op.segments))
                return None, True, infos
            err = revolution_clip_rebuild(bm, sel, sides_now, profile_segments=op.segments,
                                          rebuild=_recess_engine(infos))
            if err:
                return err, False, infos
            me[RECESS_KEY] = [sides_now, op.segments]
            infos.append("rounded profile %s -> %d" % (rings_now, op.segments))
        else:
            err = revolution_clip_rebuild(bm, sel, op.segments, rebuild=_recess_engine(infos))
            if err:
                return err, False, infos
            me[RECESS_KEY] = [op.segments, rings_now or 0]
            infos.append("round part with recess -> %d" % op.segments)
        bm.normal_update()
        bmesh.update_edit_mesh(me)
        overlay_direction.note(op, None, "walk", op.segments)
        return None, True, infos
    return None


def _dome_change(op, bm, me, sel, infos):
    """Dome cut by unselected geometry (a bar across a dish): (err, did, infos), or None if it isn't one."""
    data, err = dome_cut_setup(bm, sel)
    if err:
        # selected with what stands on it (the bar): that part is set aside and kept as it is
        split = dome_cut_split(bm, sel)
        if split is None:
            return None
        sel, data = split
        keep = set(sel)
        for f in bm.faces:
            if f.select and f not in keep:
                f.select = False
        infos.append("bar kept")
        op._set_aside = True
    werr = _no_width(op, "a dome cut by other geometry")
    if werr:
        return werr, False, infos
    if op.swap:
        old = data["profile_count"]
        if old is None:
            return "This dome has no rounded profile to change.", False, infos
        infos.append("rounded profile %d -> %d" % (old, op.segments))
        if op.segments == old:
            overlay_direction.note(op, None, "walk", op.segments)
            return None, True, infos
        err = _dome_engine(bm, sel, data["sides"], infos, profile_segments=op.segments, data=data)
    else:
        infos.append("around %d -> %d" % (data["sides"], op.segments))
        err = _dome_engine(bm, sel, op.segments, infos, data=data)
    if err:
        return err, False, infos
    bm.normal_update()
    bmesh.update_edit_mesh(me)
    overlay_direction.note(op, None, "walk", op.segments)
    return None, True, infos


def _tube_ring_region(bm):
    """Faces along the selected closed edge loop(s) when they go around a tube (not a hole's
    rim): processed like an edge chain, so the tube's sides change. None otherwise."""
    if any(f.select for f in bm.faces):
        return None
    loops = selected_loops(bm)
    if not loops or not all(tube_loop(bm, loop) for loop in loops):
        return None
    # the whole tube: quads joined without a crease (a bent tube, a torus, a fillet at its end),
    # if that is one clean grid; else the faces along the loop
    start = {f for e in bm.edges if e.select for f in e.link_faces}
    region, stack = set(start), list(start)
    while stack and len(region) < 20000:
        f = stack.pop()
        for e in f.edges:
            if len(e.link_faces) != 2:
                continue
            g = e.link_faces[0] if e.link_faces[1] is f else e.link_faces[1]
            if g in region or len(g.verts) != 4 or f.normal.angle(g.normal, 0.0) > 0.87:
                continue
            region.add(g)
            stack.append(g)
    grids, errs = analyse(bm, False, ordered(region))
    if len(grids) == 1 and not errs:
        return ordered(region)
    return edge_chain_region(bm, closed_ok=True)


def _reselect_hole_loops(bm, centres):
    """After a hole change whose wall was rebuilt (its faces are selected): select the new rim
    loop nearest each old loop's centre instead, so Alt+B can go on with the loop."""
    sel = {f for f in bm.faces if f.select}
    if not sel:
        return
    border = [e for f in sel for e in f.edges if sum(1 for g in e.link_faces if g in sel) == 1]
    adj = {}
    for e in set(border):
        for v in e.verts:
            adj.setdefault(v, []).append(e)
    loops, seen = [], set()
    for e0 in ordered(set(border)):
        if e0 in seen:
            continue
        comp, stack = [], [e0]
        seen.add(e0)
        while stack:
            e = stack.pop()
            comp.append(e)
            for v in e.verts:
                for e2 in adj[v]:
                    if e2 not in seen:
                        seen.add(e2)
                        stack.append(e2)
        loops.append(comp)
    if not loops:
        return
    keep = set()
    for c in centres:
        def dist(comp):
            vs = {v for e in comp for v in e.verts}
            return (sum((v.co for v in vs), Vector()) / len(vs) - c).length
        keep.update(min(loops, key=dist))
    for f in bm.faces:
        f.select = False
    for e in bm.edges:
        e.select = False
    for v in bm.verts:
        v.select = False
    for e in keep:
        e.select = True
        for v in e.verts:
            v.select = True
    bm.select_history.clear()


def _chain_dirs(grids, chain_verts, swap):
    """Started from an edge chain: the main direction is the one the chain runs along (a ring
    around a filleted tube gives its sides, not the fillet's segments)."""
    if not chain_verts:
        return grids
    out = []
    for g, d in grids:
        hits = [max((len(chain_verts & set(p)) for p in grid_profiles(g, dd)), default=0) for dd in (0, 1)]
        if hits[0] != hits[1] and max(hits) >= 2:
            main = 0 if hits[0] > hits[1] else 1
            d = 1 - main if swap else main
        out.append((g, d))
    return out


def _all_grid(bm, faces, swap):
    """The faces are quad grids, apart from caps of closed ones (the n-gon closing a hole wall,
    selected with it)."""
    rest = set(faces) - set(grid_faces_of(faces))
    if not rest:
        return True
    grids, errs = analyse(bm, swap)
    closed_verts = {v for g, _ in grids if any(g.cyclic) for v in g.V.values()}
    return bool(grids) and not errs and all(all(v in closed_verts for v in f.verts) for f in rest)


def _border_ngons(sel, grids, errs):
    """Selected faces besides one open quad grid that only join it along one side of its border
    (the last segment of a fillet notched by cut-outs: an n-gon). They are kept as they are and
    the grid changes alone. None if the selection isn't that."""
    if not sel or errs or len(grids) != 1 or any(grids[0][0].cyclic):
        return None
    g = grids[0][0]
    rest = [f for f in sel if f not in g.fset]
    if not rest:
        return None
    pos = {v: ij for ij, v in g.V.items()}
    edges = {e for f in g.fset for e in f.edges}
    for f in rest:
        shared = [pos.get(v) for e in f.edges if e in edges for v in e.verts]
        if not shared or None in shared:
            return None
        if not any(len({ij[dim] for ij in shared}) == 1 and shared[0][dim] in (0, g.n[dim] - 1)
                   for dim in (0, 1)):
            return None
    return rest


def _grid_ok(bm, grids, errors, segments, op):
    """True if the grid mode can change these grids to `segments` (None: their own count).
    Used to choose between the grid mode and the strip mode when n-gons are selected."""
    if errors or not grids:
        return False
    try:
        for g, dirn in grids:
            for band in resample_bands(g, dirn):
                gg = g if band is None else _subgrid(g, dirn, band[0], band[1])
                n = segments or (band[1] - band[0] if band else direction_stats(gg, dirn)[0])
                err, _ = grid_plan(bm, gg, dirn, n, op, None)
                if err:
                    return False
            if resample_bands(g, dirn) == []:
                return False
    except Exception:
        return False
    return True


def _custom_profile(op, context, update=True):
    """The Bevel tool's custom profile when the profile type is Custom, else None."""
    if op.shape != "CUSTOM":
        return None
    profile = context.tool_settings.custom_bevel_profile_preset
    if update:
        try:
            profile.update()
        except Exception:
            pass
    return profile


# ---------------------------------------------------------------------------
# The run: attributes kept around the change
# ---------------------------------------------------------------------------

def process(op, context, obj, only_modes=False):
    """The change: the modes, tried in order (_process), then the general methods, for what no mode reads
    or reads badly. Every try starts from the same mesh and goes through the same checks; when all
    fail, the first error is the one shown.

    A mode that would make something of the selection, but not the best, gives way once (op._gives_way):
      "strip"    a strip whose long border isn't its surface's lines -> the surface's own field
      "cut"      a part of revolution with a detail -> its turned surfaces, the rest untouched
      "partly"   most of the selection left out -> one surface after the other, then CAD fillets
    and does it after all when the other methods can't.

    Separate areas selected together each get the number (areas.change)."""
    keep = getattr(op, "shape", "KEEP") == "KEEP"
    plain = abs(getattr(op, "width", 1.0) - 1.0) < 1e-6

    def modes():
        return _attempt(op, context, obj, op._process)

    def flats_too():
        """The flat faces left out of the change read with the part: they can tell what is cut into it."""
        op._with_flats = op._left_flats
        res = modes() if op._left_flats else NO
        op._with_flats = False
        return res

    def turned():
        """The columns of a part of revolution turned: they fall elsewhere on its details."""
        res = NO
        for engine.TURNED.by in SHIFTS[1:] if engine.TURNED.used and not op.swap else ():
            res = modes()
            if not res[0]:
                break
        engine.TURNED.by = 0.0
        return res

    def parts():
        return _attempt(op, context, obj, lambda context, obj: _each_part(op, context, obj))

    def rims():
        return _attempt(op, context, obj, lambda context, obj: _rim_by_wall(op, context, obj))

    def rims_by_field():
        return _by_reach(op, context, obj, lambda reach: _rim_by_wall(
            op, context, obj, lambda: _field(op, obj, reach))) if plain and not op.swap else NO

    def field():
        return _by_reach(op, context, obj, lambda reach: _field(op, obj, reach)) if plain else NO

    def by_uv():
        return _by_reach(op, context, obj, lambda reach: _field(op, obj, reach, True)) if plain and keep else NO

    def patches():
        return _attempt(op, context, obj, lambda context, obj: _patches(op, obj)) if plain and keep else NO

    def axis():
        if not plain or not keep or op.swap:
            return NO
        engine_field.READ = False
        res = _by_reach(op, context, obj, lambda reach: _round_axis(op, obj, reach))
        for shift in SHIFTS if res[0] and engine_field.READ else ():
            res = _attempt(op, context, obj, lambda context, obj: _round_axis(op, obj, 0.0, shift))
            if not res[0]:
                break
        return res

    def by_surface():
        """The CAD surfaces of the selection one after the other."""
        kept = grid.PINNED, engine.TURNED, engine_field.HELD, engine_field.TRIED, op._left_out, op._left_flats
        alone, op._alone, op._chains = getattr(op, "_alone", False), True, False

        def one(few):
            """One of them: by its own field when it has one, else by the modes, else by its UVs. few: a few large
            surfaces, each with details of its own: like any selection."""
            bm = _mesh(obj)
            if (engine_field.uv_count(obj, bm, [f for f in bm.faces if f.select], op.swap, main_direction(), False) or 0) > 1:
                try:
                    for engine_field.SPLIT in (0.0, 0.2):
                        res = field()
                        if not res[0]:
                            return res
                finally:
                    engine_field.SPLIT = 0.0
            res = process(op, context, obj, not few)
            other = by_uv() if res[0] and not few else NO
            return res if other[0] else other
        try:
            return areas.surfaces(op, context, obj, one, creased_parts,
                                  lambda bm: engine_patches.cad_surfaces(bm, obj))
        finally:
            op._alone, op._gives_way, op._chains = alone, None, True
            grid.PINNED, engine.TURNED, engine_field.HELD, engine_field.TRIED, op._left_out, op._left_flats = kept

    if _cracked(obj, apart=True):
        return CRACK_ERR, False, []
    grid.PINNED, engine.TURNED = grid.Pinned(), engine.Turned()
    op._gives_way, op._left_out, op._left_flats, op._with_flats = "", 0, False, False
    thread = _threaded(obj)
    if thread and not (thread == "one" and op.swap):    # (one surface is split along itself by the modes)
        res = field() if thread == "one" else NO    # one of its surfaces: its own field
        for shift in SHIFTS if res[0] else ():
            # (a line that falls badly on an end of the thread falls elsewhere once turned)
            res = _attempt(op, context, obj, lambda context, obj: _thread(op, obj, shift))
            if res[0] != engine_thread.FAILED_ERR:
                break
        if res[0] == engine_thread.ALONE_ERR:
            alone = field()
            return res if alone[0] else alone
        return res
    if not getattr(op, "_alone", False):
        op._alone = True
        try:
            res = areas.change(op, context, obj, lambda: process(op, context, obj, True),
                               lambda: process(op, context, obj), creased_parts)
        finally:
            op._alone = False
        if res is not None:
            return res
    engine_field.HELD = engine_field.TRIED = False
    first = modes()
    if not first[0] or only_modes or getattr(op, "_as_is", False) or first[0].endswith(areas.TOO_FEW) or \
            engine_loop.lines(bmesh.from_edit_mesh(obj.data)):
        return first            # done, a part to leave as it is, a count too low for it, or edges on their own
    reason, op._gives_way = op._gives_way, None
    tried = {"strip": (field,), "cut": (axis,), "partly": (parts, patches, field)}.get(reason, ())
    for method in tried + ((modes,) if reason else ()):
        res = method()
        if not res[0]:
            if method is modes and reason == "partly" and res[1]:
                res[2].append("%d faces left as they are" % op._left_out)
            return res
        if method is modes:
            first = res
    for method in (turned, flats_too, rims, rims_by_field, field, patches, axis):
        if method not in tried:
            res = method()
            if not res[0]:
                return res
    if parts not in tried and len(creased_parts([f for f in bmesh.from_edit_mesh(obj.data).faces if f.select])) > 1:
        res = parts()
        if not res[0]:
            return res
        if first[0].startswith("This isn't a part"):
            first = (SEVERAL,) + tuple(first[1:])
    res = by_uv()
    if not res[0]:
        return res
    if engine_field.TRIED:
        # the border is held and its vertices are too few or badly placed: the lines end on its edges, which stay as they are
        try:
            for engine_field.SPLIT in (0.2, 0.02):
                for method in (field, patches, axis, rims_by_field, by_uv):
                    res = method()
                    if not res[0]:
                        return res
        finally:
            engine_field.SPLIT = 0.0
    if plain and keep and getattr(op, "_chains", True):
        res = by_surface()
        if not res[0]:
            return res
    if grid.PINNED.used and sum(f.select for f in bmesh.from_edit_mesh(obj.data).faces) <= 300:
        grid.PINNED.on = False
        res = modes()
        grid.PINNED.on = True
        if not res[0]:
            return res
    if _cracked(obj):
        return CRACK_ERR, False, []
    if first[0].startswith(("This isn't a part", "Several surfaces")) and not op.swap and not (plain and keep) and \
            (engine_patches.patches_count(_mesh(obj), obj) or engine_patches.axis_count(_mesh(obj), obj)):
        return COUNT_ONLY_ERR, False, []
    if plain and keep and op.segments < 3 and first[0].startswith(("This isn't a part", "Several surfaces")) and \
            areas.FEW < len(engine_patches.cad_surfaces(_mesh(obj), obj) or ()) <= areas.MOST_SURFACES:
        return GROUP_ERR, False, []
    if engine_field.HELD and first[0].startswith("This "):
        return HELD_ERR, False, []
    return first


HELD_ERR = ("This number of segments can't be done here. The faces around hold the edge of the surface, so some new lines "
            "would end on the same point.")


GROUP_ERR = "Set 3 segments or more. The surfaces of this selection don't change together with fewer."


COUNT_ONLY_ERR = ("Set the width back to 1 and the shape back to Keep. Only the number of segments can change on "
                  "surfaces that meet like these.")


CRACK_ERR = "Clean this part first with Merge by Distance. Some of its faces touch without being joined."


def _cracked(obj, apart=False):
    """True when two open edges of the selection lie on each other: a crack in the export. apart: only
    between two pieces of the selection, which would be changed each on its own."""
    bm = bmesh.from_edit_mesh(obj.data)
    sel = [f for f in bm.faces if f.select]
    open_edges = [e for e in dict.fromkeys(e for f in sel for e in f.edges) if e.is_boundary]
    if len(open_edges) < 2:
        return False
    piece = {f: i for i, comp in enumerate(_face_components(sel)) for f in comp}
    if apart and len(set(piece.values())) < 2:
        return False
    size = max(max(v.co[k] for e in open_edges for v in e.verts) - min(v.co[k] for e in open_edges for v in e.verts)
               for k in range(3))
    # (faces there twice: the open edge of one piece lies on an inner edge of another)
    near = list(dict.fromkeys(e for f in sel for e in f.edges)) if apart else open_edges
    kd = mathutils.kdtree.KDTree(len(near))
    for i, e in enumerate(near):
        kd.insert((e.verts[0].co + e.verts[1].co) / 2, i)
    kd.balance()
    tol = 1e-5 * size
    for e in open_edges:
        a, b = (v.co for v in e.verts)
        for _, j, _ in kd.find_range((a + b) / 2, tol):
            o = near[j]
            c, d = (v.co for v in o.verts)
            same = max((a - c).length, (b - d).length) < 2 * tol or max((a - d).length, (b - c).length) < 2 * tol
            if o is not e and same and (not apart or piece[e.link_faces[0]] not in
                                        [piece[f] for f in o.link_faces if f in piece]):
                return True
    return False


def _had(op, *counts):
    """Notes that a piece had another count than the one asked for: the number shown at Alt+B is one piece's.
    A mode that has to read them for that does it only when it matters (op._tells)."""
    op._uneven_run = getattr(op, "_uneven_run", False) or any(n is not None and n != op.segments for n in counts)


NO = ("Not this way.", False, [])
SEVERAL = "Several surfaces are selected. Select one of them, like a fillet or a round wall."


def _gives_way(op, reason):
    """True, once, when a mode leaves the selection to another method first (see process)."""
    if getattr(op, "_gives_way", None) != "":
        return False
    op._gives_way = reason
    return True


def creased_parts(sel):
    """The selected faces cut where they meet at an angle, not smoothly: the surfaces of a selection
    of several (two holes that cross). Biggest first."""
    S, out, seen = set(sel), [], set()
    for f in sel:
        if f in seen:
            continue
        seen.add(f)
        part, stack = [], [f]
        while stack:
            x = stack.pop()
            part.append(x)
            for e in x.edges:
                gs = [g for g in e.link_faces if g is not x and g in S and g not in seen]
                if gs and e.smooth and x.normal.dot(gs[0].normal) > 0.8:
                    seen.add(gs[0])
                    stack.append(gs[0])
        out.append(part)
    if len(out) == 1:
        out = _by_axis(out[0]) or out
    return sorted(out, key=lambda p: -len(p))


def _by_axis(faces):
    """Straight round walls that cross at a slight angle in places (two holes): the faces by the
    direction of the lines of their wall. None unless they all belong to one of two to four."""
    S = set(faces)
    lines = {}                  # face -> directions of its edges on a round wall
    for e in ordered({e for f in faces for e in f.edges}):
        fs = [f for f in e.link_faces if f in S]
        if len(fs) == 2 and math.radians(1) < fs[0].normal.angle(fs[1].normal, 0.0) < math.radians(65):
            d = (e.verts[1].co - e.verts[0].co).normalized()
            for f in fs:
                lines.setdefault(f, []).append(d)
    axes = []                   # [direction, number of lines]
    for d in (d for ds in lines.values() for d in ds):
        a = next((a for a in axes if abs(a[0].dot(d)) > 0.9999), None)
        if a:
            a[1] += 1
        else:
            axes.append([d, 1])
    axes = [d for d, n in axes if n >= 16]
    if not 2 <= len(axes) <= 4:
        return None
    parts = [[] for _ in axes]
    for f in faces:
        fit = [sum(abs(a.dot(d)) > 0.9999 for d in lines.get(f, ())) if abs(a.dot(f.normal)) < 1e-3 else 0 for a in axes]
        if not max(fit):
            return None
        parts[fit.index(max(fit))].append(f)
    return parts if all(parts) else None


def _each_part(op, context, obj):
    """Several surfaces selected together: each one changed on its own, or none."""
    bm = bmesh.from_edit_mesh(obj.data)
    sel = [f for f in bm.faces if f.select]
    for f in leave_flat_sides(bm, sel) or ():
        f.select = False
    sel = [f for f in sel if f.select]
    parts = creased_parts(sel)
    if not 1 < len(parts) <= 12 or any(len(p) < 3 for p in parts):
        return "Select one surface at a time.", False, []
    bm.faces.index_update()
    parts = [[f.index for f in p] for p in parts]
    lay = bm.faces.layers.int.new("_facetor_part")
    bm.faces.ensure_lookup_table()
    for k, p in enumerate(parts):
        for i in p:
            bm.faces[i][lay] = k + 1
    infos = []
    try:
        for k in range(len(parts)):
            bm = bmesh.from_edit_mesh(obj.data)
            lay = bm.faces.layers.int["_facetor_part"]
            for f in bm.faces:
                f.select = False
            for f in bm.faces:
                if f[lay] == k + 1:
                    f.select = True
            err, did, info = op._process(context, obj)
            if err or not did:
                return err or "Select one surface at a time.", False, []
            infos += info
            bm = bmesh.from_edit_mesh(obj.data)
            lay = bm.faces.layers.int["_facetor_part"]
            for f in bm.faces:
                if f.select:
                    f[lay] = -1
                elif f[lay] == k + 1:
                    f[lay] = 0
            bm.normal_update()
        for f in bm.faces:
            if f[lay] == -1:
                f.select = True
        return None, True, list(dict.fromkeys(infos))
    finally:
        bm = bmesh.from_edit_mesh(obj.data)
        lay = bm.faces.layers.int.get("_facetor_part")
        if lay is not None:
            bm.faces.layers.int.remove(lay)


def _rim_by_wall(op, context, obj, change=None):
    """A hole's rim whose wall is no plain strip (its other end cut by another shape): the wall
    changed as faces, by the modes or by `change`, then the rim selected again."""
    bm = bmesh.from_edit_mesh(obj.data)
    no = "This hole's wall can't be read.", False, []
    inside = faces_in_rims(bm)
    if inside:
        edges = [e for e in bm.edges if e.select]
        for f in inside:
            f.select = False        # (its edges with it)
        for e in edges:
            e.select = True
    if op.segments < 3 or op.swap or any(f.select for f in bm.faces) or gather_faces(bm):
        return no
    walls, centres = set(), []
    for loop in selected_loops(bm) or ():
        err, _, wall, _ = engine_curves.read_hole(bm, loop)
        if err or not wall:
            return no
        walls |= set(wall)
        centres.append(sum((v.co for v in loop), Vector()) / len(loop))
    if not walls:
        return no
    for f in walls:
        f.select = True
    err, did, infos = change() if change else op._process(context, obj)
    if err or not did:
        return err or no[0], False, []
    bm = bmesh.from_edit_mesh(obj.data)
    _reselect_hole_loops(bm, centres)
    rims = selected_loops(bm)
    if len(faces_in_rims(bm)) != sum(f.select for f in bm.faces) or not rims or \
            any(len(r) != op.segments for r in rims):
        return no
    return None, True, infos


def _drawn(op, obj, drawn, info):
    """The result of a general method: what it gives to draw, or None."""
    if drawn is None:
        return NO
    overlay_direction.note(op, obj, "wall", drawn)
    return None, True, info


def _mesh(obj):
    bm = bmesh.from_edit_mesh(obj.data)
    bmesh.update_edit_mesh(obj.data)
    return bm


# the lines around an axis turned by a part of a segment, tried one after the other
SHIFTS = (0.0, 0.5, 0.25, 0.75)


def _threaded(obj):
    bm = bmesh.from_edit_mesh(obj.data)
    return engine_thread.is_thread(bm, [f for f in bm.faces if f.select])


def _thread(op, obj, shift):
    """A thread, all its surfaces together."""
    if _threaded(obj) == "one" and not op.swap and op.shape == "KEEP" and abs(getattr(op, "width", 1.0) - 1.0) < 1e-6:
        return engine_thread.ALONE_ERR, False, []
    err = "A thread has one direction only, its sides per turn." if op.swap else \
        "Set the shape back to Keep. A thread keeps its profile." if op.shape != "KEEP" else \
        _no_width(op, "a thread")
    if err:
        return err, False, []
    err, drawn = engine_thread.thread_change(_mesh(obj), obj, op.segments, shift)
    if err:
        return err, False, []
    return _drawn(op, obj, drawn, ["%d per turn" % op.segments])


def _patches(op, obj):
    """Fillets that meet, each CAD surface cut its own way."""
    if op.swap:
        return NO
    had = engine_patches.patches_counts(_mesh(obj), obj) if getattr(op, "_tells", False) else ()
    res = _drawn(op, obj, engine_patches.patches_change(_mesh(obj), obj, op.segments),
                 ["fillets -> %d" % op.segments])
    if had and not res[0]:
        # one that keeps its count is a surface read the other way, like the side beside a fillet: 1
        now = engine_patches.patches_counts(_mesh(obj), obj)
        _had(op, *(n for n in set(had) if had.count(n) != now.count(n) and (now or n > 1)))
    return res


def _round_axis(op, obj, reach, shift=None):
    """A part turned around an axis, details cut into it: its surfaces changed together."""
    if op.swap:
        return NO
    had = engine_patches.axis_count(_mesh(obj), obj) if getattr(op, "_tells", False) else None
    drawn = engine_patches.axis_change(_mesh(obj), obj, op.segments, reach, shift)
    if drawn and shift is not None:
        # with few sides it must still be read as round, for the next change
        bmesh.update_edit_mesh(obj.data)
        reader = SimpleNamespace(swap=False, segments=op.segments)
        alone = SimpleNamespace(objects_in_mode_unique_data=[obj])
        if op._current_count.__func__(reader, alone)[0] != op.segments:
            return NO
    op._gave_all = True
    if drawn:
        _had(op, had)
    return _drawn(op, obj, drawn, ["around -> %d" % op.segments, "details kept"])


def _field(op, obj, reach, by_uv=False):
    """The selected round surface changed from its own field, whatever its border."""
    op._gave_all = True             # each surface on its own, with all its lines or not at all
    return _drawn(op, obj, engine_field.field_change(
        _mesh(obj), obj, op.segments, keep=getattr(op, "shape", "KEEP") == "KEEP", swap=op.swap,
        main=main_direction(), reach=reach, by_uv=by_uv), ["surface -> %d" % op.segments])


def _by_reach(op, context, obj, change):
    """A method that places new lines: at even places, then nearer and nearer to the corners of the
    border when a sliver is left beside one."""
    res = NO
    large = sum(f.select for f in bmesh.from_edit_mesh(obj.data).faces) > 1000
    for reach in (0.0,) if large else (0.0, 0.2, 0.45):
        engine_field.READ = False
        res = _attempt(op, context, obj, lambda context, obj: change(reach))
        if not res[0] or not engine_field.READ:
            break               # done, or no surface it can read
    return res


def _keeper(op, bm, snap):
    """The Keeper of bm and its worst fold, read once for all the attempts and steps from the same mesh.
    snap: bm's copy, without the ids the Keeper writes."""
    me = normals.mesh_of(snap)
    try:
        key = memo.content(snap, me)
    finally:
        bpy.data.meshes.remove(me)
    return memo.reading(op, key, lambda: (Keeper(bm), fold_worst(_region(bm))),
                        lambda kept: (kept[0].again(bm), kept[1]),
                        lambda kept, new: kept[1] == new[1] and kept[0].same(new[0])
                        and normals.same(kept[0], snap))


def _attempt(op, context, obj, change):
    """Run one change, then carry UVs / seams / sharp edges over and triangulate if asked."""
    bm = bmesh.from_edit_mesh(obj.data)
    snap = bm.copy()            # a failed change leaves nothing behind (caps joined first...)
    keeper, folds_before = _keeper(op, bm, snap)
    op._own_uvs = op._gave_all = op._set_aside = False
    op._sharp = 1.0             # the sharpest edge a flat detail may cut in a facet
    try:
        err, did, infos = change(context, obj)
        bm = bmesh.from_edit_mesh(obj.data)
        if did and not err:
            # common check of every mode's result: no face crossing itself, no fold
            keeper.bm = bm
            bm.normal_update()
            if join_flat_triangles(keeper.changed_faces()):
                keeper._changed = None
                bm.normal_update()
            same = abs(getattr(op, "width", 1.0) - 1.0) < 1e-6 and getattr(op, "shape", "KEEP") == "KEEP"
            err = bad_faces(keeper, folds_before, snap, op._sharp, op.segments if same and op.segments > 2 else 0)
            if err and abs(getattr(op, "width", 1.0) - 1.0) > 1e-6:
                err = err.replace("This number of segments can't be done here.",
                                  "This width can't be done here with this number of segments.")
            if err:
                did = False
        if err:
            _restore(bm, snap)
        if did and not err:
            keeper.bm = bm
            # a needle triangle, two new vertices a hair apart: welded
            if weld_needles(keeper, keeper.changed_faces()):
                keeper._changed = None
                bm.normal_update()
            keeper._changed = None
            keeper.apply(new_faces=not op._own_uvs)
            keeper.tidy_uvs(abs(getattr(op, "width", 1.0) - 1.0) > 1e-6)
            if op.triangulate:
                n = triangulate_ngons(bm, keeper)
                if n:
                    infos.append("%d face%s triangulated" % (n, "s" if n > 1 else ""))
            else:
                # a concave quad is cut at its inner corner, with or without Triangulate
                split_concave_quads([f for f in keeper.changed_faces() if f.is_valid])
            bm.normal_update()
            if obj.data.has_custom_normals:
                keeper._changed = None
                normals.carry(bm, snap, keeper, same_shape=same)
        return err, did, infos
    finally:
        snap.free()
        keeper.bm = bmesh.from_edit_mesh(obj.data)
        keeper.free()
        bmesh.update_edit_mesh(obj.data)


def triangulate_around(context):
    """Triangulate on a part left at its own count: the n-gons selected or beside the selection."""
    for obj in context.objects_in_mode_unique_data:
        if obj.type != "MESH":
            continue
        bm = bmesh.from_edit_mesh(obj.data)
        snap, keeper = bm.copy(), Keeper(bm)
        try:
            near = {f for f in bm.faces if f.select} | {f for e in bm.edges if e.select for f in e.link_faces}
            keeper._changed = [f for f in ordered(near) if len(f.verts) > 4]
            if triangulate_ngons(bm, keeper):
                bm.normal_update()
                if obj.data.has_custom_normals:
                    keeper._changed = None
                    normals.carry(bm, snap, keeper)
        finally:
            snap.free()
            keeper.bm = bmesh.from_edit_mesh(obj.data)
            keeper.free()
            bmesh.update_edit_mesh(obj.data)


# ---------------------------------------------------------------------------
# Round wall: width = radius, count = sides
# ---------------------------------------------------------------------------

def _note_wall(op, obj):
    """The active direction on a round wall (the selected faces): a ring of its sides around
    the axis, or after S a line along it, where the wall goes most of the way around."""
    if getattr(op, "_dir_overlay", None) is None:
        return
    bm = bmesh.from_edit_mesh(obj.data)
    sel = [f for f in bm.faces if f.select]
    # 2.05: a hole recut with 3 or 4 sides (corners up to twice the facets' distance from
    # the axis) keeps its guide; the modes only take prisms of 5+ sides
    frame = wall_frame(sel, spread=2.05) if sel else None
    if frame is None:
        return
    axis, c, r, u, w = frame
    cut = _cutter_sides(sel, frame)
    n, a0 = (cut[0], cut[1] + math.pi / cut[0]) if cut else (32, 0.0)
    out = 1.0 if sel[0].normal.dot(sel[0].calc_center_median() - c) > 0 else -1.0

    def radial(a):
        return u * math.cos(a) + w * math.sin(a)
    spans = [(min((v.co - c).dot(axis) for v in f.verts), max((v.co - c).dot(axis) for v in f.verts))
             for f in sel]
    lo, hi = min(a for a, _ in spans), max(b for _, b in spans)
    if op.swap:
        d = radial(a0 + math.pi / n)
        p = c + d * r * math.cos(math.pi / n)
        line = ([p + axis * lo, p + axis * hi], [d * out, d * out], False)
    else:
        # a height where most of the wall's faces are (not across a window cut in it); among
        # those, the one nearest the view: a hole through both sides of a tube has one at each
        # side, and the count of faces put the line on the far one for some counts
        cand = sorted((a + b) / 2 for a, b in spans)
        cover = {x: sum(1 for a, b in spans if a <= x <= b) for x in cand}
        best = max(cover.values())
        good = [x for x in cand if cover[x] >= 0.75 * best]
        view = getattr(bpy.context, "region_data", None)
        if view is not None and hasattr(view, "view_matrix"):
            vm = view.view_matrix @ obj.matrix_world
            h = max(good, key=lambda x: ((vm @ (c + axis * x)).z, cover[x]))
        else:
            h = max(cand, key=lambda x: (cover[x], -abs(x - cand[len(cand) // 2])))
        pts = [c + axis * h + radial(a0 + k * 2 * math.pi / n) * r for k in range(n)]
        line = (pts, [radial(a0 + k * 2 * math.pi / n) * out for k in range(n)], True)
    overlay_direction.note(op, obj, "wall", [line])


def _cut_again(op, obj, bm, faces, frame, sides, infos):
    """A hole's wall cut again with the count asked: None, or an error (nothing changed)."""
    w = getattr(op, "width", 1.0)
    op._own_uvs = False
    snap = bm.copy()
    err = wall_recut(bm, faces, frame, w, sides=op.segments)
    if err is None:
        bm.normal_update()
        infos.append("hole %d -> %d sides" % (sides, op.segments))
        if abs(w - 1.0) > 1e-6:
            infos.append("radius x%.2f" % w)
        bmesh.update_edit_mesh(obj.data)
        _note_wall(op, obj)
    else:
        _restore(bm, snap)
        bmesh.update_edit_mesh(obj.data)
    snap.free()
    return err


def _wall_change(op, context, obj, bm, comps, frames, infos):
    me = obj.data
    w = getattr(op, "width", 1.0)
    # the wall's own count: from the modal's start, the redo panel's, or counted now (on the
    # mesh as it is before the change)
    own = getattr(op, "_was", {}).get(op.swap)
    if own is None:
        was = getattr(op, "other_was" if op.swap else "main_was", -1)
        own = was if was is not None and was > 0 else None
    if own is None:
        op._in_wall = True
        try:
            own = op._current_count(context)[0]
        finally:
            op._in_wall = False
        bm = bmesh.from_edit_mesh(me)
    # a boolean hole: its count is its number of sides, changed by cutting it again. Between two
    # flat faces the modes do it better: cut again only if they can't
    sides = cut_sides(comps[0], frames[0]) if len(comps) == 1 and not op.swap else None
    again = sides and op.segments != own and op.segments >= 3
    later = again and flat_rims(comps[0])
    if again and not later:
        err = _cut_again(op, obj, bm, comps[0], frames[0], sides, infos)
        if err is None:
            return None, True, infos
        bm = bmesh.from_edit_mesh(me)
        comps = [[f for f in bm.faces if f.select]]
        frames = [wall_frame(comps[0])]
        if frames[0] is None:
            return err, False, infos
    start = bm.copy() if later else None
    if abs(w - 1.0) > 1e-6:
        snap = bm.copy()
        for comp, frame in zip(comps, frames):
            err = wall_radius(bm, comp, frame, w, recut=len(comps) == 1)
            if err:
                _restore(bm, snap)
                snap.free()
                if start is not None:
                    start.free()
                return err, False, infos
        snap.free()
        bm.normal_update()
        bmesh.update_edit_mesh(me)
        infos.append("radius x%.2f" % w)
    if op.segments == own and (infos or sides):
        # its own count (a new radius, or a boolean hole whose count is its sides): the wall is
        # left as it is (a grid redone at the same count can still move a boolean cut's n-gons)
        _note_wall(op, obj)
        return None, True, infos or ["wall kept"]
    snap = bm.copy()
    op._in_wall = True
    op.width = 1.0
    try:
        err, ok, more = op._process(context, obj)
    finally:
        op._in_wall = False
        op.width = w
    if err and op.segments == own:
        # the modes can't redo this wall at its own count (a boolean cut held on every side):
        # nothing to change, which is fine
        bm = bmesh.from_edit_mesh(me)
        _restore(bm, snap)
        snap.free()
        bmesh.update_edit_mesh(me)
        _note_wall(op, obj)
        return None, True, ["wall kept"]
    snap.free()
    if start is not None:
        if err:
            bm = bmesh.from_edit_mesh(me)
            _restore(bm, start)
            faces = [f for f in bm.faces if f.select]
            infos = []
            if _cut_again(op, obj, bm, faces, wall_frame(faces), sides, infos) is None:
                err, ok, more = None, True, []
        start.free()
    return err, ok, infos + more


# ---------------------------------------------------------------------------
# The modes, tried in order (see "Order of _process()" in the developer notes)
# ---------------------------------------------------------------------------

class _Run:
    """What the modes tried in order share: the mesh, the selection and what was found so far.
    A try returns (err, did, infos) when it handled the selection, else None (next try)."""

    def __init__(self, op, context, obj):
        self.op, self.context, self.obj = op, context, obj
        self.me = obj.data
        self.bm = bmesh.from_edit_mesh(self.me)
        self.infos = []
        self.sel = [f for f in self.bm.faces if f.select]
        # started from an edge chain: its vertices, closed or not, its edges as vertex pairs
        self.chain_verts = None
        self.chain_closed = False
        self.chain_pairs = None
        self.grids = self.errors = self.errs = None
        self.clean = False
        self.flats, self.faces = [], len(self.bm.faces)     # the flat faces left out, by index
        self.net_first = self.net_sel = None
        self.along = 0             # and the segments of the longest curve along it (S)
        self.dense = False         # CAD lines carried along would make the part far heavier
        self.kept = self.ref = self.strip_err = self.core = None

    def width(self):
        return getattr(self.op, "width", 1.0)


def _process(op, context, obj):
    r = _Run(op, context, obj)
    flat = None
    if r.sel and engine_carved.is_known(r.bm, obj, r.sel):
        res = _try_carved(r, set())
        if res is not None:
            op._gave_all = True
            return res
    r.bm.faces.index_update()
    for f in (leave_flat_sides(r.bm, r.sel) if r.sel and not getattr(op, "_with_flats", False) else None) or ():
        f.select = False
        r.flats.append(f.index)
        r.infos[:] = ["flat faces kept"]
        op._left_flats = True
    r.sel = [f for f in r.sel if f.select]
    for attempt in (_try_outline_walls, _try_outline_arc, _try_lines, _try_edge_chain, _note_chamfer_ends, _try_hole, _try_wall, _prep_grid,
                    _try_dense_band, _find_network, _try_revolution_modes, _note_border_ngons, _try_round_part,
                    _try_network, _refuse_square_in, _try_strips, _try_band, _try_band_core, _grid_modes):
        res = attempt(r)
        if res is not None:
            if attempt in (_try_revolution_modes, _try_round_part):
                op._gave_all = True         # one part, turned around one axis
            if op.swap and res[0] and res[0].endswith("no rounded profile to change."):
                flat = flat or res      # seen as turned around an axis: a grid may still have two ways
                continue
            return flat if flat and res[0] else res


def _try_outline_walls(r):
    """Closed outlines that are no circle, picked by their edges or by the flat faces they go around:
    the walls that start there are changed as faces, then the outlines are selected again."""
    op, obj = r.op, r.obj
    found = None if op.swap else engine_curves.outline_walls(r.bm, r.sel)
    if not found:
        return None
    walls, caps = found
    r.bm.faces.index_update()
    walls, caps, picked = ({f.index for f in fs} for fs in (walls, caps, r.sel))
    by_edges = r.bm.select_mode != {"FACE"}
    lay = r.bm.faces.layers.int.new("_facetor_part")
    try:
        for f in r.bm.faces:
            f[lay] = 2 if f.index in picked else 1 if f.index in caps else 0
            f.select = f.index in walls
        err, did, infos = op._process(r.context, obj)
        bm = bmesh.from_edit_mesh(obj.data)
        lay = bm.faces.layers.int["_facetor_part"]
        if not err:
            rims = [e for e in bm.edges if any(f.select for f in e.link_faces)
                    and any(f[lay] and not f.select for f in e.link_faces)]
            flats = [f for f in bm.faces if f[lay] == 2]
            for s in (bm.faces, bm.edges, bm.verts):
                for x in s:
                    x.select = False
            for x in rims if by_edges or not flats else flats:
                x.select_set(True)
            bm.select_history.clear()
            bmesh.update_edit_mesh(obj.data)
        return err, did, infos
    finally:
        bm = bmesh.from_edit_mesh(obj.data)
        lay = bm.faces.layers.int.get("_facetor_part")
        if lay is not None:
            bm.faces.layers.int.remove(lay)


def _try_outline_arc(r):
    """0a) rounded corner of a flat outline (edges selected on an n-gon's border)."""
    op, bm, infos = r.op, r.bm, r.infos
    if r.sel:
        return None
    arcs = outline_arcs(bm)
    if not arcs:
        return None
    op._own_uvs = True       # outline_arc_rebuild fits the UVs itself
    profile = _custom_profile(op, r.context)
    for arc in arcs:
        m = len(arc["chain"]) - 1
        _had(op, m)
        err = _outline_engine(bm, arc, op.segments, op, profile, infos)
        if err:
            return err, False, infos
        infos.append("arc merged, width 0" if r.width() < 1e-4 else "arc %d -> %d" % (m, op.segments))
    bm.normal_update()
    bmesh.update_edit_mesh(r.me)
    if r.width() >= 1e-4:
        overlay_direction.note(op, r.obj, "chain")
    return None, True, infos


def _try_lines(r):
    """0) lines of edges on a surface: only these lines change, whatever the surface."""
    op, bm, infos = r.op, r.bm, r.infos
    found = None if r.sel else engine_loop.lines(bm)
    if not found:
        return None
    if op.swap and not engine_loop.columns(bm, found):
        return engine_loop.OTHER_WAY, False, infos
    if op.swap:
        return None                 # the columns between the two lines next to it
    werr = _no_width(op, "a line of edges")
    if werr:
        return werr, False, infos
    profile, new = _custom_profile(op, r.context), []
    for line, closed in found:
        m = engine_loop.count(line, closed)
        _had(op, m)
        err, pairs = engine_loop.change(bm, line, closed, op.segments, op, profile)
        if err:
            return err, False, infos
        new += pairs
        infos.append("line %d -> %d" % (m, op.segments))
    for s in (bm.faces, bm.edges, bm.verts):
        for x in s:
            x.select = False
    for a, b in new:
        edge_between(a, b).select_set(True)
    bm.select_history.clear()
    bm.normal_update()
    bmesh.update_edit_mesh(r.me)
    overlay_direction.note(op, r.obj, "chain")
    return None, True, infos


def _try_edge_chain(r):
    """0) an open chain of edges along a curve: work on the strips that run along it."""
    op, bm, infos = r.op, r.bm, r.infos
    if r.sel:
        return None
    region = edge_chain_region(bm) or _tube_ring_region(bm)
    cinfo = engine_curves.read_chain(bm) if region and (engine_loop.lines(bm) or any(len(f.verts) != 4 for f in region)) else None
    if cinfo:
        # the faces along the chain are not a grid (n-gons from an earlier change): only
        # the chain changes, the faces on each side become n-gons up to the next line
        werr = _no_width(op, "a single line of edges between n-gons")
        if werr:
            return werr, False, infos
        m = len(cinfo["chain"]) - 1
        err, N = _chain_engine(bm, cinfo, op.segments, op.swap, infos)
        if err:
            return err, False, infos
        for f in bm.faces:
            f.select = False
        for e in bm.edges:
            e.select = False
        for v in bm.verts:
            v.select = False
        for a, b in zip(N, N[1:]):
            e = edge_between(a, b)
            if e is not None:
                e.select = True
                a.select = b.select = True
        bm.select_history.clear()
        bmesh.update_edit_mesh(r.me)
        infos.append("columns 2 -> %d" % op.segments if op.swap else "line %d -> %d" % (m, op.segments))
        if not op.swap:
            overlay_direction.note(op, r.obj, "chain")
        elif cinfo.get("rail"):
            overlay_direction.note(op, r.obj, "chains", [(cinfo["rail"], False)])
        return None, True, infos
    if region:
        r.chain_verts = {v for e in bm.edges if e.select for v in e.verts}
        r.chain_closed = all(sum(1 for e in v.link_edges if e.select) == 2 for v in r.chain_verts)
        r.chain_pairs = [tuple(e.verts) for e in bm.edges if e.select]
        for f in region:
            f.select = True
        r.sel = region
    return None


def _note_chamfer_ends(r):
    """Open edge chains whose vertices close whole faces (the two end edges of a chamfer):
    processed as those faces, the new chains are selected afterwards."""
    if r.sel or r.chain_verts is not None:
        return None
    sel_e = [e for e in r.bm.edges if e.select]
    deg = {}
    for e in sel_e:
        for v in e.verts:
            deg[v] = deg.get(v, 0) + 1
    if sel_e and max(deg.values()) <= 2 and 1 in deg.values() and gather_faces(r.bm):
        r.chain_verts = set(deg)
        r.chain_pairs = [tuple(e.verts) for e in sel_e]
    return None


def _try_hole(r):
    """1) holes: only an edge loop is selected."""
    op, bm, infos = r.op, r.bm, r.infos
    if r.sel or gather_faces(bm):
        return None
    loops = selected_loops(bm)
    if not loops:
        return None
    centres = [sum((v.co for v in loop), Vector()) / len(loop) for loop in loops]
    for loop in loops:
        m = len(loop)
        _had(op, m)
        err = _hole_engine(bm, loop, op.segments, r.width(), infos)
        if err:
            return err, False, infos
        infos.append("hole %d -> %d" % (m, op.segments))
    _reselect_hole_loops(bm, centres)
    bm.normal_update()
    bmesh.update_edit_mesh(r.me)
    overlay_direction.note(op, r.obj, "loop")
    return None, True, infos


def _try_wall(r):
    """A cylinder's wall (hole, pin) as faces: the width is its radius, changed first; then the
    count with width 1, by the modes below. If they can't change this wall and the count is
    its own, the new radius alone is kept (boolean holes: n-gons held on every side)."""
    sel = r.sel
    if not sel or r.chain_verts is not None or getattr(r.op, "_in_wall", False):
        return None
    frame = wall_frame(sel)
    if frame is not None:
        comps, frames = [sel], [frame]
    else:
        comps = _face_components(sel)
        frames = [wall_frame(comp) for comp in comps]
    if all(frames):
        return r.op._wall_change(r.context, r.obj, r.bm, comps, frames, r.infos)
    return None


def _prep_grid(r):
    """CAD vertices a hair's breadth apart (tiny edges) merged, then T-junctions inside the
    selection (lines of faces ending in the middle of a face) carried on to the border or
    extra rows taken out. Kept only if it gives a quad grid (not on recesses, revolutions...)."""
    op, bm, sel, infos = r.op, r.bm, r.sel, r.infos
    if not (sel and (len(grid_faces_of(sel)) != len(sel) or tiny_edges(sel))):
        return None
    snap = bm.copy()
    if r.chain_verts:
        bm.verts.index_update()
        chain_idx = ({v.index for v in r.chain_verts},
                     [(a.index, b.index) for a, b in r.chain_pairs])
    n_tiny = collapse_tiny_edges(bm, sel)
    sel2 = [f for f in bm.faces if f.select]
    new = sel2 if _all_grid(bm, sel2, op.swap) else extend_t_columns(bm, sel2)
    good = new and _all_grid(bm, new, op.swap) and not analyse(bm, op.swap)[1]
    if good and new is not sel2 and not r.chain_verts and engine_band.too_dense(new, sel2):
        r.dense = True
        r.along = engine_band.curved_along(bm, new) if op.swap else 0
        good = False
    if good:
        if n_tiny:
            infos.append("%d tiny edge%s merged" % (n_tiny, "s" if n_tiny > 1 else ""))
        if new is not sel2:
            infos.append("T-junctions joined")
        r.sel = new
    else:
        _restore(bm, snap)
        r.sel = [f for f in bm.faces if f.select]
        if r.chain_verts:
            # the mesh was rebuilt from the copy: the chain's vertices are new objects
            bm.verts.ensure_lookup_table()
            r.chain_verts = {bm.verts[i] for i in chain_idx[0]}
            r.chain_pairs = [(bm.verts[a], bm.verts[b]) for a, b in chain_idx[1]]
    snap.free()
    return None


BAND_ONE_WAY = ("This band only changes across. Along it, its long sides are held by the faces "
                "next to them.")


def _try_dense_band(r):
    """1c) a fillet band made of CAD patches whose lines don't meet: read by the lines across it.
    Not one: its lines are carried along after all."""
    if not r.dense:
        return None
    res = _band_change(r)
    if res is None:
        # what _prep_grid had found
        n_tiny = collapse_tiny_edges(r.bm, r.sel)
        r.sel = extend_t_columns(r.bm, [f for f in r.bm.faces if f.select])
        if n_tiny:
            r.infos.append("%d tiny edge%s merged" % (n_tiny, "s" if n_tiny > 1 else ""))
        r.infos.append("T-junctions joined")
    return res


def _band_change(r):
    """The band read by its lines across, each one resampled (engine_band); None if the selection
    isn't one."""
    op, bm, infos = r.op, r.bm, r.infos
    if r.chain_verts or not r.sel:
        return None
    band = engine_band.read_band(r.sel)
    if band is None:
        return None
    if op.swap:
        if not engine_band.one_way(band, r.along):
            return None
        return BAND_ONE_WAY, False, infos
    width = getattr(op, "width", 1.0)
    if width < 1e-4:
        return "Use a width above 0. A band made of several patches can't be merged.", False, infos
    points, err = engine_band.band_points(band, op.segments, op, _custom_profile(op, r.context))
    if err:
        return err, False, infos
    lim = engine_band.widest(band, points, width)
    if lim is not None and width > 0.98 * lim:
        return ("This width makes the lines across the band meet. The most here is %.2f." % max(1.0, 0.98 * lim),
                False, infos)
    was = engine_band.own_count(band, bm.faces.active)
    _had(op, *(len(c) for c in band["counts"] if c))
    trace = []
    ok, _ = guarded(bm, lambda: engine_band.band_change(bm, band, points, trace, width))
    if not ok:
        return ("This band can't be rebuilt this way. Its new faces would tear the mesh where it joins the rest.",
                False, infos)
    infos.append("across %s -> %d" % (was, op.segments))
    bmesh.update_edit_mesh(r.me)
    overlay_direction.note(op, r.obj, "chains", trace)
    return None, True, infos


def _find_network(r):
    """The grids, whether the selection is clean, and a whole fillet network, which goes before
    the revolution / grid modes (network_first)."""
    op, bm, infos = r.op, r.bm, r.infos
    r.grids, r.errors = analyse(bm, op.swap)
    closed_verts = {v for g, _ in r.grids if any(g.cyclic) for v in g.V.values()}
    r.clean = bool(r.grids) and not r.errors and all(
        all(v in closed_verts for v in f.verts) for f in set(r.sel) - set(grid_faces_of(r.sel)))
    r.net_first = network_first(r.sel) if r.sel else None
    if r.sel and not r.net_first and not r.chain_verts:
        # a whole bevelled box with its flat faces: the flats are left out, they stay as
        # they are (a closed box was a part of revolution otherwise)
        res = network_without_flats(r.sel)
        if res:
            r.net_first, flats = res
            for f in flats:
                f.select = False
            r.sel = [f for f in r.sel if f.select]
            r.grids, r.errors = analyse(bm, op.swap)
            infos.append("flat faces kept")
    r.net_sel = list(r.sel) if r.sel else None
    return None


def _try_revolution_modes(r):
    """2) part of revolution made of pieces with different side counts (MoI): one count for all;
    then the same with a recess, a dome cut by unselected geometry, a revolution cut by a detail.
    (in the modal, a detection that failed once for this selection isn't run again: the
    mesh is back to its original state before every change)"""
    op, bm, sel = r.op, r.bm, r.sel
    if not sel or r.clean or r.net_first:
        return None
    not_modes = getattr(op, "_not_modes", None)
    bm.faces.index_update()
    skip = set()
    if not_modes is not None:
        key = (op.swap, len(bm.verts), len(bm.faces), tuple(sorted(f.index for f in sel)))
        skip = not_modes.setdefault(key, set())
    for attempt in (_try_carved, _try_revolution, _try_recess, _try_dome, _try_revolution_cut, _try_sheet):
        res = attempt(r, skip)
        if res is not None:
            return res
    return None


def _try_carved(r, skip):
    """A part turned around one axis with details cut into it: a regular polygon everywhere, the details
    follow it. When this count can't be done that way, the other modes still may."""
    op, bm, infos = r.op, r.bm, r.infos
    if "carved" in skip or r.chain_verts:
        return None
    if r.flats:
        # the flat faces selected with it are what the details are made of
        if len(bm.faces) != r.faces:
            return None
        bm.faces.ensure_lookup_table()
        for i in r.flats:
            bm.faces[i].select_set(True)
    res = _carved_change(r)
    if res is not None and not res[0]:
        return res
    if res is None:
        skip.add("carved")
    if r.flats:
        bm.faces.ensure_lookup_table()
        for i in r.flats:
            bm.faces[i].select = False
    r.sel = [f for f in bm.faces if f.select]
    return res if res and res[0] != engine_carved.CARVED_ERR and res[0] != engine_carved.FEW_ERR else None


def _carved_change(r):
    """(err, did, infos), or None when the selection isn't such a part."""
    op, bm = r.op, r.bm
    infos = [x for x in r.infos if x != "flat faces kept"]
    sel = [f for f in bm.faces if f.select]
    werr = _no_width(op, "a part of revolution with a recess")
    if werr:
        return (werr, False, infos) if engine_carved.read(bm, r.obj, sel) is not None else None
    if op.swap:
        res = engine_carved.change(bm, r.obj, sel, segments=op.segments)
    else:
        res = engine_carved.change(bm, r.obj, sel, count=op.segments)
    if res is None or op.swap and not res[2]:
        return None
    err, sides, rings, sharp = res
    same = sharp is None                # it has this number already: left as it was
    sharp = 1.0 if same else sharp
    op._sharp = min(getattr(op, "_sharp", 1.0), sharp)
    if err:
        return err, False, infos
    infos.append("rounded profile %d -> %d" % (rings, op.segments) if op.swap else
                 "around %d -> %d" % (sides, op.segments))
    if same:
        overlay_direction.note(op, None, "walk", op.segments)
        return None, True, infos
    infos.append("details cut again")
    bm.normal_update()
    bmesh.update_edit_mesh(r.me)
    overlay_direction.note(op, None, "walk", op.segments)
    return None, True, infos


def _try_revolution(r, skip):
    op, bm, sel, infos = r.op, r.bm, r.sel, r.infos
    rerr = True
    if "revolution" not in skip:
        res, rerr = revolution_rings(bm, sel)
        if not rerr and any(e.get("extra") for e in res[3]) and dome_cut_setup(bm, sel)[1] is None:
            # a ragged end across several rows that is also a dome cut by other geometry (a dish
            # cut by a step): the dome mode, made for it, goes first (as in the count proposed)
            rerr = True
        if rerr:
            skip.add("revolution")
    if rerr:
        return _try_details(r, skip)
    return _revolution_change(r, sel, res)


def _try_details(r, skip):
    """A part of revolution selected whole with details cut into it (a slot across a screw
    head): the details stay as fixed borders, the rest is rebuilt, then they're selected again."""
    bm = r.bm
    if "details" in skip or not r.sel:
        return None
    found = revolution_details(bm, r.sel)
    if found is None or _round_first(r):
        skip.add("details")
        return None
    rest, details = found
    res, err = revolution_rings(bm, rest)
    if err or (any(e.get("extra") for e in res[3]) and dome_cut_setup(bm, rest)[1] is None):
        skip.add("details")
        return None
    # a new layer moves the faces' data: elements are found again by index
    bm.faces.index_update()
    rest_i, det_i = [f.index for f in rest], [f.index for f in details]
    lay = bm.faces.layers.int.new("_facetor_detail")
    bm.faces.ensure_lookup_table()
    rest = [bm.faces[i] for i in rest_i]
    for i in det_i:
        bm.faces[i][lay] = 1
        bm.faces[i].select = False
    r.sel = rest
    try:
        res, err = revolution_rings(bm, rest)
        out = (err, False, r.infos) if err else _revolution_change(r, rest, res)
    finally:
        lay = bm.faces.layers.int.get("_facetor_detail")
        if lay is not None:
            for f in bm.faces:
                if f[lay]:
                    f.select_set(True)
            bm.faces.layers.int.remove(lay)
            bmesh.update_edit_mesh(r.me)
    if not out[1]:
        # not this way: the mesh is as it was, the other modes try (a flat slotted screw is a
        # round part with details)
        r.sel = [f for f in bm.faces if f.select]
        skip.add("details")
        return None
    out[2].append("details kept")
    return out


def _round_first(r):
    """The round part with details mode can change this selection: a straight extrusion with
    details, made for it, goes before them (a flat slotted screw head)."""
    if r.chain_verts or r.net_first:
        return False
    ref = find_round_part(r.bm, r.grids)
    if ref is None:
        return False
    try:
        err, _ = engine_round.round_plan(r.bm, r.sel + ([ref] if ref not in r.sel else []), r.op.segments, AXES)
    except Exception:
        return False
    return err is None


def _revolution_change(r, sel, res):
    op, bm, infos = r.op, r.bm, r.infos
    if op.swap:
        sides = revolution_count(bm, sel)
        old_p = revolution_profile_count(bm, sel)
        err = _revolution_engine(bm, sel, sides, infos, profile_segments=op.segments, width=r.width())
        if err:
            return err, False, infos
        infos.append("rounded profile %s -> %d" % (old_p, op.segments))
        bm.normal_update()
        bmesh.update_edit_mesh(r.me)
        overlay_direction.note(op, r.obj, "revolution", res[:2])
        return None, True, infos
    _had(op, *(len(x["verts"]) for x in res[2] if x["r"] > 0))
    err = _revolution_engine(bm, sel, op.segments, infos, width=r.width())
    if err:
        return err, False, infos
    infos.append("part of revolution -> %d" % op.segments)
    bm.normal_update()
    bmesh.update_edit_mesh(r.me)
    overlay_direction.note(op, r.obj, "revolution", res[:2])
    return None, True, infos


def _try_sheet(r, skip):
    """A piece of a part of revolution bounded by one fixed border that doesn't go round the axis
    (cut through both ends): the grid of new columns and old rows clipped by the border."""
    op, bm, infos = r.op, r.bm, r.infos
    if op.swap or "sheet" in skip:
        return None
    # read again: a mode tried before may have restored the mesh (new faces)
    sel = [f for f in bm.faces if f.select]
    s = engine_fixed.read_sheet(bm, sel)
    if s is None:
        skip.add("sheet")
        return None
    werr = _no_width(op, "a piece of a part of revolution cut through both ends")
    if werr:
        return werr, False, infos
    old = engine_fixed.sheet_count(s)
    err = engine_fixed.sheet_change(bm, sel, op.segments, s)
    if err:
        return err, False, infos
    infos.append("piece of revolution %d -> %d" % (old, op.segments))
    bm.normal_update()
    bmesh.update_edit_mesh(r.me)
    return None, True, infos


def _engine_failed(infos):
    """The engine broke: the old code takes over, but it shows: the traceback in the system console
    and a note in the operator's info, so a real test sees it."""
    traceback.print_exc()
    infos.append("general engine failed, old code used")


def _outline_engine(bm, arc, count, op, profile, infos):
    """Same for an outline arc."""
    if engine.USE_ENGINE:
        try:
            return engine_curves.outline_change(bm, arc, count, op, profile)
        except Exception:
            _engine_failed(infos)
    return outline_arc_rebuild(bm, arc, count, op, profile)


def _hole_engine(bm, loop, count, width, infos):
    """Same for a hole's rim."""
    if engine.USE_ENGINE:
        try:
            return engine_curves.hole_change(bm, loop, count, width)
        except Exception:
            _engine_failed(infos)
    return hole_rebuild(bm, loop, count, width)


def _strip_engine(bm, faces, count, width, trace, infos):
    """Same for a messy strip."""
    if engine.USE_ENGINE:
        try:
            return engine_curves.strip_change(bm, faces, count, width=width, trace=trace)
        except Exception:
            _engine_failed(infos)
    return strip_rebuild(bm, faces, count, width=width, trace=trace)


def _chain_engine(bm, cinfo, count, swap, infos):
    """Same for an edge chain between n-gons: the chain itself, or its columns (S)."""
    if engine.USE_ENGINE:
        try:
            if swap:
                return engine_curves.chain_columns_change(bm, cinfo, count)
            return engine_curves.chain_change(bm, cinfo, count)
        except Exception:
            _engine_failed(infos)
    if swap:
        return chain_only_columns(bm, cinfo, count)
    return chain_only_rebuild(bm, cinfo, count)


def _stacked_engine(bm, parts, count, trace, infos):
    """Same for strips stacked along one curve."""
    if engine.USE_ENGINE:
        try:
            return engine_curves.stacked_change(bm, parts, count, trace=trace)
        except Exception:
            _engine_failed(infos)
    return stacked_rebuild(bm, parts, count, trace=trace)


def _revolution_engine(bm, sel, count, infos, profile_segments=None, width=1.0):
    """The general engine first; the old rebuild if the engine breaks before touching the mesh
    (inside guarded the mesh is restored and the selection's elements are gone: no retry)."""
    if engine.USE_ENGINE:
        try:
            return engine.revolution_change(bm, sel, count, profile_segments=profile_segments, width=width)
        except Exception:
            _engine_failed(infos)
    return revolution_rebuild(bm, sel, count, profile_segments=profile_segments, width=width)


def _cut_engine(bm, sel, count, infos, profile_segments=None):
    """Same for a part of revolution cut by a detail."""
    if engine.USE_ENGINE:
        try:
            return engine.cut_change(bm, sel, count, profile_segments=profile_segments)
        except Exception:
            _engine_failed(infos)
    return revolution_cut_rebuild(bm, sel, count, profile_segments=profile_segments)


def _round_engine(bm, faces, count, infos):
    """Same for a round part with details, before the mesh changes: (err, plan) for _round_build."""
    if engine.USE_ENGINE:
        try:
            err, s = engine_round.round_plan(bm, faces, count, AXES)
            return err, ("engine", s)
        except Exception:
            _engine_failed(infos)
    err, data = profile_reduce(bm, faces, count, AXES)
    return err, ("old", data)


def _round_build(bm, plan):
    """The change planned by _round_engine; returns the overlay data (profile_reduce's shape)."""
    kind, data = plan
    if kind == "engine":
        return engine_round.build_round(bm, data)
    apply_profile(bm, data)
    return data


def _dome_engine(bm, sel, count, infos, profile_segments=None, data=None):
    """Same for a dome cut by unselected geometry."""
    if engine.USE_ENGINE:
        try:
            return engine.dome_change(bm, sel, count, profile_segments=profile_segments, data=data)
        except Exception:
            _engine_failed(infos)
    return dome_cut_rebuild(bm, sel, count, profile_segments=profile_segments, data=data)


def _recess_engine(infos):
    """The rebuild of a part of revolution with a recess, once its walls are joined: the general
    engine first, the old code if the engine breaks before touching the mesh."""
    def rebuild(bm, faces, count, profile_segments=None):
        if engine.USE_ENGINE:
            try:
                return engine.recess_change(bm, faces, count, profile_segments=profile_segments)
            except Exception:
                _engine_failed(infos)
        return _revolution_clip_rebuild(bm, faces, count, profile_segments)
    return rebuild


def _try_recess(r, skip):
    """Same, but cut by a detail (slot, recess): the detail is kept as it is."""
    if "recess" in skip:
        return None
    with _clip_cache():
        res = _recess_change(r.op, r.bm, r.me, r.sel, r.infos)
    if res is not None:
        return res
    skip.add("recess")
    return None


def _try_dome(r, skip):
    """A dome cut by unselected geometry (bar across a dish): the cut edge is kept."""
    if "dome" in skip:
        return None
    res = _dome_change(r.op, r.bm, r.me, r.sel, r.infos)
    if res is not None:
        return res
    skip.add("dome")
    return None


def _try_revolution_cut(r, skip):
    op, bm, sel, infos = r.op, r.bm, r.sel, r.infos
    cdata, cerr = (None, True) if "cut" in skip else revolution_cut_rings(bm, sel)
    if cerr or len(cdata["order"]) < 2:
        skip.add("cut")
        return None
    if _no_width(op, "a part of revolution cut by a detail"):
        return _no_width(op, "a part of revolution cut by a detail"), False, infos
    if op.swap:
        sides = revolution_clip_count(bm, sel) or revolution_cut_count(bm, sel)
        if sides < 3:
            return None
        old_p = revolution_cut_profile_count(bm, sel)
        err = _cut_engine(bm, sel, sides, infos, profile_segments=op.segments)
        if err:
            return err, False, infos
        infos.append("rounded profile %s -> %d" % (old_p, op.segments))
        bm.normal_update()
        bmesh.update_edit_mesh(r.me)
        overlay_direction.note(op, r.obj, "walk", op.segments)
        return None, True, infos
    if (revolution_clip_count(bm, sel) or revolution_cut_count(bm, sel) or 3) < 3:
        return None             # two columns of a wider part
    if _gives_way(op, "cut"):
        return "A detail is cut into this part.", False, infos
    err = _cut_engine(bm, sel, op.segments, infos)
    if not err:
        infos.append("round part with recess -> %d" % op.segments)
        bm.normal_update()
        bmesh.update_edit_mesh(r.me)
        overlay_direction.note(op, r.obj, "walk", op.segments)
        return None, True, infos
    return None


def _note_border_ngons(r):
    """Last segment of a fillet notched by cut-outs (an n-gon) selected with it: kept as it is.
    Then the round part reference, unless started from an edge chain (the faces along it are
    the part: a cap they touch isn't a "round part" reference) or a network."""
    op, bm = r.op, r.bm
    if r.sel:
        r.sel = [f for f in bm.faces if f.select]
        r.grids, r.errs = analyse(bm, op.swap)
    r.kept = _border_ngons(r.sel, r.grids, r.errs) if r.sel else None
    if r.kept:
        for f in r.kept:
            f.select = False
        r.sel = [f for f in bm.faces if f.select]
        r.grids, r.errors = analyse(bm, op.swap)
        r.infos.append("%d n-gon%s kept" % (len(r.kept), "s" if len(r.kept) > 1 else ""))
    r.ref = None if (r.kept or r.chain_verts or r.net_first) else find_round_part(bm, r.grids)
    return None


def _try_round_part(r):
    """2b) round part with details (slotted screw head...)."""
    op, bm, sel, infos, ref = r.op, r.bm, r.sel, r.infos, r.ref
    if ref is None:
        return None
    werr = _no_width(op, "a round part with details")
    if werr:
        return werr, False, infos
    faces = (sel or gather_faces(bm)) + ([ref] if ref not in sel else [])
    perr, plan = _round_engine(bm, faces, op.segments, infos)
    if perr:
        return perr, False, infos
    picked = [f for f in faces if f.select]
    data = _round_build(bm, plan)
    if data[6]:
        # its wall was cut again: still selected afterwards
        axis, region = data[4][1], data[6]
        bm.normal_update()
        for f in picked + [f for v in ordered(region) for f in v.link_faces if abs(f.normal.dot(axis)) < 0.5
                           and all(x in region for x in f.verts)]:
            if f.is_valid:
                f.select_set(True)
    bmesh.update_edit_mesh(r.me)
    overlay_direction.note(op, r.obj, "circle", data)
    infos.append("round part -> %d" % op.segments)
    return None, True, infos


def _try_network(r):
    """2c) fillets joined by corners where three of them meet (a box bevelled on all its edges)."""
    op, bm, sel, infos, net_first = r.op, r.bm, r.sel, r.infos, r.net_first
    if not (sel and (r.errors or not r.grids or net_first)):
        return None
    # (found before for this same selection: not searched again)
    net, nerr = (net_first, None) if net_first and sel == r.net_sel else bevel_network(sel)
    if nerr:
        return refusal(sel, nerr), False, infos
    if not net:
        return None
    if op.swap:
        return "This part has only one direction to change.", False, infos
    profile = _custom_profile(op, r.context, update=False)
    res = {}
    merge = r.width() < 1e-4

    def rebuild():
        if merge:
            res["err"], res["points"] = network_collapse(bm, net)
        else:
            # the width first, the same for the whole network (the corners join
            # several fillets), then the segments
            w = getattr(op, "width", 1.0)
            res["err"] = network_scale(net, w, bm) if abs(w - 1.0) > 1e-6 else None
            if res["err"] is None:
                op.width = 1.0
                try:
                    res["err"] = network_rebuild(bm, net, op.segments, op, profile)
                finally:
                    op.width = w
        return res["err"] is None
    ok, _ = guarded(bm, rebuild)
    ps = op.profile_shape
    if not ok and not merge and op.shape == "ROUND" and 0.0 < ps < 0.01:
        # a hair above 0 the corners are too small to be built (their faces have no
        # area left): the square profile, which looks the same
        sel = r.sel = [f for f in bm.faces if f.select]
        net, nerr = bevel_network(sel)
        if net and not nerr:
            op.profile_shape = 0.0
            try:
                ok, _ = guarded(bm, rebuild)
            finally:
                op.profile_shape = ps
    if not ok:
        return (res.get("err") or "These fillets can't be rebuilt with this number of segments. "
                "Their new faces would tear the mesh where they join the rest."), False, infos
    if merge:
        # the sharp edges left, selected
        pts = res["points"] or []
        for f in bm.faces:
            f.select = False
        for e in bm.edges:
            e.select = False
        kd = mathutils.kdtree.KDTree(len(pts))
        for i, p in enumerate(pts):
            kd.insert(p, i)
        kd.balance()
        span = max((p - pts[0]).length for p in pts) if pts else 1.0
        for v in bm.verts:
            v.select = bool(pts) and kd.find(v.co)[2] < 1e-6 * (span or 1.0)
        for e in bm.edges:
            e.select = e.verts[0].select and e.verts[1].select
        bm.select_history.clear()
        infos.append("bevel merged, width 0")
        bm.normal_update()
        bmesh.update_edit_mesh(r.me)
        return None, True, infos
    _had(op, *net.get("counts", [net["count"]]))
    infos.append("fillets %s -> %d" % ("/".join(map(str, net.get("counts", [net["count"]]))),
                                       op.segments))
    infos.append("%d corner%s" % (len(net["corners"]), "s" if len(net["corners"]) > 1 else ""))
    bm.normal_update()
    bmesh.update_edit_mesh(r.me)
    overlay_direction.note(op, r.obj, "grid", (net.get("plans") or [])[:overlay_direction.MAX_LINES])
    return None, True, infos


def _refuse_square_in(r):
    """Fillets squared inward (shape 0) whose welded corners couldn't be read as a network
    (bevel_network takes the usual ones); the strip modes would fold them."""
    if r.sel and square_in_corners(r.sel):
        return ("Select every fillet around these corners, undo first to go back. The fillets "
                "have a square inward profile and their corners can't be read."), False, r.infos
    return None


def _try_strips(r):
    """3) messy strip (n-gons / T-junctions from CAD): rebuilt from its two ends (n-gons that
    are quads with T-junctions on the border go to the grid mode when it can change them)."""
    op, bm, sel, infos = r.op, r.bm, r.sel, r.infos
    if not (sel and (r.errors or len(grid_faces_of(sel)) != len(sel) or
                     (any(len(f.verts) != 4 for f in sel) and
                      not _grid_ok(bm, r.grids, r.errors, op.segments, op)))):
        return None
    stacked = None
    for comp in _face_components(sel):
        info, err = strip_check(comp)
        if err:
            stacked = stacked_strips(comp) if len(_face_components(sel)) == 1 else None
            r.strip_err = err
            break
    else:
        if not op.swap and getattr(op, "_gives_way", None) == "":
            for comp in _face_components(sel):
                info, _ = strip_check(comp)
                n = info["count"] if "count" in info else len(info["A"]) - (0 if info["closed"] else 1)
                if engine_field.other_count(r.obj, bm, comp, n):
                    _gives_way(op, "strip")
                    return "This strip's border isn't one plain curve.", False, infos
        trace = []
        for comp in _face_components(sel):
            if not all(f.is_valid for f in comp):
                # rebuilding a previous piece changed this one (pieces touching at a corner)
                return STRIPS_TOUCH, False, infos
            info, _ = strip_check(comp)
            if info:
                _had(op, info["count"] if "count" in info else len(info["A"]) - (0 if info["closed"] else 1))
            err = _strip_engine(bm, comp, op.segments, r.width(), trace, infos)
            if err:
                return err, False, infos
            infos.append("strip -> %d" % op.segments)
        op._gave_all = True
        bmesh.update_edit_mesh(r.me)
        overlay_direction.note(op, r.obj, "chains", trace)
        return None, True, infos

    if stacked:
        werr = _no_width(op, "strips stacked along one curve")
        if werr:
            return werr, False, infos
        old = sorted({info.get("count", len(info["A"]) - 1) for _, info in stacked})
        _had(op, *old)
        trace = []
        err = _stacked_engine(bm, stacked, op.segments, trace, infos)
        if err:
            return err, False, infos
        infos.append("strips %s -> %d" % ("/".join(map(str, old)), op.segments))
        bmesh.update_edit_mesh(r.me)
        overlay_direction.note(op, r.obj, "chains", trace)
        return None, True, infos
    return None


def _try_band(r):
    """3b) a band made of CAD patches that no grid was found in."""
    return _band_change(r) if r.sel and not r.op.swap and (r.errors or not r.grids) else None


def _try_band_core(r):
    """3c) band whose ends are messy CAD corners: rebuild the clean part, keep the corners.
    Still no grid: last resort, a round part whose largest face is the reference, else refused."""
    op, bm, sel, infos = r.op, r.bm, r.sel, r.infos
    r.core = band_core(sel) if sel and (r.errors or not r.grids) else None
    if r.core is not None and 2 * len(r.core) < len(sel) and _gives_way(op, "partly"):
        op._left_out = len(sel) - len(r.core)
        return SEVERAL, False, infos
    if r.core is not None and 4 * len(r.core) < len(sel):
        return SEVERAL, False, infos        # what would change is a detail of the selection
    if r.core is not None:
        r.grids, r.errors = analyse(bm, op.swap, r.core)
        core_set = set(r.core)
        for f in sel:
            if f not in core_set:
                f.select = False
    if not (r.errors or not r.grids):
        return None
    if not sel:
        return None, False, infos
    perr, plan = _round_engine(bm, sel, op.segments, infos)
    if not perr and _no_width(op, "a round part with details"):
        return _no_width(op, "a round part with details"), False, infos
    if not perr:
        data = _round_build(bm, plan)
        bmesh.update_edit_mesh(r.me)
        overlay_direction.note(op, r.obj, "circle", data)
        infos.append("round part -> %d" % op.segments)
        return None, True, infos
    if has_bevel_poles(sel):
        if ball(sel):
            return BALL_ERR, False, infos
        return ("Select every fillet around these corners, the whole bevel. Where three fillets "
                "meet they change together."), False, infos
    return refusal(sel, r.errors[0] if r.errors else (r.strip_err or perr), r.obj), False, infos


def _grid_modes(r):
    """4) clean quad grids (cylinders, tubes, bevels, fillets): merged at width 0, else
    resampled."""
    r.op._own_uvs = True               # execute_plan transfers the UVs itself
    if len(r.grids) > 1 and r.sel and not r.chain_verts and _in_pieces(r) and _gives_way(r.op, "partly"):
        return SEVERAL, False, r.infos
    if r.width() < 1e-4:
        return _grid_width_zero(r)
    if abs(r.width() - 1.0) > 1e-6 and r.sel and not r.chain_verts and len(r.grids) == 1 \
            and r.grids[0][0].cyclic[r.grids[0][1]] and not all(r.grids[0][0].cyclic):
        # counting around a ring: the width is the one of its rounded profile
        res, err = revolution_rings(r.bm, r.sel)
        if not err:
            op = r.op
            was = revolution_count(r.bm, r.sel)
            err = _revolution_engine(r.bm, r.sel, op.segments, r.infos, width=r.width())
            if err:
                return err, False, r.infos
            r.infos.append("around %s -> %d" % (was, op.segments))
            r.bm.normal_update()
            bmesh.update_edit_mesh(r.me)
            overlay_direction.note(op, r.obj, "sides", res[:2])
            return None, True, r.infos
    return _grid_change(r)


def _left_round(r, held):
    """How many faces of a round surface are selected but in none of the grids that change."""
    if not r.sel or r.chain_verts or r.core is not None:
        return 0
    rest = [f for f in r.sel if f.select and f not in held]
    return sum(len(p) for p in _face_components(rest) if areas.bends(p))


def _in_pieces(r):
    """True when a surface selected with others is cut into several grids (a fillet with a hole across
    it): each piece would get the count of the whole."""
    grid_of = {f: i for i, (g, _) in enumerate(r.grids) for f in g.fset}
    parts = creased_parts(r.sel)
    return 1 < len(parts) <= 12 and any(len({grid_of[f] for f in p if f in grid_of}) > 1 for p in parts)


def _grid_width_zero(r):
    """Width 0: the bevel is merged back into a sharp edge."""
    op, bm, infos = r.op, r.bm, r.infos
    grids = _chain_dirs(r.grids, r.chain_verts if r.chain_closed else None, op.swap)
    if all(resample_bands(g, d) == [] for g, d in grids):
        return NOT_ROUND, False, infos
    around = [g for g, d in grids if g.cyclic[d] and not g.cyclic[1 - d] and resample_bands(g, d) == [None]
              and resample_bands(g, 1 - d)]
    if around and len(around) == len(grids):
        # a round wall counted by its sides, with its fillet: the fillet is what goes, the sides are
        # changed first
        if any(direction_stats(g, d)[0] != op.segments for g, d in grids):
            width, op.width = op.width, 1.0
            try:
                err, did, more = op._process(r.context, r.obj)
            finally:
                op.width = width
            if err:
                return err, False, infos
            again = _Run(op, r.context, r.obj)
            again.grids, again.errors = analyse(again.bm, op.swap)
            if again.errors or not again.grids:
                return "Change the number of segments first, then the width. Both can't be done at once here.", False, infos
            r, bm = again, again.bm
            infos += more
            grids = _chain_dirs(r.grids, None, False)
        grids = [(g, 1 - d) for g, d in grids]
    for f in bm.faces:
        f.select = False
    corner_verts = []

    def collapse():
        for g, dirn in grids:
            # a ring with fillets both ways, like a box bevelled in two passes
            err, pts = collapse_ring(bm, g)
            if err or pts is not None:
                if err:
                    infos.append(err)
                    return False
                corner_verts.extend(pts)
                continue
            for band in resample_bands(g, dirn):
                gg = g if band is None else _subgrid(g, dirn, band[0], band[1])
                err, pts = collapse_to_corners(bm, gg, dirn)
                if err:
                    infos.append(err)
                    return False
                corner_verts.extend(pts)
        return True
    ok, _ = guarded(bm, collapse)
    if not ok:
        return (infos[-1] if infos and infos[-1].endswith(".") else
                "This bevel is joined to the rest of the mesh in a way that can't be merged safely."), False, infos
    for e in bm.edges:
        e.select = False
    for v in bm.verts:
        v.select = False
    # the merged vertices (one per corner point) and the sharp edge between them
    near = {v for v in bm.verts for c in corner_verts if (v.co - c).length < 1e-6 * (1 + c.length)}
    for v in near:
        v.select = True
    for e in bm.edges:
        if e.verts[0] in near and e.verts[1] in near:
            e.select = True
    bm.select_history.clear()
    bm.normal_update()
    bmesh.update_edit_mesh(r.me)
    infos.insert(0, "bevel merged, width 0")
    return None, True, infos


def _grid_change(r):
    """The grids resampled to the new count; started from an edge chain, the new chain is
    selected afterwards instead of the faces."""
    op, bm, infos, me = r.op, r.bm, r.infos, r.me
    chain_verts, chain_closed, chain_pairs = r.chain_verts, r.chain_closed, r.chain_pairs
    # a flat cap cut into strips (bottom of a blind hole) would hold every vertex of the
    # outline: joined into one n-gon first. Only here: in the modes above, that n-gon would
    # become the "round part" reference face.
    grid_faces = [f for g, _ in r.grids for f in g.fset]
    left = _left_round(r, set(grid_faces))
    if left:
        # a round surface that reads as no grid: not left out without a word
        if _gives_way(op, "partly"):
            op._left_out = left
        return SEVERAL, False, infos
    if grid_faces and merge_caps(bm, grid_faces):
        infos.append("cap joined")
    profile = _custom_profile(op, r.context)
    # a ring around a tube: its sides change (an open chain keeps the automatic direction)
    grids = _chain_dirs(r.grids, chain_verts if chain_closed else None, op.swap)
    plans = []
    # faces of the grids outside the bands that change (the wall of a cylinder whose fillet
    # changes): still selected afterwards, so S then works on the whole part
    untouched = set()
    for g, dirn in grids:
        untouched |= set(g.fset)
        for band in resample_bands(g, dirn):
            if band is None:
                gg, n_old = g, direction_stats(g, dirn)[0]
                kind = "around" if g.cyclic[dirn] else "across"
            else:
                gg, n_old = _subgrid(g, dirn, band[0], band[1]), band[1] - band[0]
                kind = "fillet"
            _had(op, n_old)
            err, plan = grid_plan(bm, gg, dirn, op.segments, op, profile, infos)
            if err:
                return err, False, infos
            untouched -= set(gg.fset)
            plans.append(plan)
            infos.append("%s %d -> %d" % (kind, n_old, op.segments))
    if not plans:
        return NOT_ROUND, False, infos
    for f in bm.faces:
        f.select = False

    def do():
        for plan in plans:
            grid_build(bm, plan)
        return True
    # started from an edge chain: the new chain is selected afterwards, not the faces
    chain_pick = None
    chain_pos = [v.co.copy() for v in chain_verts if v.is_valid] if chain_verts else []
    if chain_verts and not op.swap:
        # every profile that is one of the selected chains (both ends of a chamfer...)
        hits = [(len(chain_verts & set(prof)), p_i, k) for p_i, plan in enumerate(plans)
                for k, prof in enumerate(plan["profs"])]
        best = max((h[0] for h in hits), default=0)
        if best:
            chain_pick = [(p_i, k) for n, p_i, k in hits if n == best or n >= 2]
    ok, _ = guarded(bm, do)
    if not ok:
        why = next((p["error"] for p in plans if p.get("error")), None)
        return why or ("This part can't be rebuilt with this number of segments. Its new faces would tear "
                       "the mesh where it joins the rest."), False, infos
    op._gave_all = True
    overlay_direction.note(op, r.obj, "grid", plans)
    for f in untouched:
        if f.is_valid:
            f.select = True
    if r.core is not None:
        infos.append("ends kept")
    prof = None
    if chain_pick:
        prof = [plans[p_i]["new_profs"][k] for p_i, k in chain_pick]
    elif chain_pairs and all(a.is_valid and b.is_valid and edge_between(a, b) for a, b in chain_pairs):
        # the chain itself was left as it is (e.g. a fillet band changed beside it): kept
        for e in bm.edges:
            e.select = False
        for v in bm.verts:
            v.select = False
        for f in bm.faces:
            f.select = False
        for a, b in chain_pairs:
            edge_between(a, b).select_set(True)
        bm.select_flush_mode()
        bm.select_history.clear()
        bm.normal_update()
        bmesh.update_edit_mesh(me)
        return None, True, infos
    elif chain_pos:
        # other direction changed: the line of the chain's direction nearest the old chain
        # (so S back still works on the chain's direction)
        best = None
        for plan in plans:
            nps = plan["new_profs"]
            if not nps or len({len(p) for p in nps}) != 1:
                continue
            for i in range(len(nps[0])):
                line = [p[i] for p in nps]
                d = sum(min((v.co - c).length for c in chain_pos) for v in line) / len(line)
                if best is None or d < best[0]:
                    best = (d, line)
        prof = [best[1]] if best else None
    if prof is not None:
        for f in bm.faces:
            f.select = False
        for e in bm.edges:
            e.select = False
        for v in bm.verts:
            v.select = False
        for line in prof:
            line = list(line) + (list(line[:1]) if chain_closed else [])
            for a, b in zip(line, line[1:]):
                e = edge_between(a, b)
                if e is not None:
                    e.select = True
                    a.select = b.select = True
        bm.select_history.clear()
        bm.normal_update()
        bmesh.update_edit_mesh(me)
        return None, True, infos
    bm.select_flush_mode()
    bm.normal_update()
    bmesh.update_edit_mesh(me)
    return None, True, infos
