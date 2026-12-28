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

"""How many segments the selection has: the number shown at Alt+B and after S. It follows the order of
process._process by hand: change both together."""

import bmesh

from . import areas, engine_band, engine_carved, engine_curves, engine_field, engine_loop, engine_patches, engine_thread
from . import process as proc
from .corners import bevel_network, network_first, network_without_flats
from .core import direction_stats, grid_profiles, ordered, turning_points
from .dome import dome_cut_counts
from .grid import collapse_tiny_edges, extend_t_columns, resample_bands, tiny_edges
from .holes import cut_sides, selected_loops, wall_frame
from .outline import outline_arcs
from .process import _all_grid, _border_ngons, _chain_dirs, _grid_ok, _tube_ring_region
from .recess import recess_counts, revolution_clip_count, revolution_clip_profile_count
from .revolution import (
    revolution_count,
    revolution_cut_count,
    revolution_cut_profile_count,
    revolution_details,
    revolution_profile_count,
    revolution_rings,
)
from .selection import (analyse, band_core, directions, faces_in_rims, find_round_part, gather_faces, grid_faces_of,
                        leave_flat_sides, main_direction)
from .strips import edge_chain_region, stacked_strips, strip_check


def _grid_count(g, d):
    """The count of a grid along d, (number, closed): the one of its longest arc when it has flat
    parts too, (None, None) when nothing is round that way."""
    bands = resample_bands(g, d)
    if not bands:
        return None, None
    if bands[0] is not None:
        return max(hi - lo for lo, hi in bands), False
    return direction_stats(g, d)[0], g.cyclic[d]


MOST_FACES = 30000      # about 20 s of work


def _too_many(op, bm):
    """An error when the count would make so many faces that Blender would stop answering for
    long: a step can't be interrupted."""
    was = getattr(op, "_was", {}).get(op.swap) or getattr(op, "other_was" if op.swap else "main_was", -1)
    sel = [f for f in bm.faces if f.select]
    if not was or was < 1 or op.segments <= max(was, 64) or not sel:
        return None
    n = len(sel) * op.segments / was
    net = network_first(sel)
    if net:
        n += 0.75 * len(net["corners"]) * op.segments ** 2
    if n < MOST_FACES:
        return None
    return "Use fewer segments. This number would make about %d faces." % round(n, -3)


def _count_of(op, obj, bm=None, left=()):
    """The count of the operator's current direction on one object, (number, closed), or None:
    nothing selected there. bm: a copy of its mesh, selected otherwise. left: the flat faces selected too,
    left out of the count."""
    bm = bm or bmesh.from_edit_mesh(obj.data)
    picked = [f for f in bm.faces if f.select]
    carved = engine_carved.counts(bm, obj, picked, True) if engine_carved.RECESS_KEY in obj.data and not left else None
    if carved and carved[1 if op.swap else 0]:
        return carved[1 if op.swap else 0], not op.swap     # changed here before: known, not guessed
    walls = engine_curves.outline_walls(bm, picked)
    if walls:
        # closed outlines that are no circle: their walls' count
        if op.swap:
            return None, None
        bm.faces.index_update()
        walls = {f.index for f in walls[0]}
        bm = bm.copy()
        for f in bm.faces:
            f.select = f.index in walls
        return _count_of(op, obj, bm)
    thread = engine_thread.is_thread(bm, picked) if picked else ""
    if thread == "whole" and op.swap:
        return None, None           # one direction only
    found = engine_thread.thread_count(bm, obj) if thread and not op.swap else None
    if found:
        return found, True
    flats = leave_flat_sides(bm, picked) if picked else None
    if flats:
        # selected with the round surfaces, left out of the count and of the change
        try:
            for f in flats:
                f.select = False
            return _count_of(op, obj, bm, flats)
        finally:
            for f in flats:
                f.select = True
    whole = bm
    arcs = outline_arcs(bm)
    if arcs:
        act = bm.select_history.active
        pick = next((a for a in arcs if act in a["chain"] or
                     (isinstance(act, bmesh.types.BMEdge) and act.verts[0] in a["chain"]
                      and act.verts[1] in a["chain"])), arcs[0])
        # one direction only (S has nothing to switch to)
        return (None, None) if op.swap else (len(pick["chain"]) - 1, False)
    chain_verts = None
    from_chain = False
    found = engine_loop.lines(bm)
    if found:
        act = bm.select_history.active
        ends = set(act.verts) if isinstance(act, bmesh.types.BMEdge) else {act}
        line, closed = next((x for x in found if ends <= set(x[0])), found[0])
        if op.swap:
            # the columns between the two lines next to it (two now), on a straight stretch
            return (2, False) if engine_loop.columns(bm, found) else (None, None)
        return engine_loop.count(line, closed), closed
    if not any(f.select for f in bm.faces):
        region = edge_chain_region(bm)
        ring = False
        if not region:
            region = _tube_ring_region(bm)
            ring = bool(region)
        if region and any(len(f.verts) != 4 for f in region):
            cinfo = engine_curves.read_chain(bm)
            if cinfo:
                # S: the columns between the chain's two neighbour lines (two now)
                return (2, False) if op.swap else (len(cinfo["chain"]) - 1, False)
        from_chain = bool(region)
        if region:
            # counted on a copy with the faces along the chain selected: the edit mesh
            # keeps its edge selection, so process() still sees a chain (and selects the
            # new one afterwards)
            bm.faces.index_update()
            bm.verts.index_update()
            idx = [f.index for f in region]
            vidx = {v.index for e in bm.edges if e.select for v in e.verts}
            bm = bm.copy()
            bm.faces.ensure_lookup_table()
            bm.verts.ensure_lookup_table()
            for i in idx:
                bm.faces[i].select = True
            if ring:
                chain_verts = {bm.verts[i] for i in vidx}
    if not any(f.select for f in bm.faces) and not gather_faces(bm):
        loops = selected_loops(bm)
        if loops:
            return (None, None) if op.swap else (len(turning_points([v.co for v in loops[0]])), True)
    old_verts = None
    sel0 = [f for f in bm.faces if f.select]
    net = network_first(sel0) if sel0 and not from_chain else None
    if sel0 and not net and not from_chain:
        net = (network_without_flats(sel0) or (None,))[0]
    if net:
        # a fillet network (whole): the fillets' count, one direction
        return (None, None) if op.swap else (net["count"], False)
    if sel0 and not from_chain and not op.swap:
        # a boolean hole's wall: its number of sides
        frame = wall_frame(sel0)
        sides = cut_sides(sel0, frame) if frame else None
        if sides:
            return sides, True
    if sel0 and (len(grid_faces_of(sel0)) != len(sel0) or tiny_edges(sel0)):
        # CAD tiny edges / T-junctions inside the selection: counted as process() will
        # fix them (on a copy)
        bmc = bm.copy()
        collapse_tiny_edges(bmc, [f for f in bmc.faces if f.select])
        selc = [f for f in bmc.faces if f.select]
        before = set(bmc.verts)
        newc = selc if _all_grid(bmc, selc, op.swap) else extend_t_columns(bmc, selc)
        if newc and _all_grid(bmc, newc, op.swap) and not analyse(bmc, op.swap)[1]:
            if newc is not selc and not from_chain and engine_band.too_dense(newc, selc):
                # a band made of CAD patches: read by its lines across, nothing carried,
                # one direction only
                band = engine_band.read_band(sel0)
                if band and not op.swap:
                    return engine_band.own_count(band, bm.faces.active), False
                if band and engine_band.one_way(band, engine_band.curved_along(bmc, newc)):
                    return None, None
            bm = bmc
            if newc is not selc:
                old_verts = before
    grids, errs = analyse(bm, op.swap)
    sel = [f for f in bm.faces if f.select]
    closed_verts = {v for g, _ in grids if any(g.cyclic) for v in g.V.values()}
    clean = bool(grids) and not errs and all(
        all(v in closed_verts for v in f.verts) for f in set(sel) - set(grid_faces_of(sel)))
    if sel and not clean:
        carved = engine_carved.counts(bm, obj, ordered(sel + list(left))) if bm is whole and not from_chain else None
        if carved and carved[1 if op.swap else 0]:
            return carved[1 if op.swap else 0], not op.swap
        det = revolution_details(bm, sel) if revolution_rings(bm, sel)[1] is not None else None
        if det:
            # a whole part of revolution with details cut into it, kept as fixed borders
            rest = det[0]
            n = revolution_profile_count(bm, rest) if op.swap else revolution_count(bm, rest)
            if n:
                return n, not op.swap
        dc = dome_cut_counts(bm, sel)
        if dc and dc[1 if op.swap else 0]:
            return dc[1 if op.swap else 0], not op.swap
        if revolution_rings(bm, sel)[1] is not None:
            rc = recess_counts(obj.data, bm, sel)
            if rc and rc[1 if op.swap else 0]:
                return rc[1 if op.swap else 0], not op.swap
            # a dish selected with the bar on it (after the recess mode, as in _process)
            dc = dome_cut_counts(bm, sel, split=True)
            if dc and dc[1 if op.swap else 0]:
                return dc[1 if op.swap else 0], not op.swap
        sides = revolution_count(bm, sel)
        if not sides:
            # rings with the vertices of a detail (a screw's recess): its turned surfaces say it
            sides = revolution_clip_count(bm, sel) or revolution_cut_count(bm, sel)
            own = engine_patches.axis_count(bm, obj) if sides else None
            if own and abs(own - sides) > 0.1 * sides:
                sides = own         # (nearly the same: the ring's vertices are the exact count)
        if sides and sides < 3:
            sides = None        # two columns of a wider part, no closed ring
        if op.swap and sides:
            n = revolution_profile_count(bm, sel) if revolution_rings(bm, sel)[1] is None \
                else (revolution_clip_profile_count(bm, sel) or revolution_cut_profile_count(bm, sel))
            if n:
                return n, False
        if sides:
            # S on a part with nothing rounded in its profile (a cone, a plain cylinder):
            # one direction only, its sides aren't the count of the other one
            return (None, None) if op.swap else (sides, True)
    if _border_ngons(sel, grids, errs):
        return _grid_count(*grids[0])
    if sel and (errs or not grids):
        net, nerr = bevel_network(sel)
        if net:
            # fillets joined by corners: one direction only (the fillets' segments)
            return (None, None) if op.swap else (net["count"], False)
    ref = None if from_chain else find_round_part(bm, grids)
    if ref is not None:
        return (None, None) if op.swap else (len(ref.verts), True)
    if sel and (len(grid_faces_of(sel)) != len(sel) or
                (any(len(f.verts) != 4 for f in sel) and
                 not _grid_ok(bm, grids, errs, None, op))):
        info, err = strip_check(sel)
        if op.swap and (not err or stacked_strips(sel)):
            return None, None          # strips: one direction only
        if not err:
            n = info["count"] if "count" in info else len(info["A"]) - (0 if info["closed"] else 1)
            own = engine_field.other_count(obj, bm, sel, n)
            if own:
                return own["count"], own["full"]
            return n, info["closed"]
        parts = stacked_strips(sel)
        if parts:
            return min(info.get("count", len(info["A"]) - 1) for _, info in parts), False
    if sel and (errs or not grids) and not op.swap and not from_chain:
        band = engine_band.read_band(sel)
        if band:
            return engine_band.own_count(band, bm.faces.active), False
    if sel and not clean:
        if not op.swap and (errs or not grids):
            n = engine_patches.patches_count(bm, obj)
            if n:
                return n, False
        core = band_core(sel)
        if core is not None and 2 * len(core) < len(sel):
            free = engine_field.uv_count(obj, bm, sel, op.swap, main_direction())
            if free:
                return free, False
            # several surfaces selected together, each one changed on its own
            parts = proc.creased_parts(sel)
            if len(parts) > 1:
                return _count_of_part(op, obj, bm, parts)
            if 4 * len(core) < len(sel):
                core = None         # refused: a detail of what is selected
        if core is not None:
            return _grid_count(*analyse(bm, op.swap, core)[0][0])
    if grids:
        grids = _chain_dirs(grids, chain_verts, op.swap)
        act = bm.faces.active
        live = [(g, d) for g, d in grids if resample_bands(g, d) != []] or grids
        g, dirn = next(((g, d) for g, d in live if act in g.fset), live[0])
        if old_verts is not None and not g.cyclic[dirn] and resample_bands(g, dirn) == [None]:
            # lines were carried across (e.g. a box corner whose fillet and wall have
            # different column counts): the count the part had, along its finest border
            profs = grid_profiles(g, dirn)
            return max(sum(1 for v in p if v in old_verts) for p in (profs[0], profs[-1])) - 1, False
        return _grid_count(g, dirn)
    if sel:
        own = engine_field.own_count(obj, bm, sel)
        if own:
            # a round surface no mode reads: its own lines
            main = engine_field.along_main(own["along"], main_direction())
            if main != op.swap:
                return own["count"], own["full"]
            if op.swap:
                own = engine_field.own_count(obj, bm, sel, across=True)
                return (own["count"], own["full"]) if own else (None, None)
        free = engine_field.uv_count(obj, bm, sel, op.swap, main_direction())
        if free:
            return free, False
        parts = proc.creased_parts(sel)
        if len(parts) > 1:
            return _count_of_part(op, obj, bm, parts)
        if not op.swap:
            op._guessed = not faces_in_rims(bm)
            return len(max(sel, key=lambda f: len(f.verts)).verts), True
        return None, None
    return None


def _count_of_part(op, obj, bm, parts):
    """The count of the first of several surfaces selected together, read with it alone selected."""
    act = bm.faces.active
    part = next((p for p in parts if act in p), parts[0])
    others = [f for p in parts if p is not part for f in p]
    try:
        for f in others:
            f.select = False
        return _count_of(op, obj, bm)
    finally:
        for f in others:
            f.select = True


def differ(op, context, cut=None):
    """True when some piece of the selection has another count than the one shown. The mesh is as it was at
    Alt+B, or with the other direction's change. cut: see areas.own_counts."""
    for obj in context.objects_in_mode_unique_data:
        if obj.type == "MESH":
            with directions(op, obj):
                if any(n is not None and n != op.segments for n in areas.own_counts(op, obj, cut)):
                    return True
    return False
