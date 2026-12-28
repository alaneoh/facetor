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

"""General engine: a surface read once, resampled with the new count, its held border kept,
new rows stitched to it. The modes switch to it one by one (the old code stays as fallback).

Phases, each a separate function so other surfaces can reuse the later ones:
  read      the surface (for a part of revolution: axis + profile rings + ragged ends)
  resample  the profile with the new segments / width
  place     the frame (phase, seam) and the target position of every new vertex
  border    what outside geometry holds: rings resized in place, ragged ends clipped
  build     delete, resize held rings, new rings, stitch, caps, ends, look (material...)

Modes through it: part of revolution, part of revolution cut by a detail, part of revolution
with a recess (cells clipped by the walls), dome cut by unselected geometry. Grids (fillets,
bevels, bands) in engine_grid.py; curves held by the faces around them and the strips built
between two of them (outline arc, hole, strip, stacked strips) in engine_curves.py.
"""

import math
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import recess
from .core import TAU, choose_ref_axis, edge_between, keep_open, ordered
from .dome import (LOW_SIDES, _anchor, _around_faces, _chain_edges, _share, _stitch_ngons, ang_un,
                   dome_cut_setup)
from .grid import _resize_chain
from .ragged import _follow_faces, _ragged_band, _ragged_fans, _ragged_plan, _ragged_rows_plan
from .revolution import (_merge_spans, _orient, _seam_meridian, _stitch, profile_runs, revolution_cut_rings,
                         revolution_rings, scale_profile_runs, scale_radius,
                         straight_beyond)
from .safety import guarded

USE_ENGINE = True       # False: the old rebuilds only (comparisons)


class Turned:
    """The columns of a part of revolution turned by a part of a segment, for the change under way (set
    by process.process): a count whose columns fall badly on a detail works once they fall elsewhere.
    used: there were free columns to turn."""
    by, used = 0.0, False


TURNED = Turned()
SAFE_ERR = "This part of revolution can't be rebuilt this way. Its new faces would tear the mesh where it joins the rest."


# ---------------------------------------------------------------------------
# Generic pieces
# ---------------------------------------------------------------------------

class Look:
    """What the new faces take from the old ones: orientation reference, material, smooth."""

    def __init__(self, faces, ref=None):
        """ref: the faces whose orientation the new ones follow (default: faces)."""
        vmap, coords, polys = {}, [], []
        ref = faces if ref is None else ref
        for f in ref:
            poly = []
            for v in f.verts:
                if v not in vmap:
                    vmap[v] = len(coords)
                    coords.append(v.co.copy())
                poly.append(vmap[v])
            polys.append(poly)
        self.bvh = BVHTree.FromPolygons(coords, polys)
        self.normals = [f.normal.copy() for f in ref]
        mats = [f.material_index for f in faces]
        self.mat = max(set(mats), key=mats.count)
        self.smooth = sum(f.smooth for f in faces) * 2 >= len(faces)

    def apply(self, bm, new_faces, own=None):
        """Orientation, material, smooth, selection. own: {face: normal it must follow} (caps);
        given, each other face is only turned like the nearest old one (no neighbour vote)."""
        bm.normal_update()
        if own is None:
            _orient(bm, new_faces, self.bvh, self.normals)
        else:
            flip = []
            for f in new_faces:
                if f in own:
                    if f.normal.dot(own[f]) < 0:
                        flip.append(f)
                    continue
                hit = self.bvh.find_nearest(f.calc_center_median())
                if hit[0] is not None and f.normal.dot(self.normals[hit[2]]) < 0:
                    flip.append(f)
            if flip:
                bmesh.ops.reverse_faces(bm, faces=flip)
        self._mark(new_faces)

    def _mark(self, new_faces):
        for f in new_faces:
            f.material_index = self.mat
            f.smooth = self.smooth
            f.select = True


def stitch_rows(bm, rows, count):
    """Faces between consecutive closed rows of `count` vertices (a row of one vertex = a pole:
    triangles)."""
    new_faces = []
    for i in range(len(rows) - 1):
        A, B = rows[i], rows[i + 1]
        for k in range(count):
            k1 = (k + 1) % count
            if len(A) == 1:
                vs = [A[0], B[k], B[k1]]
            elif len(B) == 1:
                vs = [A[k], A[k1], B[0]]
            else:
                vs = [A[k], A[k1], B[k1], B[k]]
            new_faces.append(bm.faces.new(vs))
    return new_faces


def unwrap(t, ref):
    """Angle t moved into [ref, ref + TAU)."""
    while t < ref - 1e-9:
        t += TAU
    while t >= ref + TAU - 1e-9:
        t -= TAU
    return t


def row_with_pins(pins, gaps, base, step, count, pos):
    """A closed row around an axis: kept vertices (pins, (angle, "pin", x) items) and regular
    columns at base + k * step inside the gaps between them that get rebuilt ((t0, t1) angles).
    Each pin takes the place of its nearest column (neighbouring rows stay aligned: quads up
    to the detail), a column squeezed next to a pin is dropped (sliver). Returns (angle, column
    or None, x) items sorted by angle; x = a vertex, a position or a ("NEW", key) reference."""
    items = list(pins)
    for t0, t1 in gaps:
        items += [(t, k, pos(t)) for t, k in columns_between(t0, t1, base, step, count, 0.05)]
    taken, fixed = {}, []
    for t, kind, v in items:
        if kind != "pin":
            continue
        k = int(round((t - base) / step)) % count
        if k in taken:
            fixed.append((t, None, v))
        else:
            taken[k] = True
            fixed.append((t, k, v))
    items = fixed + [it for it in items if it[1] != "pin" and it[1] not in taken]
    pin_t = [it[0] for it in fixed]
    items = [it for it in items if it in fixed or
             all(abs(((it[0] - pt + math.pi) % TAU) - math.pi) > 0.3 * step for pt in pin_t)]
    items.sort(key=lambda x: x[0] % TAU)
    return items


def regular_row(base, step, count, pos):
    """A closed row of `count` regular columns, no pin."""
    items = [(base + k * step, k, pos(base + k * step)) for k in range(count)]
    items.sort(key=lambda x: x[0] % TAU)
    return items


def held_chain(bm, verts, closed, count, targets, weld=False):
    """A chain held by outside geometry (open: its ends stay), resized to `count` segments on
    `targets` (outside joined vertices kept, see grid._resize_chain) and moved onto them."""
    chain = _resize_chain(bm, verts, closed, count, targets, weld=weld)
    for v, p in zip(chain, targets):
        v.co = p
    return chain


def held_row(bm, verts, count, targets):
    """A closed row held by outside geometry, resized to `count` vertices on `targets` (outside
    joined vertices kept). None if it can't."""
    anchor = min(range(len(verts)), key=lambda k: (verts[k].co - targets[0]).length)
    vs = verts[anchor:] + verts[:anchor]
    chain = _resize_chain(bm, vs, True, count, targets)
    if len(chain) != count:
        return None
    for v, p in zip(chain, targets):
        v.co = p
    return chain


# ---------------------------------------------------------------------------
# Part of revolution
# ---------------------------------------------------------------------------

def read_revolution(bm, faces):
    """The surface: axis, profile rings, ragged ends. Returns (surface dict, None) or (None, err)."""
    res, err = revolution_rings(bm, faces)
    if err:
        return None, err
    a, c, rings, ends = res
    # ragged open ends: which side of the profile each one is on (the ring dicts change later)
    end_sides = [0 if e["ring"] is rings[0] else -1 for e in ends]
    band = {f for e in ends for f in e["band"]}
    return {"a": a, "c": c, "rings": rings, "ends": ends, "end_sides": end_sides,
            "core": [f for f in faces if f not in band], "faces": faces, "fset": set(faces)}, None


def resample_revolution(s, width, profile_segments):
    """Profile with the width and the new segments of its rounded parts. Sets s["rings"] (new),
    s["orig_rings"], s["removed"]. Returns an error or None."""
    a, c, rings, ends, end_sides = s["a"], s["c"], s["rings"], s["ends"], s["end_sides"]
    if abs(width - 1.0) > 1e-6 and any(e.get("extra") for e in ends):
        # cut across several rows: the partial rings carry the profile on to the cut. The width
        # moves the rounded parts; the cut stays where it is, so it must not cross one of them
        ext, n0 = list(rings), 0
        for e, side in zip(ends, end_sides):
            part = [{"h": x["h"], "r": x["r"], "verts": [], "extra": True} for x in e.get("extra") or ()]
            if side == 0:
                ext = part[::-1] + ext
                n0 = len(part)
            else:
                ext = ext + part
        cut_err = ("This width can't be set here. The cut crosses a rounded part of the profile, "
                   "and the cut stays where it is.")
        new, err = scale_profile_runs(ext, width)
        if err:
            # the rounded part reaching the partial rings' end: it runs on into the cut
            return cut_err if err.startswith("A rounded part of this profile ends") else err
        tol = 1e-6 * max(max(abs(r["h"]) for r in ext), max(r["r"] for r in ext), 1e-9)
        if any(o.get("extra") and (abs(o["h"] - q["h"]) > tol or abs(o["r"] - q["r"]) > tol)
               for o, q in zip(ext, new)):
            return cut_err
        rings = [dict(q, verts=o["verts"]) for o, q in zip(ext[n0:n0 + len(rings)], new[n0:n0 + len(rings)])]
    elif abs(width - 1.0) > 1e-6:
        # each ragged end goes on straight from its ring to the middle of its loop
        ext = list(rings)
        for e, side in zip(ends, end_sides):
            hs = [((v.co - c).dot(a), ((v.co - c) - a * (v.co - c).dot(a)).length) for v in e["loop"]]
            virt = {"h": sum(h for h, _ in hs) / len(hs), "r": sum(r for _, r in hs) / len(hs), "verts": []}
            ext = [virt] + ext if side == 0 else ext + [virt]
        # a rounded part reaching the end of the selection: the flat faces next to it
        beyond, held = [None, None], [False, False]
        for k in (0, -1):
            if k not in end_sides:
                inner = {v for r in rings if r is not rings[k] for v in r["verts"]}
                beyond[k] = straight_beyond(rings[k], inner, a, c)
                held[k] = any(not inner & set(f.verts) for v in rings[k]["verts"] for f in v.link_faces)
        new, err = (None, None) if ends or width < 1e-4 else scale_radius(ext, width, *beyond, held)
        if err:
            return err
        if new:
            ext = new
        else:
            ext, err = scale_profile_runs(ext, width, *beyond)
        if err:
            return err
        lo = 1 if 0 in end_sides else 0
        rings = ext[lo:lo + len(rings)]
    removed = []
    orig_rings = rings
    if profile_segments is not None:
        # resample the rounded parts of the profile (number of rings), keeping their shape
        if profile_segments < 1:
            return "Needs at least 1 segment."
        pts = [Vector((r["r"], r["h"], 0.0)) for r in rings]
        runs = profile_runs(pts)
        if not runs:
            return "This part of revolution has no rounded profile to change."
        new_rings, last = [], 0
        for lo, hi in runs:
            new_rings += rings[last:lo + 1]
            for r in rings[lo + 1:hi]:
                removed += r["verts"]
            newp = keep_open(pts[lo:hi + 1], profile_segments)
            for p in newp[1:-1]:
                new_rings.append({"h": p.y, "r": max(p.x, 0.0), "verts": []})
            last = hi
        new_rings += rings[last:]
        rings = new_rings
    s["rings"], s["orig_rings"], s["removed"] = rings, orig_rings, removed
    return None


def place_revolution(s, count):
    """Caps, frame (u, w, phase) and target positions. Returns an error or None."""
    a, c, rings, orig_rings = s["a"], s["c"], s["rings"], s["orig_rings"]
    # caps: selected n-gons whose vertices are all on one ring
    ring_of0 = {v: id(ring) for ring in orig_rings for v in ring["verts"]}
    cap_ids = set()
    for f in s["core"]:
        if len(f.verts) >= 3 and len({ring_of0[v] for v in f.verts}) == 1:
            cap_ids.add(ring_of0[f.verts[0]])
    s["caps"] = {i for i, ring in enumerate(rings) if id(ring) in cap_ids}
    if any(id(r) in cap_ids for r in orig_rings if r not in rings):
        return "This number can't be set here. A cap sits on a ring that would be removed."
    # angles of the new sides: same symmetry as the largest ring
    big = max((r for r in orig_rings if r["r"] > 0 and r["verts"]), key=lambda r: (len(r["verts"]), r["r"]))
    pts = [v.co.copy() for v in big["verts"]]
    ref = choose_ref_axis([[p - a * (p - c).dot(a) for p in pts]])
    u = (ref - a * ref.dot(a)) if ref is not None else a.orthogonal()
    if u.length < 1e-6:
        u = a.orthogonal()
    u.normalize()
    w = a.cross(u)
    angs = [math.atan2((p - c).dot(w), (p - c).dot(u)) for p in pts]
    step_old, step_new = TAU / len(pts), TAU / count
    delta = min(angs, key=abs)
    base = delta if abs(delta) <= step_old / 4 else delta - math.copysign(step_old / 2, delta) + step_new / 2
    # a UV seam running along the profile (a meridian): a column stays on it at every count
    seam = _seam_meridian(orig_rings, c, a, u, w, step_old)
    if seam is not None:
        base = seam
    else:
        TURNED.used = True
        base += TURNED.by * step_new
    targets = []
    for ring in rings:
        if ring["r"] == 0:
            targets.append([c + a * ring["h"]])
        else:
            targets.append([c + a * ring["h"] + ring["r"] * (math.cos(base + step_new * i) * u +
                                                              math.sin(base + step_new * i) * w)
                            for i in range(count)])
    s.update(u=u, w=w, base=base, step=step_new, targets=targets)
    return None


def border_revolution(s, count):
    """Rings held by outside geometry, ragged ends' plans. Returns an error or None."""
    rings, fset = s["rings"], s["fset"]
    s["held_rows"] = {i for i, ring in enumerate(rings)
                      if any(f not in fset for v in ring["verts"] for f in v.link_faces)}
    s["held"] = {v for i in s["held_rows"] for v in rings[i]["verts"]}
    end_plans = []
    for e, side in zip(s["ends"], s["end_sides"]):
        plan = _ragged_plan(e["loop"], fset, s["c"], s["a"], s["u"], s["w"], s["base"], s["step"], count,
                            follow=not e.get("extra"))
        if isinstance(plan, str):
            return plan
        plan["ring"] = 0 if side == 0 else len(rings) - 1
        if e.get("extra"):
            # cut across several rows: the partial rings' cells are clipped by the loop
            err = _ragged_rows_plan(plan, e["loop"], [(x["h"], x["r"]) for x in e["extra"]],
                                    rings[plan["ring"]]["h"])
            if err:
                return err
            plan["free"] = plan["free"] + [v for x in e["extra"] for v in x["verts"]]
        end_plans.append(plan)
    s["end_plans"] = end_plans
    return None


def build_revolution(bm, s, count, look):
    """The change itself (inside guarded): True if done."""
    faces, rings, targets, held = s["faces"], s["rings"], s["targets"], s["held"]
    inner_edges = {e for f in faces for e in f.edges}
    bmesh.ops.delete(bm, geom=list(faces), context="FACES_ONLY")
    if s["removed"]:
        bmesh.ops.delete(bm, geom=[v for v in s["removed"] if v.is_valid], context="VERTS")
    for plan in s["end_plans"]:
        # the fans go (rebuilt on the new loop), then the loop's vertices nothing else holds
        bmesh.ops.delete(bm, geom=[f for f in plan["fan_faces"] if f.is_valid], context="FACES_ONLY")
        # flat n-gons following the loop: made again on the new loop
        bmesh.ops.delete(bm, geom=[x["face"] for x in plan.get("follow", ()) if x["face"].is_valid],
                         context="FACES_ONLY")
        bmesh.ops.delete(bm, geom=[v for v in plan["free"] if v.is_valid], context="VERTS")
    # edges left without faces towards rings that are rebuilt: removed first, or every vertex
    # of a held ring would look joined to outside geometry in _resize_chain (its T vertices
    # where outside lines end could then be dissolved, tearing the outside faces)
    for e in [e for e in inner_edges if e.is_valid and not e.link_faces
              and not all(v in held for v in e.verts)]:
        bm.edges.remove(e)
    rows = []
    for i, ring in enumerate(rings):
        if i in s["held_rows"]:
            if ring["r"] == 0:
                rows.append(ring["verts"])
                continue
            chain = held_row(bm, ring["verts"], count, targets[i])
            if chain is None:
                return False
            rows.append(chain)
        else:
            old = [v for v in ring["verts"] if v.is_valid]
            if old:
                bmesh.ops.delete(bm, geom=old, context="VERTS")
            rows.append([bm.verts.new(p) for p in targets[i]])
    new_faces = stitch_rows(bm, rows, count)
    for i in s["caps"]:
        if len(rows[i]) >= 3:
            new_faces.append(bm.faces.new(rows[i]))
    end_chains = []
    for plan in s["end_plans"]:
        faces_e, chain = _ragged_band(bm, plan, rows[plan["ring"]])
        new_faces += faces_e
        end_chains.append((plan, chain))
    look.apply(bm, new_faces)
    for plan, chain in end_chains:
        if not _ragged_fans(bm, plan, chain):
            return False
        if plan.get("follow") and _follow_faces(bm, plan, chain) is None:
            return False
    return True


def revolution_change(bm, faces, count, profile_segments=None, width=1.0):
    """Engine version of revolution.revolution_rebuild: same arguments, error or None."""
    if count < 3:
        return "Needs at least 3 sides."
    s, err = read_revolution(bm, faces)
    if err:
        return err
    err = (resample_revolution(s, width, profile_segments) or place_revolution(s, count)
           or border_revolution(s, count))
    if err:
        return err
    look = Look(faces)
    ok, _ = guarded(bm, lambda: build_revolution(bm, s, count, look))
    if not ok:
        return SAFE_ERR
    return None


# ---------------------------------------------------------------------------
# Part of revolution cut by a detail (slot, recess): the detail's vertices on the rings are
# pins, the gaps between them are rebuilt with regular columns
# ---------------------------------------------------------------------------

CUT_ERR = "This part of revolution cut by a detail can't be rebuilt with this number of sides. Try another number."


def read_cut(bm, faces, count):
    """The surface and its detail. Returns (surface dict, None) or (None, err)."""
    data, err = revolution_cut_rings(bm, faces)
    if err:
        return None, err
    if count < 3:
        return None, "Needs at least 3 sides."
    if data["closed_profile"]:
        return None, "This part of revolution has a closed profile, like a torus. It isn't supported here."
    rings, order, ring_of = data["rings"], data["order"], data["ring_of"]
    if any(rings[ri]["r"] < 1e-9 for ri in order):
        return None, "This part of revolution reaches its axis. It can't be rebuilt as a part cut by a detail."
    s = dict(data)
    s.update(faces=faces, fset=set(faces), rev=set(data["rev"]), step=TAU / count, count=count,
             order=list(order), removed=[], rewrite={}, run_pairs={}, new_ids=set(), newpin_key={})
    s["rebuilt"] = s["rev"] | {f for f in data["caps"] if ring_of[f.verts[0]] in order}
    s["rev_list"] = ordered(s["rev"])
    # phase: same symmetry as the ring with the most free vertices
    pins, ang, step = data["pins"], data["ang"], s["step"]
    big = max((rings[i] for i in order), key=lambda r: (sum(1 for v in r["verts"] if v not in pins), r["r"]))
    pts = [v for v in big["verts"] if v not in pins] or big["verts"]
    delta = min((ang(v) for v in pts), key=abs)
    m0 = max(len(big["verts"]), 3)
    s["base"] = delta if abs(delta) <= (TAU / m0) / 4 else delta - math.copysign(TAU / m0 / 2, delta) + step / 2
    TURNED.used = True
    s["base"] += TURNED.by * step
    return s, None


def _spans_old(s, ri, rj):
    """Angular spans of the old faces between two rings (where the surface exists)."""
    ring_of, ang = s["ring_of"], s["ang"]
    out = []
    for f in s["rev_list"]:
        ids = {ring_of[v] for v in f.verts}
        if ids != {ri, rj}:
            continue
        angs_ = sorted(ang(v) % TAU for v in f.verts)
        gaps = [(angs_[(i + 1) % len(angs_)] - angs_[i]) % TAU for i in range(len(angs_))]
        g = max(range(len(gaps)), key=lambda i: gaps[i])
        lo = angs_[(g + 1) % len(angs_)]
        out.append((lo, lo + (TAU - gaps[g])))
    return _merge_spans(out)


def _run_spans(s, seq):
    """Spans of a resampled run of the profile: those of all its old ring pairs."""
    out = []
    for x, y in zip(seq, seq[1:]):
        out += _spans_old(s, x, y)
    return _merge_spans(out)


def _spans(s, ri, rj):
    run_pairs = s["run_pairs"]
    if (ri, rj) in run_pairs or (rj, ri) in run_pairs:
        key = (ri, rj) if (ri, rj) in run_pairs else (rj, ri)
        return _run_spans(s, run_pairs[key][2])
    return _spans_old(s, ri, rj)


def resample_cut(s, profile_segments):
    """New rings in the rounded part of the profile; the recess walls re-cut where each new ring
    crosses them (s["rewrite"]: face -> its new vertex list). Returns an error or None."""
    if profile_segments is None:
        return None
    if profile_segments < 1:
        return "Needs at least 1 segment."
    rings, order, ring_of, fset = s["rings"], s["order"], s["ring_of"], s["fset"]
    c, a, u, w, ang = s["c"], s["a"], s["u"], s["w"], s["ang"]
    run_pairs, new_ids, newpin_key = s["run_pairs"], s["new_ids"], s["newpin_key"]
    prof = [Vector((rings[i]["r"], rings[i]["h"], 0.0)) for i in order]
    runs = profile_runs(prof)
    if not runs:
        return "This part of revolution has no rounded profile to change."
    new_order, last, removed_ids = [], 0, set()
    for lo, hi in runs:
        new_order += order[last:lo + 1]
        removed_ids |= set(order[lo + 1:hi])
        newp = keep_open(prof[lo:hi + 1], profile_segments)
        ids = []
        for p2 in newp[1:-1]:
            rings.append({"h": p2.y, "r": max(p2.x, 1e-9), "verts": [], "new": True, "newpins": []})
            ids.append(len(rings) - 1)
        new_ids |= set(ids)
        chain = [order[lo]] + ids + [order[hi]]
        for x, y in zip(chain, chain[1:]):
            run_pairs[(x, y)] = (order[lo], order[hi], order[lo:hi + 1])
        new_order += ids
        last = hi
    new_order += order[last:]
    for ri in removed_ids:
        for v in rings[ri]["verts"]:
            if any(f not in fset for f in v.link_faces):
                return "Select the whole rounded part. It is joined to unselected geometry."
            s["removed"].append(v)
    if any(ri in removed_ids for ri in {ring_of[f.verts[0]] for f in s["caps"]}):
        return "This number can't be set here. A cap sits on a ring that would be removed."
    # walls of the recess: the removed rings' vertices replaced by the crossings with the new rings
    for f in s["detail"]:
        loop = list(f.verts)
        if not any(ring_of.get(v) in removed_ids for v in loop):
            continue
        n = len(loop)
        fn = f.normal.copy()
        fp = f.calc_center_median()
        start = next((k for k in range(n) if ring_of.get(loop[k]) not in removed_ids), None)
        if start is None:
            return "This number can't be set here. A face of the recess lies only on rings that would be removed."
        loop = loop[start:] + loop[:start]
        out, k = [], 0
        while k < n:
            v = loop[k]
            if ring_of.get(v) not in removed_ids:
                out.append(v)
                k += 1
                continue
            j = k
            while j < n and ring_of.get(loop[j]) in removed_ids:
                j += 1
            rb, ra = ring_of.get(loop[k - 1]), ring_of.get(loop[j % n])
            seq = next(((rlo, rhi) for (rlo, rhi, sq) in run_pairs.values() if {rb, ra} == {rlo, rhi}), None)
            if seq is None:
                return "The recess meets the rounded part in a way that can't be rebuilt yet."
            chain_ids = [rid for (x, y), (rlo, rhi, sq) in run_pairs.items() if (rlo, rhi) == seq for rid in (x, y)]
            inner = {rid for rid in chain_ids if rid in new_ids}
            # along the profile, from the ring before the removed vertices to the one after
            prof_order = [rid for rid in new_order if rid in inner]
            if rb == seq[1]:
                prof_order = prof_order[::-1]
            t_ref = [ang(x) for x in loop[k:j]]
            tr = math.atan2(sum(math.sin(t) for t in t_ref), sum(math.cos(t) for t in t_ref))
            for rid in prof_order:
                ring = rings[rid]
                A = ring["r"] * u.dot(fn)
                B = ring["r"] * w.dot(fn)
                C = (c + a * ring["h"] - fp).dot(fn)
                R = math.hypot(A, B)
                if R < 1e-12 or abs(C) > R:
                    return "Use fewer segments. A new ring would miss the recess wall."
                phi = math.atan2(B, A)
                dlt = math.acos(max(-1.0, min(1.0, -C / R)))
                t = min((phi + dlt, phi - dlt), key=lambda x: abs(((x - tr + math.pi) % TAU) - math.pi))
                key = (rid, round(math.cos(t), 5), round(math.sin(t), 5))
                if key not in newpin_key:
                    pos = c + a * ring["h"] + ring["r"] * (math.cos(t) * u + math.sin(t) * w)
                    newpin_key[key] = (t, pos)
                    ring["newpins"].append((t, key, pos))
                out.append(("NEW", key))
            k = j
        s["rewrite"][f] = out
    s["pins"] = {v for v in s["pins"] if ring_of.get(v) not in removed_ids}
    s["order"] = new_order
    return None


def place_cut(s):
    """Final items of every ring (pins + regular columns in the rebuilt gaps), stitching spans,
    caps. Returns an error or None."""
    rings, order, ring_of, pins, ang = s["rings"], s["order"], s["ring_of"], s["pins"], s["ang"]
    c, a, u, w, base, step, count = s["c"], s["a"], s["u"], s["w"], s["base"], s["step"], s["count"]
    final = {}
    for ri in order:
        ring = rings[ri]

        def pos(t, ring=ring):
            return c + a * ring["h"] + ring["r"] * (math.cos(t) * u + math.sin(t) * w)
        if ring.get("new"):
            seq = next(sq for (x, y), (rlo, rhi, sq) in s["run_pairs"].items() if ri in (x, y))
            sp = _run_spans(s, seq)
            np_ = sorted(ring["newpins"], key=lambda x: x[0] % TAU)
            if not np_:
                final[ri] = regular_row(base, step, count, pos)
                continue
            gaps = []
            for idx in range(len(np_)):
                t0 = np_[idx][0]
                t1 = unwrap(np_[(idx + 1) % len(np_)][0], t0 + 1e-9) if len(np_) > 1 else t0 + TAU
                if any(unwrap((t0 + t1) / 2, lo2) <= hi2 for lo2, hi2 in sp):
                    gaps.append((t0, t1))   # else the recess is there
            final[ri] = row_with_pins([(t, "pin", ("NEW", key)) for t, key, p in np_], gaps, base, step, count, pos)
            continue
        vs = sorted(ring["verts"], key=ang)
        n = len(vs)
        free = []
        for k in range(n):
            e = edge_between(vs[k], vs[(k + 1) % n])
            free.append(bool(e) and all(f in s["rebuilt"] for f in e.link_faces))
        keep = [v for v in vs if v in pins]
        if not keep:
            if not all(free):
                return "This part of revolution can't be rebuilt safely. One of its rings is cut without any detail."
            final[ri] = regular_row(base, step, count, pos)
            continue
        # gaps go from one kept vertex to the next one through free edges only
        gaps = []
        for i, v in enumerate(vs):
            if v not in pins:
                continue
            j, ok = i, True
            while True:
                if not free[j % n]:
                    ok = False
                    break
                j += 1
                if vs[j % n] in pins:
                    break
            if ok:
                t0 = ang(v)
                gaps.append((t0, unwrap(ang(vs[j % n]), t0 + 1e-9) if vs[j % n] is not v else t0 + TAU))
        final[ri] = row_with_pins([(ang(v), "pin", v) for v in keep], gaps, base, step, count, pos)
    s["final"] = final
    s["pairs_rings"] = [(order[i], order[i + 1]) for i in range(len(order) - 1)] + s["extra"]
    s["span_list"] = [_spans(s, ri, rj) for ri, rj in s["pairs_rings"]]
    for li in s["leaves"]:
        final[li] = sorted(((ang(v), None, v) for v in rings[li]["verts"]), key=lambda x: x[0] % TAU)
    s["cap_rings"] = {ring_of[f.verts[0]] for f in s["caps"] if ring_of[f.verts[0]] in order}
    cap_normal = {}
    for f in s["caps"]:
        ri = ring_of[f.verts[0]]
        if ri in order:
            cap_normal[ri] = cap_normal.get(ri, Vector()) + f.normal * f.calc_area()
    s["cap_normal"] = cap_normal
    return None


def build_cut(bm, s, look):
    """The change itself (inside guarded): True if done."""
    rings, order, pins, rewrite, step = s["rings"], s["order"], s["pins"], s["rewrite"], s["step"]
    old = {v for ri in order for v in rings[ri]["verts"]}
    saved = {f: (f.material_index, f.smooth) for f in rewrite}
    bmesh.ops.delete(bm, geom=list(s["rebuilt"]) + list(rewrite.keys()), context="FACES_ONLY")
    gone = [v for v in old if v.is_valid and v not in pins] + [v for v in s["removed"] if v.is_valid]
    if gone:
        bmesh.ops.delete(bm, geom=ordered(set(gone)), context="VERTS")
    newv = {}

    def resolve(x):
        if isinstance(x, bmesh.types.BMVert):
            return x
        if isinstance(x, tuple) and len(x) == 2 and x[0] == "NEW":
            if x[1] not in newv:
                newv[x[1]] = bm.verts.new(s["newpin_key"][x[1]][1])
            return newv[x[1]]
        return bm.verts.new(x)
    made = {ri: [(t % TAU, kind, resolve(x)) for t, kind, x in s["final"][ri]]
            for ri in list(order) + list(s["leaves"])}
    for f, vl in rewrite.items():
        vs = list(dict.fromkeys(resolve(x) for x in vl))
        if len(vs) >= 3:
            nf = bm.faces.new(vs)
            nf.material_index, nf.smooth = saved[f]
    new_faces = []
    for (ri, rj), sp in zip(s["pairs_rings"], s["span_list"]):
        A, B = made[ri], made[rj]
        for lo, hi in sp:
            full = hi - lo >= TAU - 1e-6

            def inside(lst, lo=lo, hi=hi, full=full):
                if full:
                    return sorted(lst, key=lambda x: x[0])
                out = []
                for t, kind, v in lst:
                    tt = unwrap(t, lo - 1e-6)
                    if tt <= hi + 1e-6:
                        out.append((tt, kind, v))
                return sorted(out, key=lambda x: x[0])
            a_l, b_l = inside(A), inside(B)
            if not a_l or not b_l:
                return False
            for vs in _stitch(a_l, b_l, full, step):
                vs = list(dict.fromkeys(vs))
                if len(vs) >= 3:
                    new_faces.append(bm.faces.new(vs))
    own = {}
    for ri in s["cap_rings"]:
        vs = [v for t, kind, v in sorted(made[ri], key=lambda x: x[0])]
        if len(vs) >= 3:
            cf = bm.faces.new(vs)
            own[cf] = s["cap_normal"][ri]
            new_faces.append(cf)
    look.apply(bm, new_faces, own)
    return True


def cut_change(bm, faces, count, profile_segments=None):
    """Engine version of revolution.revolution_cut_rebuild: same arguments, error or None."""
    s, err = read_cut(bm, faces, count)
    if err:
        return err
    look = Look(faces, ref=s["rev_list"])
    err = resample_cut(s, profile_segments) or place_cut(s)
    if err:
        return err
    ok, _ = guarded(bm, lambda: build_cut(bm, s, look))
    if not ok:
        return CUT_ERR
    return None


# ---------------------------------------------------------------------------
# Part of revolution with a recess (screw slot, hexagon): a regular grid of rings and columns
# on the smooth profile, each cell clipped by the recess walls, the walls re-outlined where the
# new edges meet them
# ---------------------------------------------------------------------------

RECESS_ERR = "This round part with a recess can't be rebuilt with this number of sides. Try another number."


def columns_between(t0, t1, base, step, count, margin):
    """Regular columns base + k * step strictly inside (t0, t1), `margin` steps away from both
    ends: (angle, column) items."""
    k_lo = int(math.ceil((t0 + margin * step - base) / step))
    k_hi = int(math.floor((t1 - margin * step - base) / step))
    return [(base + k * step, k % count) for k in range(k_lo, k_hi + 1)]


def remade_face(bm, vs, attr, normal):
    """An old face rebuilt on new vertices (recess wall, cap): its material and smooth kept,
    selected. Returns (face, True if it must be turned to follow `normal`)."""
    nf = bm.faces.new(vs)
    nf.material_index, nf.smooth = attr
    nf.select = True
    nf.normal_update()
    return nf, nf.normal.dot(normal) < 0


def read_recess(bm, faces, count, profile_segments):
    """The surface (setup of the recess mode) and the frame of the new grid. Returns
    (surface dict, None) or (None, err)."""
    S, err = recess.revolution_clip_setup(bm, faces, profile_segments)
    if recess._CLIP_CACHE is not None:
        recess._CLIP_CACHE.clear()     # the mesh changes from here on
    if err:
        return None, err
    if count < 3:
        return None, "Needs at least 3 sides."
    s = dict(S)
    s["count"], s["step"] = count, TAU / count
    s["plane_tol"] = 1e-4 * S["size"]
    return s, None


def _same_plane(s, f, g):
    """Two wall faces on the same plane (a CAD wall is often split in several faces)."""
    if f is g:
        return True
    (p0, n0), (p1, n1) = s["planes"][f], s["planes"][g]
    return n0.dot(n1) > 0.9999 and abs((p1 - p0).dot(n0)) < s["plane_tol"]


def place_recess(s):
    """Phase of the columns, grid positions and which grid points fall in the recess."""
    data, c, a, u, w = s["data"], s["c"], s["a"], s["u"], s["w"]
    curve, rows, row_s, void = s["curve"], s["rows"], s["row_s"], s["void"]
    count, step = s["count"], s["step"]
    ang, rings, pins = data["ang"], data["rings"], data["pins"]
    # phase: same symmetry as the ring with the most free vertices
    big = max((rings[i] for i in s["order"]),
              key=lambda r: (sum(1 for v in r["verts"] if v not in pins), r["r"]))
    pts = [v for v in big["verts"] if v not in pins] or big["verts"]
    delta = min((ang(v) for v in pts), key=abs)
    m0 = max(len(big["verts"]), 3)
    base = delta if abs(delta) <= (TAU / m0) / 4 else delta - math.copysign(TAU / m0 / 2, delta) + step / 2
    # a recess with a main direction (slot): columns symmetric to it, so both sides are cut alike
    rv = ordered({v for f in s["walls"] for v in f.verts})
    Q = np.array([((v.co - c).dot(u), (v.co - c).dot(w)) for v in rv])
    if len(Q) >= 3 and count % 2 == 0:
        Q = Q - Q.mean(axis=0)
        _, sv, vt = np.linalg.svd(Q, full_matrices=False)
        if sv[0] > 1.2 * max(sv[1], 1e-12):
            ts = math.atan2(vt[0][1], vt[0][0])
            opts = [ts, ts + step / 2]
            base = min(opts, key=lambda t: abs(((t - base + step / 2) % step) - step / 2))
    TURNED.used = True
    base += TURNED.by * step
    nrow = len(rows)
    last_pole = s["pole"]

    def surf(theta, sp):
        q = curve.at(sp)
        return c + a * q.y + q.x * (math.cos(theta) * u + math.sin(theta) * w)

    def is_pole(k):
        return last_pole and k == nrow - 1

    def theta(j):
        return base + j * step

    def G(k, j):
        return ("P",) if is_pole(k) else ("G", k, j % count)
    pos = {}
    for k in range(nrow):
        for j in range(count):
            key = G(k, j)
            if key not in pos:
                pos[key] = surf(theta(j), row_s[k])
    s.update(base=base, nrow=nrow, surf=surf, is_pole=is_pole, theta=theta, G=G, pos=pos,
             state={key: void(p) for key, p in pos.items()})
    return None


def clip_recess(s):
    """Every cell of the grid clipped by the recess walls: s["polys"] (lists of point refs),
    s["boundary_refs"] (new points on the walls). Returns an error or None."""
    data, a, walls, surface, planes = s["data"], s["a"], s["walls"], s["surface"], s["planes"]
    size, rh, curve, row_s, void = s["size"], s["rh"], s["curve"], s["row_s"], s["void"]
    count, step, base, nrow = s["count"], s["step"], s["base"], s["nrow"]
    surf, is_pole, theta, G, pos, state = s["surf"], s["is_pole"], s["theta"], s["G"], s["pos"], s["state"]
    ang = data["ang"]

    def same_plane(f, g):
        return _same_plane(s, f, g)
    # corners of the recess: boundary vertices shared by two walls
    wall_set = set(walls)
    bedges = [e for e in {e for f in walls for e in f.edges}
              if any(g in surface for g in e.link_faces)]
    bverts = {v for e in bedges for v in e.verts}
    # (faces of one flat wall don't make a corner between them)
    corners = [v for v in bverts if len({min((h for h in v.link_faces if h in wall_set and same_plane(h, g)),
                                             key=lambda h: h.index) for g in v.link_faces if g in wall_set}) >= 2]
    wall_list = list(walls)
    close = 1e-5 * size
    edge_cache = {}

    def edge(kind, k, j):
        """Crossings along a grid edge, in increasing t: list of (t, ref, wall, enter)."""
        key = (kind, k, j % count)
        if key in edge_cache:
            return edge_cache[key]
        if kind == "R":
            def P(t):
                return surf(theta(j) + t * step, row_s[k])
            r0, r1 = G(k, j), G(k, j + 1)
        else:
            def P(t):
                return surf(theta(j), row_s[k] + t * (row_s[k + 1] - row_s[k]))
            r0, r1 = G(k, j), G(k + 1, j)
        n = 24
        ts = [i / n for i in range(n + 1)]
        P_s = [P(t) for t in ts]
        brk = []
        for f in wall_list:
            p0, nn = planes[f]
            vals = [(q - p0).dot(nn) for q in P_s]
            for i in range(n):
                if (vals[i] > 0) != (vals[i + 1] > 0):
                    lo, hi = ts[i], ts[i + 1]
                    vlo = vals[i]
                    for _ in range(50):
                        mid = (lo + hi) / 2
                        vm = (P(mid) - p0).dot(nn)
                        if (vm > 0) == (vlo > 0):
                            lo, vlo = mid, vm
                        else:
                            hi = mid
                    brk.append(((lo + hi) / 2, f))
        brk.sort(key=lambda x: x[0])
        out = []
        prev_state = state[r0]
        cand = brk + [(1.0, None)]
        for idx, (t, f) in enumerate(cand):
            if f is None:
                break
            nxt = cand[idx + 1][0]
            st = void(P((t + nxt) / 2))
            if st != prev_state:
                p = P(t)
                ref = ("X",) + key + (len(out),)
                if t < 1e-4:
                    ref = r0
                elif t > 1 - 1e-4:
                    ref = r1
                else:
                    for v in corners:
                        # (on the line where its two walls meet: the old corner sits on the old
                        # facets, the new point on the smooth surface)
                        dv = v.co - p
                        if dv.length < close or (s["nonconvex"] and (dv - a * dv.dot(a)).length < 20 * close and
                                                 dv.length < 0.02 * size):
                            ref = ("C", v)
                            break
                if ref[0] == "X":
                    pos[ref] = p
                out.append((t, ref, f, st))
                prev_state = st
        edge_cache[key] = out
        return out

    corner_cell = {}
    for v in corners:
        q = rh(v.co)
        sp = curve.project(q)[1]
        t = ang(v)
        jj = int(math.floor((t - base) / step + 1e-9))
        kk = max((k for k in range(nrow - 1) if row_s[k] <= sp + 1e-9), default=None)
        if kk is None or sp > row_s[-1] + 1e-9:
            return "The recess can't be followed. One of its corners lies outside the turned surface."
        corner_cell.setdefault((kk, jj % count), []).append(v)

    polys = []
    boundary_refs = {}
    for k in range(nrow - 1):
        for j in range(count):
            # walk the cell: (corner ref, list of crossings along the edge to the next corner)
            segs = [(G(k, j), [(t, r, f, st) for t, r, f, st in edge("R", k, j)])]
            segs.append((G(k, j + 1), edge("C", k, j + 1)))
            if is_pole(k + 1):
                segs.append((G(k + 1, j), [(1 - t, r, f, not st) for t, r, f, st in reversed(edge("C", k, j))]))
            else:
                segs.append((G(k + 1, j + 1), [(1 - t, r, f, not st) for t, r, f, st in reversed(edge("R", k + 1, j))]))
                segs.append((G(k + 1, j), [(1 - t, r, f, not st) for t, r, f, st in reversed(edge("C", k, j))]))
            # fix the 'state after crossing' of reversed edges: recompute from the corner states
            items = []
            for cref, xs in segs:
                items.append(("c", cref, state[cref]))
                cur = state[cref]
                for t, r, f, st in xs:
                    cur = not cur
                    items.append(("x", r, f, cur))
            cpins = corner_cell.get((k, j), [])
            if not any(it[0] == "x" for it in items):
                if all(not it[2] for it in items):
                    if cpins:
                        return "Use more sides. The recess sits inside one face."
                    poly = list(dict.fromkeys(it[1] for it in items))
                    if len(poly) >= 3:
                        polys.append(poly)
                elif any(not it[2] for it in items):
                    return "Try another number of sides. The recess can't be followed at this one."
                continue
            # pieces of kept surface: from an exit (void -> kept) to the next enter
            start = next((i for i, it in enumerate(items) if it[0] == "x" and not it[3]), None)
            if start is None:
                return "Try another number of sides. The recess can't be followed at this one."
            items = items[start:] + items[:start]
            pieces, cur = [], None
            for it in items:
                if it[0] == "x" and not it[3]:
                    cur = [it]
                elif it[0] == "x" and it[3]:
                    if cur is None:
                        return "Try another number of sides. The recess can't be followed at this one."
                    cur.append(it)
                    pieces.append(cur)
                    cur = None
                elif cur is not None and not it[2]:
                    cur.append(it)
            used = set()
            for pc in pieces:
                ex, en = pc[0], pc[-1]
                poly = [it[1] for it in pc]
                # corners of the recess between the enter and the exit
                chain, wall_now = [], en[2]
                avail = [v for v in cpins if v not in used]
                guard = 0
                while not same_plane(wall_now, ex[2]) and guard < 8:
                    guard += 1
                    nxt = next((v for v in avail if v not in chain and any(
                        g in wall_set and same_plane(g, wall_now) for g in v.link_faces)), None)
                    if nxt is None:
                        break
                    chain.append(nxt)
                    others = [g for g in nxt.link_faces if g in wall_set and not same_plane(g, wall_now)]
                    if ex[2] in others:
                        wall_now = ex[2]
                    elif others:
                        wall_now = others[0]
                    else:
                        break
                if not same_plane(ex[2], wall_now):
                    return "Try another number of sides. A corner of the recess can't be followed at this one."
                used |= set(chain)
                poly += [("C", v) for v in chain]
                for it in (ex, en):
                    boundary_refs.setdefault(it[1], set()).add(it[2])
                for v in chain:
                    boundary_refs.setdefault(("C", v), set())
                poly = list(dict.fromkeys(poly))
                if len(poly) >= 3:
                    polys.append(poly)
            if len(used) != len(cpins):
                return "Try another number of sides. A corner of the recess can't be followed at this one."
    s.update(polys=polys, boundary_refs=boundary_refs, corners=corners, bedges=bedges)
    return None


def walls_recess(s):
    """New outline of every wall (its stretches along the turned surface get the new points) and
    the end caps on their new rings. Returns an error or None."""
    walls, planes, size, corners, pos = s["walls"], s["planes"], s["size"], s["corners"], s["pos"]
    count, nrow, G, state = s["count"], s["nrow"], s["G"], s["state"]
    bedges_set = set(s["bedges"])

    def chains_of(f):
        loop = list(f.verts)
        n = len(loop)
        isb = [edge_between(loop[i], loop[(i + 1) % n]) in bedges_set for i in range(n)]
        if all(isb):
            return None
        out = []
        i0 = next(i for i in range(n) if not isb[i - 1] and isb[i]) if any(isb) else None
        if i0 is None:
            return []
        i = i0
        seen = 0
        while seen < n:
            if isb[i % n] and not isb[(i - 1) % n]:
                ch = [loop[i % n]]
                k = i
                while isb[k % n]:
                    k += 1
                    ch.append(loop[k % n])
                out.append((i % n, k % n, ch))
                seen += k - i
                i = k
            else:
                i += 1
                seen += 1
        return out
    wall_chains = {}
    for f in walls:
        ch = chains_of(f)
        if ch is None:
            return "The recess can't be followed. One of its walls is surrounded by the turned surface."
        wall_chains[f] = ch
    for f, chs in wall_chains.items():
        for _, _, ch in chs:
            if ch[0] not in corners or ch[-1] not in corners:
                return "The recess can't be followed. One of its walls ends in an unexpected way."

    def refpos(r):
        return r[1].co if r[0] == "C" else pos[r]
    assign = {}
    for r, fs in s["boundary_refs"].items():
        if r[0] == "C":
            continue
        p = refpos(r)
        best = None
        for f in walls:
            p0, nn = planes[f]
            if abs((p - p0).dot(nn)) > 1e-4 * size:
                continue
            for ci, (_, _, ch) in enumerate(wall_chains[f]):
                for q0, q1 in zip(ch, ch[1:]):
                    d = q1.co - q0.co
                    L2 = max(d.length_squared, 1e-30)
                    t = max(0.0, min(1.0, (p - q0.co).dot(d) / L2))
                    dist = (q0.co + d * t - p).length
                    if best is None or dist < best[0]:
                        best = (dist, f, ci)
        if best is None:
            return "Try another number of sides. A new edge would miss the recess walls."
        assign.setdefault((best[1], best[2]), []).append(r)

    def chain_param(ch, p):
        best, acc = None, 0.0
        for q0, q1 in zip(ch, ch[1:]):
            d = q1.co - q0.co
            L = d.length
            t = 0.0 if L < 1e-30 else max(0.0, min(1.0, (p - q0.co).dot(d) / (L * L)))
            dist = (q0.co + d * t - p).length
            if best is None or dist < best[0]:
                best = (dist, acc + t * L)
            acc += L
        return best[1]
    new_walls = {}
    for f in walls:
        loop = list(f.verts)
        n = len(loop)
        chs = wall_chains[f]
        skip = {}
        for ci, (i0, i1, ch) in enumerate(chs):
            refs = sorted(assign.get((f, ci), []), key=lambda r: chain_param(ch, refpos(r)))
            skip[i0] = (i1, refs)
        out, cnt = [], 0
        # start on a vertex that isn't inside a chain
        inside = set()
        for i0, i1, ch in chs:
            k = i0 + 1
            while k % n != i1:
                inside.add(k % n)
                k += 1
        start = next((k for k in range(n) if k not in inside), 0)
        k = start
        while cnt < n:
            out.append(("C", loop[k]) if loop[k] in corners else ("V", loop[k]))
            if k in skip:
                i1, refs = skip[k]
                out += refs
                adv = (i1 - k) % n
                k, cnt = i1, cnt + adv
            else:
                k, cnt = (k + 1) % n, cnt + 1
        new_walls[f] = list(dict.fromkeys(out))
    caps_new = []
    data = s["data"]
    for f in s["order_caps"]:
        ri = data["ring_of"][f.verts[0]]
        k = s["order"].index(ri) if ri in s["order"] else None
        if k is None or k not in (0, nrow - 1):
            return "This part of revolution can't be rebuilt. An end cap is in the middle of its profile."
        if any(state[G(k, j)] for j in range(count)):
            return "This part of revolution can't be rebuilt. An end cap is cut by the recess."
        caps_new.append((f, [G(k, j) for j in range(count)], f.normal.copy()))
    s["new_walls"], s["caps_new"] = new_walls, caps_new
    s["wall_attr"] = {f: (f.material_index, f.smooth, f.normal.copy()) for f in walls}
    s["cap_attr"] = {f: (f.material_index, f.smooth) for f, _, _ in caps_new}
    return None


def build_recess(bm, s, look):
    """The change itself (inside guarded): True if done."""
    surface, walls, caps_new, pos = s["surface"], s["walls"], s["caps_new"], s["pos"]
    old_faces = list(surface) + list(walls) + [f for f, _, _ in caps_new]
    old_verts = {v for f in old_faces for v in f.verts}
    bmesh.ops.delete(bm, geom=old_faces, context="FACES_ONLY")
    made = {}

    def V(r):
        if r[0] in ("C", "V"):
            return r[1]
        if r not in made:
            made[r] = bm.verts.new(pos[r])
        return made[r]
    new_faces = []
    for poly in s["polys"]:
        vs = list(dict.fromkeys(V(r) for r in poly))
        if len(vs) >= 3:
            new_faces.append(bm.faces.new(vs))
    look.apply(bm, new_faces, own={})
    flip = []
    for f, refs in s["new_walls"].items():
        mi, sm, nrm = s["wall_attr"][f]
        nf, turn = remade_face(bm, list(dict.fromkeys(V(r) for r in refs)), (mi, sm), nrm)
        if turn:
            flip.append(nf)
    for f, refs, nrm in caps_new:
        nf, turn = remade_face(bm, list(dict.fromkeys(V(r) for r in refs)), s["cap_attr"][f], nrm)
        if turn:
            flip.append(nf)
    if flip:
        bmesh.ops.reverse_faces(bm, faces=flip)
    wire = list({e for v in old_verts if v.is_valid for e in v.link_edges if not e.link_faces})
    if wire:
        bmesh.ops.delete(bm, geom=wire, context="EDGES")
    loose = [v for v in old_verts if v.is_valid and not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    return True


def recess_change(bm, faces, count, profile_segments=None):
    """Engine version of recess._revolution_clip_rebuild: same arguments, error or None."""
    s, err = read_recess(bm, faces, count, profile_segments)
    if err:
        return err
    err = place_recess(s) or clip_recess(s) or walls_recess(s)
    if err:
        return err
    look = Look(ordered(s["surface"]))
    ok, _ = guarded(bm, lambda: build_recess(bm, s, look))
    if not ok:
        return RECESS_ERR
    return None


# ---------------------------------------------------------------------------
# Dome cut by unselected geometry (a bar across a dish): each piece rebuilt as a turned grid
# whose rows end on the cut edge, which never changes
# ---------------------------------------------------------------------------

DOME_ERR = "This dome cut by other geometry can't be rebuilt with this number of segments. Try another number."


def resample_dome(data, profile_segments):
    """Rows of the new grid, (r, h, s) each: the old ones, or the rounded part resampled.
    Returns (rows, None) or (None, err)."""
    curve, prof, row_s = data["curve"], data["prof"], data["row_s"]
    rows = [(q.x, q.y, s) for q, s in zip(prof, row_s)]
    if profile_segments is None:
        return rows, None
    if profile_segments < 1:
        return None, "Needs at least 1 segment."
    if data["arc"] is None:
        return None, "This dome has no rounded profile to change."
    start = data["start"]
    ctr, rad, a0, da = data["arc"]
    rows = rows[:start + 1]
    for i in range(1, profile_segments):
        q = ctr + rad * Vector((math.cos(a0 + da * i / profile_segments),
                                math.sin(a0 + da * i / profile_segments)))
        rows.append((q.x, q.y, curve.project(q)[1]))
    if data["has_pole"]:
        rows.append((0.0, prof[-1].y, row_s[-1]))
    return rows, None


def _dome_pins(p, fset):
    """Indices of the border row's vertices that stay: its ends and those outside geometry holds."""
    B = p["B"]
    bset = set(B)
    return [0] + [i for i in range(1, len(B) - 1) if _anchor(B[i], bset, fset)] + [len(B) - 1]


def _dome_low(data, count):
    """Few sides: under LOW_SIDES the columns of one grid around the axis would leave each half
    of a dish crossed by a bar with one column whatever the count (4..7 looked the same). The
    pieces share the count instead, in proportion to their spans; the rim's vertices held by
    outside geometry (pins) always stay and count as columns. A part of a turn, cut along the axis on both
    sides: its columns evenly spread, whatever the count. Returns ({piece id: (angles, step)}
    or None, None) or (None, err)."""
    if data["sector"]:
        p = data["pieces"][0]
        t0, step = p["thB"][0], (p["thB"][-1] - p["thB"][0]) / count
        return {id(p): ([t0 + step * k for k in range(1, count)], step)}, None
    if count >= LOW_SIDES or any(p["around"] for p in data["pieces"]):
        return None, None
    pcs = data["pieces"]
    pin_th = [[p["thB"][i] for i in _dome_pins(p, data["fset"])] for p in pcs]
    least = sum(len(t) - 1 for t in pin_th)
    if count < least:
        return None, "Use at least %d sides on this dome. Fewer can't follow the geometry that cuts it." % least
    n_p = _share(count, [t[-1] - t[0] for t in pin_th], [len(t) - 1 for t in pin_th])
    low = {}
    for p, n, th in zip(pcs, n_p, pin_th):
        arcs = [t1 - t0 for t0, t1 in zip(th, th[1:])]
        n_a = _share(n, arcs, [1] * len(arcs))
        angs = []
        for (t0, t1), k in zip(zip(th, th[1:]), n_a):
            angs += [t0 + (t1 - t0) * j / k for j in range(1 if t0 == th[0] else 0, k)]
        low[id(p)] = (angs, min(a / k for a, k in zip(arcs, n_a)))
    return low, None


def place_dome(data, count, rows):
    """Per piece: the border row's arcs and where each new row meets the cut edge, with its
    vertices. Returns (plans, None) or (None, err)."""
    c, a, u, w = data["c"], data["a"], data["u"], data["w"]
    step = TAU / count

    def pos(t, r, h):
        return c + a * h + r * (math.cos(t) * u + math.sin(t) * w)

    def columns(t0, t1, base):
        if base is None:
            return []
        if isinstance(base, tuple):
            # few sides: the piece's own columns, evenly spread between its two ends
            angs, st = base
            return [(t, k) for k, t in enumerate(angs) if t0 + 0.3 * st <= t <= t1 - 0.3 * st]
        return columns_between(t0, t1, base, step, count, 0.3)
    low, err = _dome_low(data, count)
    if err:
        return None, err
    plans = []
    for p in data["pieces"]:
        C, thC, sC, im = p["C"], p["thC"], p["sC"], p["imax"]
        B, thB = p["B"], p["thB"]
        base = p["phase_now"] if count == data["sides"] else p["mid"]
        if low is not None:
            base = low[id(p)]
        # border row: arcs between kept vertices (ends, and vertices joined to more outside geometry)
        pins = _dome_pins(p, data["fset"])
        arcs = []
        for i0, i1 in zip(pins, pins[1:]):
            arcs.append((B[i0:i1 + 1], columns(thB[i0], thB[i1], base)))
        prow = [dict(border=True, arcs=arcs, pins=[(thB[i], B[i]) for i in pins], i_in=0, i_out=len(C) - 1)]
        prev_in, prev_out = 0, len(C) - 1
        around = p["around"]
        for r, h, s in rows[1:]:
            if s >= sC[im]:
                if not around:
                    break
                # past the cut: whole rings, then the pole
                if r < 1e-9:
                    prow.append(dict(kind="pole", items=[(0.0, None, pos(0.0, 0.0, h))]))
                    break
                items = [(base + k * step, k, pos(base + k * step, r, h)) for k in range(count)]
                prow.append(dict(kind="full", items=items))
                continue
            if around and prow[-1].get("kind") in ("full", "pole"):
                return None, "This dome can't be rebuilt. The edge where it is cut goes in and out of it more than once."
            i_in = min(range(prev_in, im + 1), key=lambda i: abs(sC[i] - s))
            i_out = min(range(im, prev_out + 1), key=lambda i: abs(sC[i] - s))
            if i_in >= i_out:
                if around:
                    continue
                break
            if around:
                # the row goes the long way round, from the far side of the cut to its near side
                t0, t1 = thC[i_out] - TAU, thC[i_in]
                cols = columns(t0, t1, base)
                items = [(t0, None, C[i_out])] + [(t, k, pos(t, r, h)) for t, k in cols] + \
                        [(t1, None, C[i_in])]
            else:
                cols = columns(thC[i_in], thC[i_out], base)
                if not cols:
                    break
                items = [(thC[i_in], None, C[i_in])] + [(t, k, pos(t, r, h)) for t, k in cols] + \
                        [(thC[i_out], None, C[i_out])]
            prow.append(dict(border=False, kind="part", items=items, i_in=i_in, i_out=i_out))
            prev_in, prev_out = i_in, i_out
        if around and prow[-1].get("kind") != "pole":
            return None, "Try another number of rings. The dome's top can't be rebuilt with this one."
        plans.append((p, prow))
    return plans, None


def build_dome(bm, data, faces, plans, look):
    """The change itself (inside guarded): True if done."""
    c, a, u, w, ang = data["c"], data["a"], data["u"], data["w"], data["ang"]
    keep = set(data["cut"]) | {v for p in data["pieces"] for v in p["B"]}
    old_verts = {v for f in faces for v in f.verts}
    old_edges = {e for f in faces for e in f.edges}
    rim = data["prof"][0]
    bmesh.ops.delete(bm, geom=list(faces), context="FACES_ONLY")
    gone = [v for v in old_verts if v not in keep and v.is_valid]
    if gone:
        bmesh.ops.delete(bm, geom=gone, context="VERTS")
    # edges left without faces, removed alone (their vertices stay); an open rim's and the
    # cut's are kept: the border row is resized along them
    chains = {e for p in data["pieces"] for ch in (p["B"], p["C"]) for e in _chain_edges(ch) if e}
    for e in ordered(e for e in old_edges if e.is_valid and not e.link_faces and e not in chains):
        bm.edges.remove(e)
    new_faces = []
    for p, prow in plans:
        C, thC = p["C"], p["thC"]
        # border row: each arc resized to its new number of columns, the vertices put on them
        items0 = []
        for chain, cols in prow[0]["arcs"]:
            if not all(v.is_valid for v in chain):
                return False
            new = _resize_chain(bm, chain, False, len(cols) + 1, None)
            if len(new) != len(cols) + 2:
                return False
            for v, (t, k) in zip(new[1:-1], cols):
                v.co = c + a * rim.y + rim.x * (math.cos(t) * u + math.sin(t) * w)
            if not items0:
                items0.append((ang_un(new[0], p["thB"][0], ang), None, new[0]))
            for v, (t, k) in zip(new[1:-1], cols):
                items0.append((t, k, v))
            items0.append((ang_un(new[-1], items0[-1][0], ang), None, new[-1]))
        prow[0]["items"] = items0
        made = []
        for row in prow:
            made.append([(t, k, x if isinstance(x, bmesh.types.BMVert) else bm.verts.new(x))
                         for t, k, x in row["items"]])
        if p["around"]:
            for vs in _around_faces(prow, made, C, thC):
                vs = list(dict.fromkeys(vs))
                if len(vs) >= 3:
                    new_faces.append(bm.faces.new(vs))
            continue
        for j in range(len(prow)):
            lower = made[j]
            if j + 1 < len(prow):
                up_row = made[j + 1]
                i0, i1 = prow[j]["i_in"], prow[j + 1]["i_in"]
                o0, o1 = prow[j + 1]["i_out"], prow[j]["i_out"]
                upper = [(thC[x], None, C[x]) for x in range(i0, i1)] + up_row + \
                        [(thC[x], None, C[x]) for x in range(o0 + 1, o1 + 1)]
            else:
                i0, o1 = prow[j]["i_in"], prow[j]["i_out"]
                upper = [(thC[x], None, C[x]) for x in range(i0, o1 + 1)]
            if lower[0][2] is not upper[0][2] or lower[-1][2] is not upper[-1][2]:
                return False
            for vs in _stitch_ngons(lower, upper):
                vs = list(dict.fromkeys(vs))
                if len(vs) >= 3:
                    new_faces.append(bm.faces.new(vs))
    look.apply(bm, new_faces, own={})
    return True


def dome_change(bm, faces, count, profile_segments=None, data=None):
    """Engine version of dome.dome_cut_rebuild: same arguments, error or None."""
    if data is None:
        data, err = dome_cut_setup(bm, faces)
        if err:
            return err
    if count < 3:
        return "Needs at least 3 sides."
    rows, err = resample_dome(data, profile_segments)
    if err:
        return err
    plans, err = place_dome(data, count, rows)
    if err:
        return err
    look = Look(faces)
    ok, _ = guarded(bm, lambda: build_dome(bm, data, faces, plans, look))
    if not ok:
        return DOME_ERR
    return None

