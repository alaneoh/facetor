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

"""Viewport overlay of the modal: the line the wheel counts along (the active direction).

The modal calls note() after each change with what the mode built (the plans of a grid) or
what it left selected (a part of revolution, an edge chain, a hole's loop). The line is turned
into world-space segments plus chevrons once per change; the draw callback only builds the GPU
batches again when they changed. Modes this module doesn't know draw nothing."""

import math

import bmesh
import bpy
from mathutils import Vector

from .core import grid_profiles, hole_frame, ordered
from .revolution import revolution_cut_rings, revolution_details, revolution_rings
from .selection import analyse

# chevrons kept per line at most (one per segment, every k-th beyond that); the draw callback
# thins them out again by their spacing on screen
MAX_CHEVRONS = 128
MAX_LINES = 12         # lines drawn at most (a network of fillets shows a few of them)

_HANDLES = []          # live draw handlers (removed on unregister if an operator left one)


class _State:
    def __init__(self, op):
        self.op = op
        self.lines = []        # [(points, normals, closed)] in world space
        self.swap = False
        self.segs = None       # (line pairs, chevrons [(line, middle, tangent, length)])
        self.size = 1.0        # extent of the lines (offsets are proportional to it)
        self.centre = Vector()
        self.dirty = True
        self.chev_key = None
        self.batches = None
        self.handle = None
        self.error = None
        self.drawn = 0


# ---------------------------------------------------------------------------
# Life cycle (called by the operator)
# ---------------------------------------------------------------------------

def start(op, context):
    """Add the draw handler for this run of the modal (nothing in background mode)."""
    stop(op)
    if bpy.app.background:
        return
    try:
        import gpu  # noqa: F401  (not there in some headless builds)
    except Exception:
        return
    st = _State(op)
    try:
        st.handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (st,), "WINDOW", "POST_VIEW")
    except Exception:
        return
    _HANDLES.append(st)
    op._dir_overlay = st


def stop(op):
    """Remove the draw handler (finish, cancel, error): never left behind."""
    st = getattr(op, "_dir_overlay", None)
    if st is not None:
        _remove(st)
        try:
            op._dir_overlay = None
        except Exception:
            pass


def _remove(st):
    if st.handle is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(st.handle, "WINDOW")
        except Exception:
            pass
        st.handle = None
    st.batches = None
    st.op = None
    if st in _HANDLES:
        _HANDLES.remove(st)
    _redraw()


def remove_all():
    for st in list(_HANDLES):
        _remove(st)


def _redraw():
    try:
        for win in bpy.context.window_manager.windows:
            for area in win.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
    except Exception:
        pass


def clear(op):
    """Nothing to show (before a change, or after one that failed)."""
    getattr(op, "_ways", {}).get(bool(op.swap), {}).clear()
    st = getattr(op, "_dir_overlay", None)
    if st is not None and st.lines:
        st.lines = []
        st.segs = None
        st.dirty = True


def note(op, obj, kind, data=None):
    """Record the line of the active direction after a successful change of `obj` (None: the
    object in edit mode). kind: "grid" (data = the plans), "revolution", "sides" (around it), "chain" (selected
    edges), "loop" (hole), "chains" (data = [(vertices, closed)] the mode built), "circle"
    (data = profile_reduce's), "own" (the part as it is), "walk" (round part rebuilt around an axis, data = the count)."""
    st = getattr(op, "_dir_overlay", None)
    try:
        if obj is None:
            obj = bpy.context.edit_object
        bm = bmesh.from_edit_mesh(obj.data)
        lines = direction_lines(bm, kind, bool(op.swap), data, obj.matrix_world)
        # kept with the result (made.note), also when nothing is drawn
        op._ways[bool(op.swap)].setdefault(obj.name, []).extend(lines)
    except Exception:
        lines = []          # drawing nothing rather than something wrong
    if st is None:
        return
    st.lines = (st.lines + lines)[:MAX_LINES]
    st.swap = bool(op.swap)
    st.segs = build_segments(st.lines)
    pts = [p for pp, _, _ in st.lines for p in pp]
    if pts:
        lo = Vector((min(p[i] for p in pts) for i in range(3)))
        hi = Vector((max(p[i] for p in pts) for i in range(3)))
        st.size = max((hi - lo).length, 1e-6)
        st.centre = (lo + hi) / 2
    st.dirty = True
    st.chev_key = None


# ---------------------------------------------------------------------------
# What to draw (no GPU here: testable in background)
# ---------------------------------------------------------------------------

def _grid_chains(data):
    out = []
    for plan in data or ():
        profs = plan.get("new_profs") or []
        frozen = set(plan.get("frozen_ks", ()))
        ks = [k for k, p in enumerate(profs) if k not in frozen and len(p) > 1]
        if not ks:
            continue
        mid = (len(profs) - 1) / 2.0
        k = min(ks, key=lambda k: (abs(k - mid), k))
        chain = [v for v in profs[k] if v.is_valid]
        if len(chain) != len(profs[k]):
            continue
        # an even number of profiles: the line half way between the two middle ones (a fillet
        # one face long got its line at one end, in the corner, where it was hard to see)
        k2 = k + 1 if k < mid else k - 1
        if abs(k - mid) > 1e-9 and k2 in ks and len(profs[k2]) == len(chain) and \
                all(v.is_valid for v in profs[k2]):
            chain = [_Mid(a, b) for a, b in zip(chain, profs[k2])]
        out.append((chain, bool(plan.get("closed"))))
    return out


class _Mid:
    """A point half way between two vertices, drawn like a vertex."""

    def __init__(self, a, b):
        self.co = (a.co + b.co) / 2
        self.link_faces = list(a.link_faces) + list(b.link_faces)
        self.is_valid = True


def _rings_on_axis(verts, a, c):
    """Rings of `verts` around the axis (a, c) known from before the change: the vertices
    grouped by height, each ring ordered around the axis (a part made coarse, 3 or 4 sides,
    isn't round enough any more to find its axis again)."""
    if not verts:
        return []
    u = a.orthogonal().normalized()
    w = a.cross(u)
    hs = {v: (v.co - c).dot(a) for v in verts}
    span = max(hs.values()) - min(hs.values())
    size = max(span, max(((v.co - c) - a * hs[v]).length for v in verts), 1e-9)
    rings = []
    for v in sorted(verts, key=lambda x: hs[x]):
        if rings and abs(hs[v] - rings[-1]["h"]) < size * 1e-3:
            rings[-1]["verts"].append(v)
        else:
            rings.append({"h": hs[v], "verts": [v]})
    for ring in rings:
        ring["r"] = max(((v.co - c) - a * hs[v]).length for v in ring["verts"])
        ring["verts"].sort(key=lambda v: math.atan2((v.co - c).dot(w), (v.co - c).dot(u)))
        if ring["r"] < size * 1e-4:
            ring["r"] = 0.0
    return rings


def _revolution_chains(bm, swap, axis=None, faces=None):
    sel = faces or [f for f in bm.faces if f.select]
    if not sel:
        return []
    res, err = revolution_rings(bm, sel)
    if err:
        if not axis:
            return []
        a, c = axis
        res = (a, c, _rings_on_axis(ordered({v for f in sel for v in f.verts}), a, c))
    a, c, rings = res[:3]
    real = [r for r in rings if r["r"] > 0 and len(r["verts"]) >= 3]
    if not real:
        return []
    big = max(real, key=lambda r: (r["r"], -abs(r["h"])))
    if not swap:
        return [(list(big["verts"]), True)]        # one ring: the sides
    # the profile: one vertex per ring, on the meridian through the widest ring's first vertex
    u = big["verts"][0].co - c
    u = (u - a * u.dot(a))
    if u.length < 1e-12:
        return []
    u.normalize()
    w = a.cross(u)
    chain = []
    for r in rings:
        if len(r["verts"]) == 1:
            chain.append(r["verts"][0])
            continue

        def off(v):
            d = v.co - c
            return abs(math.atan2(d.dot(w), d.dot(u)))
        chain.append(min(r["verts"], key=off))
    return [(chain, False)] if len(chain) > 1 else []


def _edge_components(edges):
    adj = {}
    for e in edges:
        for v in e.verts:
            adj.setdefault(v, []).append(e)
    comps, seen = [], set()
    for v0 in sorted(adj, key=lambda v: tuple(v.co)):
        if v0 in seen:
            continue
        comp, stack = [], [v0]
        seen.add(v0)
        while stack:
            v = stack.pop()
            comp.append(v)
            for e in adj[v]:
                o = e.other_vert(v)
                if o not in seen:
                    seen.add(o)
                    stack.append(o)
        comps.append((comp, adj))
    return comps


def _walk(comp, adj):
    """The vertices of a component in order: (chain, closed), or None if it branches."""
    if any(len(adj[v]) > 2 for v in comp):
        return None
    ends = [v for v in comp if len(adj[v]) == 1]
    closed = not ends
    v0 = min(ends or comp, key=lambda v: tuple(v.co))
    chain, prev, cur = [v0], None, v0
    while True:
        nxt = [e for e in adj[cur] if e is not prev]
        if not nxt:
            break
        prev = nxt[0]
        cur = prev.other_vert(cur)
        if cur is v0:
            break
        chain.append(cur)
    return (chain, closed) if len(chain) == len(comp) else None


def _chain_chains(bm):
    out = []
    for comp, adj in _edge_components([e for e in bm.edges if e.select]):
        res = _walk(comp, adj)
        if res and len(res[0]) > 1:
            out.append(res)
    return out


def _loop_chains(bm):
    """Hole loops: the selected vertices joined by edges, in order around their circle."""
    edges = [e for e in bm.edges if e.verts[0].select and e.verts[1].select]
    out = []
    for comp, adj in _edge_components(edges):
        if len(comp) < 3:
            continue
        res = _walk(comp, adj)
        if res and res[1]:
            out.append(res)
            continue
        frame = hole_frame([v.co.copy() for v in comp])     # chords across a fan: by angle
        if frame is None:
            continue
        axis, c, r, u, w = frame
        out.append((sorted(comp, key=lambda v: math.atan2((v.co - c).dot(w), (v.co - c).dot(u))), True))
    return out


def _normal(v):
    n = Vector()
    for f in v.link_faces:
        f.normal_update()
        n += f.normal
    return n.normalized() if n.length > 1e-9 else None


def direction_lines(bm, kind, swap, data=None, matrix=None):
    """[(points, normals, closed)] in world space for the line the wheel counts along."""
    if kind == "wall":
        # round wall: data = [(points, normals, closed)] already built, in object space
        out = []
        nm = matrix.to_3x3().inverted_safe().transposed() if matrix is not None else None
        for pts, nrm, closed in data or ():
            if matrix is not None:
                pts = [matrix @ p for p in pts]
                nrm = [(nm @ n).normalized() for n in nrm]
            out.append((list(pts), list(nrm), closed and len(pts) > 2))
        return out
    if kind == "grid":
        chains = _grid_chains(data)
    elif kind == "revolution":
        chains = _revolution_chains(bm, swap, data)
    elif kind == "sides":
        chains = _revolution_chains(bm, False, data)     # around, whichever direction S is on
    elif kind == "own":
        chains = _own_chains(bm, swap)
    elif kind == "chain":
        chains = _chain_chains(bm)
    elif kind == "loop":
        chains = _loop_chains(bm)
    elif kind == "chains":
        chains = [(list(c), bool(cl)) for c, cl in (data or ())
                  if len(c) > 1 and all(v.is_valid for v in c)]
    elif kind == "circle":
        chains = _circle_chains(data)
    elif kind == "walk":
        chains = _walk_chains(bm, swap, data)
    else:
        chains = []
    out = []
    for chain, closed in chains:
        pts = [v.co.copy() for v in chain]
        nrm = [_normal(v) for v in chain]
        if matrix is not None:
            nm = matrix.to_3x3().inverted_safe().transposed()
            pts = [matrix @ p for p in pts]
            nrm = [(nm @ n).normalized() if n is not None else None for n in nrm]
        out.append((pts, nrm, closed and len(pts) > 2))
    return out


def _own_chains(bm, swap):
    """A part left as it is (its own count can't be rebuilt): the direction read on it."""
    sel = [f for f in bm.faces if f.select]
    if not sel:
        return []
    details = revolution_details(bm, sel) if revolution_rings(bm, sel)[1] is not None else None
    chains = _revolution_chains(bm, swap, faces=details[0] if details else None)
    if chains:
        return chains
    out = []
    for g, d in analyse(bm, swap, record=False)[0]:
        profs = grid_profiles(g, d)
        out.append((list(profs[len(profs) // 2]), bool(g.cyclic[d])))
    return out


def _circle_chains(data):
    """Round part with details (profile_reduce): the ring of its big face, as it is now."""
    try:
        c, axis, u, w, radial = data[4]
        region, R = data[6], data[7]
    except Exception:
        return []
    tol = R * 0.01
    ring = [v for v in region if v.is_valid and abs((v.co - c).dot(axis)) < tol
            and abs(radial(v.co).length - R) < tol]
    if len(ring) < 3:
        return []

    def ang(v):
        d = radial(v.co)
        return math.atan2(d.dot(w), d.dot(u))
    return [(sorted(ring, key=ang), True)]


def _axis_of(bm, faces):
    """(centre, axis) of the part of revolution the faces make (even when a detail cuts it)."""
    try:
        data, err = revolution_cut_rings(bm, faces, loose=True)
        if not err and data:
            return data["c"], data["a"]
    except Exception:
        pass
    try:
        res, err = revolution_rings(bm, faces)
        if not err and res:
            a, c = res[:2]
            return c, a
    except Exception:
        pass
    return None


def _ring_edge(e, c, a):
    """True if the edge goes around the axis (more along the circle than along the profile)."""
    p, q = e.verts[0].co - c, e.verts[1].co - c
    hp, hq = p.dot(a), q.dot(a)
    rp, rq = (p - a * hp).length, (q - a * hq).length
    dr, dh = abs(rp - rq), abs(hp - hq)
    tang = math.sqrt(max((q - p).length_squared - dr * dr - dh * dh, 0.0))
    return tang >= max(dr, dh)


def _opposite(v, e):
    """The edge across a 4-valent vertex from `e` (the one that shares no face with it)."""
    if len(v.link_edges) != 4:
        return None
    fe = set(e.link_faces)
    if not fe:
        return None
    c = [x for x in v.link_edges if x is not e and not (fe & set(x.link_faces))]
    return c[0] if len(c) == 1 else None


def _edge_loop(e, ok):
    """The edge loop through `e` (stopping at poles / irregular vertices and where ok() says
    no): (vertices, closed, edges)."""
    seen, edges = {e}, [e]
    a, b = e.verts
    fwd, cur, ed, closed = [a, b], b, e, False
    while True:
        nx = _opposite(cur, ed)
        if nx is None or not ok(nx):
            break
        if nx is e:
            closed = True
            break
        if nx in seen:
            break
        seen.add(nx)
        edges.append(nx)
        cur = nx.other_vert(cur)
        fwd.append(cur)
        ed = nx
    if closed:
        fwd.pop()
        return fwd, True, edges
    back, cur, ed = [], a, e
    while True:
        nx = _opposite(cur, ed)
        if nx is None or not ok(nx) or nx in seen:
            break
        seen.add(nx)
        edges.append(nx)
        cur = nx.other_vert(cur)
        back.append(cur)
        ed = nx
    return back[::-1] + fwd, False, edges


def _extent(vs):
    lo = Vector((min(v.co[i] for v in vs) for i in range(3)))
    hi = Vector((max(v.co[i] for v in vs) for i in range(3)))
    return (hi - lo).length


def _walk_chains(bm, swap, n):
    """Parts of revolution rebuilt by modes that leave no plan (a screw with a recess, a dome cut
    by a bar...): the axis of the result, then an edge loop of the new faces. Sides: the widest
    closed ring of n edges (else the longest arc around the axis, a row cut by a detail).
    Profile: the longest loop across the rings (it stops at the detail)."""
    sel = [f for f in bm.faces if f.select]
    if not sel:
        return []
    ax = _axis_of(bm, sel)
    if ax is None:
        return []
    c, a = ax
    edges = ordered({e for f in sel for e in f.edges})

    def ok(e):
        return any(f.select for f in e.link_faces)
    rings = [e for e in edges if _ring_edge(e, c, a)]
    if not swap:
        best, done = None, set()
        for e in rings:
            if e in done:
                continue
            vs, closed, es = _edge_loop(e, ok)
            done.update(es)
            if len(vs) < 3:
                continue
            key = (closed and len(es) == n, len(es), _extent(vs))
            if best is None or key > best[0]:
                best = (key, vs, closed)
        return [(best[1], best[2])] if best else []
    across = [e for e in edges if not _ring_edge(e, c, a)]
    if not across:
        return []
    best, step = None, max(1, len(across) // 60)
    for e in across[::step]:
        vs, closed, es = _edge_loop(e, ok)
        if len(vs) < 3:
            continue
        key = (len(es), _extent(vs))
        if best is None or key > best[0]:
            best = (key, vs, closed)
    return [(best[1], best[2])] if best else []


def _plane_normal(pts):
    n = Vector()
    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        n += Vector(((p.y - q.y) * (p.z + q.z), (p.z - q.z) * (p.x + q.x), (p.x - q.x) * (p.y + q.y)))
    return n.normalized() if n.length > 1e-12 else None


def build_segments(lines):
    """(line pairs, chevrons): the lines lifted off the surface by a share of their size, and
    one chevron per segment (every k-th past MAX_CHEVRONS) as (line, middle, tangent, length);
    the draw callback turns them into strokes facing the viewer."""
    line_pairs, chevs = [], []
    for li, (pts, nrm, closed) in enumerate(lines):
        n_pts = len(pts)
        if n_pts < 2:
            continue
        lo = Vector((min(p[i] for p in pts) for i in range(3)))
        hi = Vector((max(p[i] for p in pts) for i in range(3)))
        size = (hi - lo).length
        plane = _plane_normal(pts)
        nrm = [n if n is not None else plane for n in nrm]
        eps = max(size * LIFT, 1e-6)
        lifted = [p + n * eps if n is not None else p.copy() for p, n in zip(pts, nrm)]
        n_seg = n_pts if closed else n_pts - 1
        step = max(1, math.ceil(n_seg / MAX_CHEVRONS))
        for i in range(n_seg):
            a, b = lifted[i], lifted[(i + 1) % n_pts]
            line_pairs += [tuple(a), tuple(b)]
            if i % step:
                continue
            t = b - a
            seg = t.length
            if seg < 1e-12:
                continue
            chevs.append((li, (a + b) / 2, t / seg, seg))
    return line_pairs, chevs


def chevron_pairs(chevs, view, ppu, ui):
    """Strokes of the chevrons for one view. view(p): unit vector from p to the viewer; ppu(p):
    pixels per world unit at p (None: behind the camera). A chevron is as long as half its
    segment on screen, between 9 and 24 px (times the UI scale), and lies across the view, so it
    reads from any angle. Dense lines keep every k-th chevron, never closer than ~16 px."""
    by_line = {}
    for ch in chevs:
        by_line.setdefault(ch[0], []).append(ch)
    out = []
    for group in by_line.values():
        ks = [ppu(ch[1]) for ch in group]
        px = [ch[3] * k if k else 0.0 for ch, k in zip(group, ks)]
        med = sorted(px)[len(px) // 2]
        if med <= 0:
            continue
        stride = max(1, math.ceil(16.0 * ui / med))
        for i, (_, mid, t, seg) in enumerate(group):
            if i % stride or not px[i]:
                continue
            length = min(max(px[i] * 0.5, 9.0 * ui), 24.0 * ui) / ks[i]
            side = t.cross(view(mid))
            if side.length < 1e-6:
                side = t.orthogonal()
            side.normalize()
            tip = mid + t * (length * 0.5)
            back = tip - t * (length * 0.8)
            out += [tuple(back + side * (length * 0.5)), tuple(tip),
                    tuple(tip), tuple(back - side * (length * 0.5))]
    return out


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

LIFT = 0.004           # share of a line's size it is lifted along the surface normal
SHIFT = 0.006          # share of the lines' size it is moved towards the viewer when drawn
# Colours picked against the orange selection and the grey shading, with a dark rim
COLOURS = ((1.0, 0.93, 0.08), (0.15, 0.92, 1.0))      # sides / after S (profile)


def _px_per_unit(rv, region):
    pm = rv.perspective_matrix
    right = rv.view_matrix.inverted().col[0].xyz

    def ppu(p):
        a = pm @ Vector((p[0], p[1], p[2], 1.0))
        if a.w <= 1e-9:
            return None
        q = Vector(p) + right
        b = pm @ Vector((q[0], q[1], q[2], 1.0))
        if b.w <= 1e-9:
            return None
        d = (b.xy / b.w - a.xy / a.w) * (region.width / 2.0)
        return max(d.length, 1e-9)
    return ppu


def _viewer(rv):
    inv = rv.view_matrix.inverted()
    cam, back = inv.translation.copy(), inv.col[2].xyz.normalized()
    if rv.is_perspective:
        return lambda p: (cam - Vector(p)).normalized()
    return lambda p: back


def _line_size():
    """The Direction Line Size of the add-on preferences (1 when not installed as an add-on)."""
    try:
        addon = bpy.context.preferences.addons.get(__package__)
        return min(max(float(addon.preferences.line_size), 0.25), 3.0) if addon else 1.0
    except Exception:
        return 1.0


def _draw(st):
    try:
        st.op.bl_idname          # the operator ended without removing this (error): stop drawing
    except Exception:
        _remove(st)
        return
    if not st.segs or not st.segs[0]:
        return
    pushed = False
    try:
        import gpu
        from gpu_extras.batch import batch_for_shader
        rv, region = bpy.context.region_data, bpy.context.region
        if rv is None or region is None:
            return
        sd = bpy.context.space_data
        if sd is not None and not getattr(sd.overlay, "show_overlays", True):
            return              # Viewport Overlays off (Shift+Alt+Z): hidden like Blender's own
        sh = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        # Resolution Scale (and the screen's DPI) only: pixel_size / ui_line_width already hold
        # the Resolution Scale plus the Line Width setting (Thick: +1 px), so multiplying them
        # by ui_scale made the lines 6x wider at Thick and scale 2 instead of 2x
        ui = max(bpy.context.preferences.system.ui_scale, 0.5) * _line_size()
        view = _viewer(rv)
        key = (tuple(round(x, 3) for row in rv.perspective_matrix for x in row), region.width, region.height)
        if st.dirty or st.batches is None:
            st.batches = [batch_for_shader(sh, "LINES", {"pos": st.segs[0]})]
            st.dirty, st.chev_key = False, None
        if st.chev_key != key:
            # chevrons follow the view (their size in pixels, facing the viewer)
            st.batches = st.batches[:1]
            ch = chevron_pairs(st.segs[1], view, _px_per_unit(rv, region), ui)
            if ch:
                st.batches.append(batch_for_shader(sh, "LINES", {"pos": ch}))
            st.chev_key = key
        size = (float(region.width), float(region.height))
        col = COLOURS[1 if st.swap else 0]

        def run(width, rgba):
            sh.bind()
            sh.uniform_float("viewportSize", size)
            sh.uniform_float("lineWidth", width)
            sh.uniform_float("color", rgba)
            for b in st.batches:
                b.draw(sh)
        # a little towards the viewer: clear of the surface whatever its slope, also on a silhouette
        gpu.matrix.push()
        pushed = True
        gpu.matrix.translate(view(st.centre) * (st.size * SHIFT))
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_mask_set(False)
        # behind the surface: dimmer, but the whole line can be followed
        gpu.state.depth_test_set("NONE")
        run(3.5 * ui, (col[0], col[1], col[2], 0.5))
        # in front: a dark rim, then the colour
        gpu.state.depth_test_set("LESS_EQUAL")
        run(8.0 * ui, (0.0, 0.0, 0.0, 0.9))
        run(4.5 * ui, (col[0], col[1], col[2], 1.0))
        st.error = None
        st.drawn += 1
    except Exception as e:
        st.error = repr(e)          # never breaks the viewport; kept for debugging
    finally:
        try:
            import gpu
            if pushed:
                gpu.matrix.pop()
            gpu.state.depth_mask_set(True)
            gpu.state.depth_test_set("NONE")
            gpu.state.blend_set("NONE")
        except Exception:
            pass
