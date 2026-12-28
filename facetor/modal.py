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

"""The interactive Facetor operator (Alt+B), its status bar and menu entry."""

import time

import bpy
import bmesh

from . import late, made, memo, overlay_direction
from . import process as proc
from .areas import separate
from .corners import measure_shape
from .counts import _count_of, _too_many, differ
from .recess import RECESS_KEY, _with_clip_cache
from .safety import _restore
from .selection import Directions, directions, tri_count


COUNT = "count"         # op._touched: the number of segments itself was set, not only a width or a shape


def _asked(op, context, restore):
    """The count shown is one piece's. Asked for, the pieces that have another one get it too. Tells once for
    each direction whether there are any (op._uneven). Returns the change's result when it just ran, else None.
    restore: puts the meshes back as they are now."""
    uneven = op._uneven = getattr(op, "_uneven", None) or {}
    if op.swap in uneven:
        return None
    if made.exact(op, context):
        uneven[op.swap] = False         # given to every piece by an earlier change
        return None

    def sizes():
        meshes = [bmesh.from_edit_mesh(o.data) for o in context.objects_in_mode_unique_data if o.type == "MESH"]
        return [(len(bm.verts), len(bm.faces)) for bm in meshes]
    op._as_is, was, op._tells = False, sizes(), True
    try:
        err, ok = op._run(context)
    finally:
        op._tells = False
    uneven[op.swap] = found = op._uneven_run
    if found and not err:
        return err, ok
    changed = err or sizes() != was
    overlay_direction.clear(op)
    restore()
    if not found and changed and err != proc.CRACK_ERR:
        uneven[op.swap] = differ(op, context) or bool(err) and differ(op, context, proc.creased_parts)
        restore()
    return None


def _asked_again(op, context):
    """_asked for the redo panel, which keeps no copy of the meshes."""
    kept = [(o.data, bmesh.from_edit_mesh(o.data).copy(), list(o.data.get(RECESS_KEY, [])))
            for o in context.objects_in_mode_unique_data if o.type == "MESH"]

    def restore():
        for me, snap, recess in kept:
            _restore(bmesh.from_edit_mesh(me), snap)
            bmesh.update_edit_mesh(me)
            if recess:
                me[RECESS_KEY] = recess
            elif RECESS_KEY in me:
                del me[RECESS_KEY]
    try:
        return _asked(op, context, restore)
    finally:
        for _, snap, _ in kept:
            snap.free()


def _shape_keys(op, context):
    """True, with the error, when an object has shape keys: a changed mesh, even put back by Esc,
    would lose the shape of each key."""
    names = [o.name for o in context.objects_in_mode_unique_data
             if o.type == "MESH" and o.data.shape_keys is not None]
    if names:
        op.report({"ERROR"}, "Remove the shape keys of %s first. A change of segments would lose them." % names[0])
    return bool(names)


def _others(op, context):
    """The other direction's change, on top of this one (_goes_first): (error, did anything)."""
    saved = (op.swap, op.segments, op.shape, op.width, op.profile_shape, op.info)
    drawn, op._dir_overlay = getattr(op, "_dir_overlay", None), None
    err, ok = None, True
    try:
        for d, vals in list(op._steps.items()):
            if d != saved[0] and not err:
                op.swap = d
                op.segments, op.shape, op.width, op.profile_shape = vals
                err, ok = op._run(context)
    finally:
        op.swap, op.segments, op.shape, op.width, op.profile_shape, op.info = saved
        op._dir_overlay = drawn
    return err, ok


class MESH_OT_facetor(bpy.types.Operator):
    """Change the number of segments of a cylinder, bevel, fillet or hole while keeping its silhouette"""
    bl_idname = "mesh.facetor"
    bl_label = "Facetor"
    bl_options = {"REGISTER", "UNDO"}

    segments: bpy.props.IntProperty(name="Segments", default=8, min=1, max=1024,
                                    description="New number of segments: the sides of a cylinder or the segments of a bevel")
    swap: bpy.props.BoolProperty(name="Swap Direction", default=False, options={"SKIP_SAVE"},
                                 description="Change the other direction: the segments of a bevel instead of its sides, or the reverse")
    shape: bpy.props.EnumProperty(name="Profile Type", default="KEEP", items=[
        ("KEEP", "Keep Silhouette", "Follow the existing shape: an arc, a circle or a smooth curve"),
        ("ROUND", "Round", "Rebuild a round bevel from its corner, also from a chamfer"),
        ("CUSTOM", "Custom Profile", "Use the Bevel tool's custom profile"),
    ], options={"SKIP_SAVE"})
    profile_shape: bpy.props.FloatProperty(name="Shape", default=0.5, min=0.0, max=1.0, options={"SKIP_SAVE"},
                                           description="Shape of the profile: 0.5 is round, 1 a square corner, 0.25 straight and 0 square inward")
    width: bpy.props.FloatProperty(name="Width", default=1.0, min=0.0, soft_max=3.0, options={"SKIP_SAVE"},
                                   description="Width of the bevel compared to the current one: 1 keeps it, "
                                               "0 turns it back into a sharp edge")
    triangulate: bpy.props.BoolProperty(name="Triangulate N-gons", default=False,
                                        description="Triangulate the faces with more than 4 sides left by the change, "
                                                    "around a hole or on a cap")
    segments_other: bpy.props.IntProperty(name="Other Direction", default=0, min=0, max=1024, options={"SKIP_SAVE"},
                                          description="Number of segments in the other direction of the part, "
                                                      "the one S switches to")
    info: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    # counts the part had before the change (-1: unknown): a direction whose value didn't change
    # is left alone when the panel runs the operator again
    main_was: bpy.props.IntProperty(default=-1, options={"HIDDEN", "SKIP_SAVE"})
    other_was: bpy.props.IntProperty(default=-1, options={"HIDDEN", "SKIP_SAVE"})
    # the number was asked for, not only a width or a shape: given to every piece, even when it is the one shown
    main_asked: bpy.props.BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})
    other_asked: bpy.props.BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})
    # replayed like the modal: which direction came first, and the profile it was changed with
    # (first_shape "" = the same as the panel's)
    other_first: bpy.props.BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})
    other_visited: bpy.props.BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})
    first_shape: bpy.props.StringProperty(default="", options={"HIDDEN", "SKIP_SAVE"})
    first_width: bpy.props.FloatProperty(default=1.0, options={"HIDDEN", "SKIP_SAVE"})
    first_profile: bpy.props.FloatProperty(default=0.5, options={"HIDDEN", "SKIP_SAVE"})
    # the modal ended in the other direction: the panel's profile type / width / shape are its
    last_other: bpy.props.BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH"

    def draw(self, context):
        lay = self.layout
        if self.info:
            for line in self.info.split("\n"):
                lay.label(text=line, icon="INFO")
        lay.prop(self, "segments")
        if self.swap:
            lay.prop(self, "swap")
        elif self.other_was > 0 or self.segments_other > 0:
            lay.prop(self, "segments_other")
        lay.prop(self, "shape")
        lay.prop(self, "width")
        if self.shape == "ROUND":
            lay.prop(self, "profile_shape")
        elif self.shape == "CUSTOM":
            lay.template_curveprofile(context.tool_settings, "custom_bevel_profile_preset")
        lay.prop(self, "triangulate")

    # ----- what is selected, and how many segments it has now
    @_with_clip_cache
    @memo.using()
    def _current_count(self, context):
        self._guessed = False      # True: the count is only a guess (nothing round was read)
        for obj in context.objects_in_mode_unique_data:
            if obj.type == "MESH":
                with directions(self, obj):
                    made.seed(self, obj)
                    found = made.count(self, obj) or _count_of(self, obj)
                if found is not None:
                    return found
        return None, None

    # ----- one run on every object; returns (error, did_anything)
    @memo.using(forget_after=True)
    def _run(self, context):
        did_any = self._uneven_run = False
        self._ways = {**getattr(self, "_ways", {}), bool(self.swap): {}}
        infos = []
        tris = [0, 0]
        for obj in context.objects_in_mode_unique_data:
            if obj.type != "MESH":
                continue
            bm = bmesh.from_edit_mesh(obj.data)
            tris[0] += tri_count(bm)
            err = _too_many(self, bm)
            if err:
                return err, False
            with directions(self, obj):
                made.seed(self, obj)
                err, did, info = self.process(context, obj)
            if err:
                return err, False
            did_any |= did
            infos += info
            tris[1] += tri_count(bmesh.from_edit_mesh(obj.data))
        if not did_any:
            return "Select the faces of a cylinder, pipe, bevel or fillet, or the edge loop of a hole. Nothing here can be changed.", False
        self.info = ", ".join(infos)[:110] + "\nTris: %d -> %d" % (tris[0], tris[1])
        self._dirs.follow = True        # another direction changed next is changed on this result
        return None, True

    def execute(self, context):
        if _shape_keys(self, context):
            return {"CANCELLED"}
        self._dirs, self._ways = Directions(), {}
        self._as_is, self._uneven = False, {}
        made.start(self, context)
        if self.swap:
            # only the other direction (scripts)
            err, ok = self._run(context)
            if err:
                self.report({"ERROR"}, err)
                return {"CANCELLED"}
            made.note(self, context, None, self.segments, separate)
            return {"FINISHED"}
        # both directions, as set in the panel, in the order they were changed in the modal (the
        # second on top of the first). A direction whose count didn't change and that has no
        # width / profile to apply is left alone (S without change keeps nothing)
        main_was = getattr(self, "main_was", -1)
        other, other_was = getattr(self, "segments_other", 0), getattr(self, "other_was", -1)
        cur = (self.shape, self.width, self.profile_shape)
        first_shape = getattr(self, "first_shape", "")
        first = (first_shape, self.first_width, self.first_profile) if first_shape else None
        last_other = getattr(self, "last_other", False)
        order = [True, False] if getattr(self, "other_first", False) else [False, True]
        seg = self.segments
        infos, asked = [], {}
        ran = False
        for i, swap in enumerate(order):
            # each direction with the profile it was changed with: the first kept one its own,
            # the last one the panel's; a direction only passed through in Keep
            if i == 0 and first:
                shape = first
            elif swap == last_other:
                shape = cur
            else:
                shape = ("KEEP", 1.0, cur[2])
            # a width / profile only redoes a direction the modal went to
            shaped = (shape[0] != "KEEP" or abs(shape[1] - 1.0) > 1e-6) and \
                (not swap or getattr(self, "other_visited", False))
            if swap:
                count, was = other, other_was
                if count <= 0 or (count == was and not shaped and not getattr(self, "other_asked", False)):
                    continue
            else:
                count, was = seg, main_was
                if count == was and not shaped and not getattr(self, "main_asked", False):
                    continue
            self.swap, self.segments = swap, count
            self.shape, self.width, self.profile_shape = shape
            try:
                res = _asked_again(self, context) if count == was and not shaped else None
                if count == was and not shaped and not self._uneven[swap]:
                    continue            # every piece has it
                err, ok = res or self._run(context)
            finally:
                self.swap, self.segments = False, seg
                self.shape, self.width, self.profile_shape = cur
            if err:
                self.report({"ERROR"}, err)
                return {"CANCELLED"}
            infos.append(self.info)
            ran = True
            if count != was or getattr(self, "other_asked" if swap else "main_asked", False):
                asked[swap] = count
        if ran:
            made.note(self, context, asked.get(False), asked.get(True), separate)
        else:
            # nothing set: the part stays as it is, like in the modal
            if self.triangulate:
                proc.triangulate_around(context)
            infos.append("Left as it is")
        if len(infos) > 1:
            heads = [i.split("\n")[0] for i in infos]
            self.info = ", ".join(heads)[:110] + "\n" + infos[-1].split("\n")[-1]
        return {"FINISHED"}

    def _same(self):
        """True if the direction shows what it had (its own count, Keep, width 1)."""
        was = getattr(self, "_was", {}).get(self.swap)
        return (was is not None and self.segments == was and self.shape == "KEEP"
                and abs(self.width - 1.0) < 1e-6)

    def _back(self):
        """True if nothing is asked of the direction. The count shown is one piece's: typed or scrolled
        to, it is asked of the pieces that have another one."""
        return self._same() and not (self._touched == COUNT and getattr(self, "_uneven", {}).get(self.swap))

    def _keep_step(self, steps):
        """What the current direction sets, kept in `steps` (or taken out when it is back as it
        was). A direction not touched, or failing, keeps what was kept for it before."""
        if self._touched and not self._err:
            steps.pop(self.swap, None)
            if not self._back():
                others = dict(steps)
                steps[self.swap] = (self.segments, self.shape, self.width, self.profile_shape)
                if getattr(self, "_goes_first", False):
                    # applied before the other direction
                    for d in others:
                        steps[d] = steps.pop(d)

    def _replay(self, context, skip):
        """The snapshot the current direction is changed on: the original with the directions
        kept other than `skip` applied in their order (like the redo panel). A direction that
        doesn't apply any more is dropped."""
        self._replayed = self._as_is = False
        self._restore_all(context, original=True)
        saved = (self.swap, self.segments, self.shape, self.width, self.profile_shape, self.info)
        failed = []
        try:
            for d, vals in list(self._steps.items()):
                if d == skip or getattr(self, "_goes_first", False):
                    continue
                self.swap = d
                self.segments, self.shape, self.width, self.profile_shape = vals
                err, ok = self._run(context)
                if err:
                    failed.append(d)
        finally:
            self.swap, self.segments, self.shape, self.width, self.profile_shape, self.info = saved
        for d in failed:
            self._steps.pop(d, None)
        self._replayed = any(d != skip for d in self._steps) and not getattr(self, "_goes_first", False)
        self._snap_gen = getattr(self, "_snap_gen", 0) + 1
        for obj in context.objects_in_mode_unique_data:
            if obj.name in self._snaps:
                self._snaps[obj.name].free()
                bm = bmesh.from_edit_mesh(obj.data)
                self._snaps[obj.name] = bm.copy()
                self._props[obj.name] = list(obj.data.get(RECESS_KEY, []))
                self._active[obj.name] = bm.faces.active.index if bm.faces.active else None
                memo.mark(self, bm, ("snap", self._snap_gen))

    def _store_counts(self):
        """Values for the redo panel: each direction's count (what was set, else what it had),
        the order they were changed in and the profile each was changed with."""
        was = getattr(self, "_was", {})
        steps = dict(getattr(self, "_steps", {}))
        if hasattr(self, "_touched"):
            self._keep_step(steps)
        order = list(steps)
        self.main_was = was.get(False) or -1
        self.other_was = was.get(True) or -1
        uneven = getattr(self, "_uneven", {})
        self.main_asked, self.other_asked = (d in steps and (steps[d][0] != was.get(d) or bool(uneven.get(d)))
                                             for d in (False, True))
        self.segments = steps[False][0] if False in steps else (was.get(False) or self.segments)
        self.segments_other = steps[True][0] if True in steps else (was.get(True) or 0)
        self.other_visited = getattr(self, "_other_visited", False)
        if len(order) == 2:
            self.other_first = order[0]
            self.first_shape, self.first_width, self.first_profile = steps[order[0]][1:]
        else:
            self.other_first, self.first_shape = False, ""
        last = order[-1] if order else self.swap
        self.last_other = bool(last)
        if last in steps:
            self.shape, self.width, self.profile_shape = steps[last][1:]
        self.swap = False
        if steps:
            made.note(self, bpy.context, self.segments if self.main_asked else None,
                      self.segments_other if self.other_asked else None, separate)

    # ----- interactive: mouse wheel
    def invoke(self, context, event):
        if _shape_keys(self, context):
            return {"CANCELLED"}
        self._dirs, self._ways = Directions(), {}
        made.start(self, context)
        # every Alt+B starts fresh: main direction, Keep Silhouette, default width; the shape is
        # the part's own (a fillet already changed to 0.85 starts P / Round at 0.85, not 0.5)
        self.swap = False
        self.shape = "KEEP"
        self.width = 1.0
        self._shape_found = 0.5
        try:
            obj = context.edit_object
            if obj is not None and obj.type == "MESH":
                sel = [f for f in bmesh.from_edit_mesh(obj.data).faces if f.select]
                found = measure_shape(sel) if sel else None
                if found is not None:
                    self._shape_found = found
        except Exception:
            pass
        self.profile_shape = self._shape_found
        self._touched = False
        # what is read on the part (axis, rings, grids...) is kept while the modal runs
        memo.start(self)
        self._snap_gen = 0
        for obj in context.objects_in_mode_unique_data:
            if obj.type == "MESH":
                # the snapshots taken below are copies of it: the same state as the original
                memo.mark(self, bmesh.from_edit_mesh(obj.data), ("orig",))
        # modes already found not to fit this selection: skipped on the next mouse moves
        self._not_modes = {}
        n, _ = self._current_count(context)
        if n:
            self.segments = n
        known = bool(n) and not self._guessed
        self.segments_other, self.main_was, self.other_was = 0, -1, -1
        self.main_asked = self.other_asked = False
        if context.area is None or context.area.type != "VIEW_3D":
            self.main_was = n if known else -1
            memo.stop(self)
            return self.execute(context)
        # counts of both directions before the change, and the values set in each (redo panel)
        self.swap = True
        try:
            n_other, _ = self._current_count(context)
        except Exception:
            n_other = None
        self.swap = False
        self._was = {False: n, True: n_other}
        self._known = {False: known, True: bool(n_other)}
        # what each direction was set to, in the order they were set: {swap: (segments, shape,
        # width, profile_shape)}. The mesh is always the original with these applied in order,
        # then the current direction (what the redo panel does too)
        self._steps = {}
        self._uneven = {}       # {swap: some piece had another count than the one shown}
        # directions that must be changed before the other one (see "S"), and if this one is
        self._firsts, self._goes_first = set(), False
        self._snaps, self._orig, self._active = {}, {}, {}
        self._props, self._props_orig = {}, {}
        for obj in context.objects_in_mode_unique_data:
            if obj.type == "MESH":
                bm = bmesh.from_edit_mesh(obj.data)
                self._snaps[obj.name] = bm.copy()
                self._orig[obj.name] = bm.copy()
                self._props[obj.name] = self._props_orig[obj.name] = list(obj.data.get(RECESS_KEY, []))
                self._active[obj.name] = bm.faces.active.index if bm.faces.active else None
        self._start_x = event.mouse_x
        self._start_width = self.width
        self._start_profile = self.profile_shape
        self._mouse_profile = False
        self._mouse_width = False
        self._fine = False
        self._typed = ""
        self._err = ""
        self._last_ok = {}
        self._other_visited = False
        overlay_direction.start(self, context)     # the active direction, drawn in the viewport
        self._apply(context)
        if self._err and not self._applied_once:
            self._cleanup(context)
            self.report({"ERROR"}, self._err)
            return {"CANCELLED"}
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _restore_all(self, context, original=False):
        # the snapshot already has the other direction's change, or it is the part as it was
        self._dirs.follow = not original and getattr(self, "_replayed", False)
        for obj in context.objects_in_mode_unique_data:
            snap = (self._orig if original else self._snaps).get(obj.name)
            if snap is None:
                continue
            prop = (self._props_orig if original else self._props).get(obj.name)
            if prop:
                obj.data[RECESS_KEY] = prop
            elif RECESS_KEY in obj.data:
                del obj.data[RECESS_KEY]
            bm = bmesh.from_edit_mesh(obj.data)
            _restore(bm, snap)
            idx = self._active.get(obj.name)
            if idx is not None:
                bm.faces.ensure_lookup_table()
                if idx < len(bm.faces):
                    bm.faces.active = bm.faces[idx]
            bmesh.update_edit_mesh(obj.data)
            # the mesh is now that snapshot: what was read on it before can be reused
            gen = getattr(self, "_snap_gen", 0)
            memo.mark(self, bm, ("orig",) if original or not gen else ("snap", gen))

    def _apply(self, context):
        late.done(self, context)
        t0 = time.perf_counter()
        overlay_direction.clear(self)
        self._restore_all(context)
        # nothing asked of this direction yet (its own count, Keep, width 1)
        res = _asked(self, context, lambda: self._restore_all(context)) if self._same() and self._touched == COUNT else None
        self._as_is = self._back() and bool(getattr(self, "_known", {}).get(self.swap))
        err, ok = res or self._run(context)
        if getattr(self, "_goes_first", False) and not err:
            if not self._touched or self._back():
                self._restore_all(context)      # not changed: the part with the other change only
            self._as_is = False
            err, ok = _others(self, context)
        if err:
            overlay_direction.clear(self)
            self._restore_all(context)
            if self._as_is and err != proc.CRACK_ERR:
                # a count that can't be rebuilt is no error, the part stays as it is
                err, ok, self.info = None, True, ""
                for obj in context.objects_in_mode_unique_data:
                    if obj.type == "MESH":
                        overlay_direction.note(self, obj, "own")
        elif ok and not getattr(self, "_goes_first", False) and (not self._touched or self._back()):
            # nothing set in this direction: the part stays as it is, or with the other direction's
            # change only. The run above only said it can be changed, and drew the direction
            self._restore_all(context)
            if self.triangulate and not getattr(self, "_steps", None):
                proc.triangulate_around(context)
            n = sum(tri_count(bmesh.from_edit_mesh(obj.data)) for obj in context.objects_in_mode_unique_data
                    if obj.type == "MESH")
            self.info = "%s\nTris: %d -> %d" % (self.info.split("\n")[0], n, n)
        self._err = err or ""
        self._applied_once = getattr(self, "_applied_once", False) or bool(ok)
        if ok and not err:
            # last values that worked in this direction (confirming on an error goes back to them)
            if not hasattr(self, "_last_ok"):
                self._last_ok = {}
            self._last_ok[self.swap] = (self.segments, self.shape, self.width, self.profile_shape,
                                        self._touched)
        self._took = time.perf_counter() - t0
        _show_header(self, context)

    def _cleanup(self, context):
        late.done(self, context)
        overlay_direction.stop(self)
        memo.stop(self)
        for snap in list(self._snaps.values()) + list(getattr(self, "_orig", {}).values()):
            snap.free()
        self._snaps, self._orig = {}, {}
        if context.area:
            context.area.header_text_set(None)
        ws = getattr(context, "workspace", None)
        if ws is not None and hasattr(ws, "status_text_set"):
            ws.status_text_set(None)

    def modal(self, context, event):
        t, v = event.type, event.value
        if t in {"MIDDLEMOUSE", "TRACKPADPAN", "TRACKPADZOOM", "NDOF_MOTION"} or t.startswith("NUMPAD_") and t not in {
                "NUMPAD_PLUS", "NUMPAD_MINUS", "NUMPAD_ENTER", "NUMPAD_PERIOD"} and t not in _DIGITS:
            return {"PASS_THROUGH"}
        up = t in {"WHEELUPMOUSE", "NUMPAD_PLUS", "EQUAL", "UP_ARROW"} and v in {"PRESS", "NOTHING"}
        down = t in {"WHEELDOWNMOUSE", "NUMPAD_MINUS", "MINUS", "DOWN_ARROW"} and v in {"PRESS", "NOTHING"}
        if late.pending(self):
            if t == "TIMER":
                if late.due(self):
                    self._apply(context)
                return {"RUNNING_MODAL"}
            if v == "PRESS" and not (up or down) and t not in late.QUIET:
                self._apply(context)            # the number in the header first, then this key
        digit = _DIGITS.get(t)
        target = _typing_target(self)
        if t in {"PERIOD", "NUMPAD_PERIOD"} and target != "segments":
            digit = "."
        typed = getattr(self, "_typed", "")
        if target == "segments" and v == "PRESS":
            # the number of segments typed on the keyboard (like Bevel's numeric input): applied
            # as it is typed; Enter / click confirms, Esc goes back to the count before typing
            if digit is not None or (t == "BACK_SPACE" and typed):
                if not typed:
                    self._typed_was = self._typed_good = (self.segments, self._touched)
                if t == "BACK_SPACE":
                    typed = typed[:-1]
                elif typed or digit != "0":         # no leading zero
                    typed = (typed + digit)[:4]
                self._typed = typed
                self._typed_err = ""
                if typed:
                    self.segments, self._touched = min(1024, int(typed)), COUNT
                else:
                    self.segments, self._touched = self._typed_was
                self._apply(context)
                if self._err and typed:
                    # impossible (maybe only on the way, "2" before "24"): the last count that
                    # worked stays on the mesh, the error in the header
                    self._typed_err = self._err
                    self.segments, self._touched = self._typed_good
                    self._apply(context)
                    _show_header(self, context, self._typed_err)
                elif not self._err:
                    self._typed_good = (self.segments, self._touched)
                return {"RUNNING_MODAL"}
            if typed and t in {"RIGHTMOUSE", "ESC"}:
                self._typed = ""
                self.segments, self._touched = self._typed_was
                self._apply(context)
                return {"RUNNING_MODAL"}
            if typed and t in {"LEFTMOUSE", "RET", "NUMPAD_ENTER", "SPACE"}:
                self._typed = ""
                if getattr(self, "_typed_err", ""):
                    # the typed count isn't possible: the modal stays open
                    _show_header(self, context, self._typed_err)
                    return {"RUNNING_MODAL"}
                if not self._err:
                    self._store_counts()
                    self._cleanup(context)
                    return {"FINISHED"}
                # the typed count worked but a later width / shape didn't: confirmed like a
                # click on an error below (the last values that worked, else the other direction)
            if typed and t in {"R", "T", "LEFT_SHIFT", "RIGHT_SHIFT"}:
                pass                                # the typed count stays
            elif t not in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "TIMER"}:
                self._typed = typed = ""            # wheel, S, P, W...: the typed value is dropped
        if target != "segments" and v == "PRESS" and (digit is not None or (t == "BACK_SPACE" and typed)):
            # the width / shape typed on the keyboard when W / P makes the mouse set them.
            # Applied as it is typed, Enter / click confirms
            if t == "BACK_SPACE":
                typed = typed[:-1]
            elif not (digit == "." and "." in typed):
                typed = (typed + digit)[:6]
            self._typed = typed
            try:
                val = float(typed) if typed and typed != "." else None
            except ValueError:
                val = None
            if val is not None:
                if target == "width":
                    self.width = val
                else:
                    self.profile_shape = min(1.0, val)
                self._touched = self._touched or True
            self._apply(context)
            return {"RUNNING_MODAL"}
        if target != "segments" and v == "PRESS" and \
                t not in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "TIMER", "LEFT_SHIFT", "RIGHT_SHIFT"}:
            self._typed = ""
        if up or down:
            self._typed = ""
            n = self.segments
            if event.ctrl:
                n = (n // 4 + 1) * 4 if up else max(4, ((n - 1) // 4) * 4)
            else:
                n = n + 1 if up else n - 1
            self.segments = max(1, min(1024, n))
            self._touched = COUNT
            if late.wait(self, context):
                _show_header(self, context)
            else:
                self._apply(context)
            return {"RUNNING_MODAL"}
        if t == "S" and v == "PRESS":
            if not self.swap:
                # a part with one direction only (hole, flat rounded corner, strip, round part
                # with details): nothing to switch to
                self.swap = True
                try:
                    n_other, _ = self._current_count(context)
                except Exception:
                    n_other = None
                self.swap = False
                if not n_other or self._was.get(True) is None:
                    # (a band made of patches: still one direction once its patches are joined)
                    _show_header(self, context, "This part has only one direction")
                    return {"RUNNING_MODAL"}
            # what this direction is set to is kept (or dropped when it is back as it was); the
            # mesh is rebuilt from the original with the other direction's change, and this one
            # starts again from what was set in it before (else Keep and the count it has)
            self._keep_step(self._steps)
            new = not self.swap
            self._goes_first = new in self._firsts
            self._replay(context, new)
            self.swap = new
            self._uneven.pop(new, None)     # (the other direction's change may have changed it)
            if new:
                self._other_visited = True
            self._mouse_width = self._mouse_profile = False
            step = self._steps.get(new)
            if step:
                self.segments, self.shape, self.width, self.profile_shape = step
                self._touched = COUNT if self._same() else True
            else:
                self.shape, self.width = "KEEP", 1.0
                self.profile_shape = 0.5 if new else getattr(self, "_shape_found", 0.5)
                self._touched = False
                n, _ = self._current_count(context)
                was = self._was.get(new)
                if self._replayed and self._known.get(new) and was and n != was:
                    # the other change hides this direction (a band of patches joined): this one goes
                    # first, on the part as it was, and the other one on top of it
                    self._firsts.add(new)
                    self._goes_first = True
                    self._replay(context, new)
                    n = was
                if n:
                    self.segments = n
            self._apply(context)
            return {"RUNNING_MODAL"}
        if t == "P" and v == "PRESS":
            # the mouse sets the profile instead of the width (like Blender's Bevel)
            if self.shape == "KEEP":
                self.shape = "ROUND"
            self._mouse_profile = not getattr(self, "_mouse_profile", False)
            self._mouse_width = False
            self._start_x = event.mouse_x
            self._start_width = self.width
            self._start_profile = self.profile_shape
            self._touched = self._touched or True
            self._apply(context)
            return {"RUNNING_MODAL"}
        if t == "W" and v == "PRESS":
            # the mouse sets the width (in Keep too: the shape is scaled around its corner)
            self._mouse_width = not getattr(self, "_mouse_width", False)
            self._mouse_profile = False
            self._start_x = event.mouse_x
            self._start_width = self.width
            self._start_profile = self.profile_shape
            self._apply(context)
            return {"RUNNING_MODAL"}
        if t == "T" and v == "PRESS":
            self.triangulate = not self.triangulate
            self._touched = self._touched or True
            if self._steps:
                # for the whole result: the other direction's change is redone with it too
                self._replay(context, self.swap)
            self._apply(context)
            return {"RUNNING_MODAL"}
        if t == "R" and v == "PRESS":
            self._touched = self._touched or True
            order = ["KEEP", "ROUND", "CUSTOM"]
            self.shape = order[(order.index(self.shape) + 1) % 3]
            if self.shape == "KEEP" and not getattr(self, "_mouse_width", False):
                self.width = 1.0          # back to Keep: the shape as it was (W sets a width in Keep)
            self._start_x = event.mouse_x
            self._start_width = self.width
            self._apply(context)
            return {"RUNNING_MODAL"}
        if t == "MOUSEMOVE":
            if getattr(self, "_typed", "") and _typing_target(self) != "segments":
                return {"RUNNING_MODAL"}           # a typed width / shape wins over the mouse
            if self.shape != "KEEP" or getattr(self, "_mouse_width", False):
                # Shift held: ten times finer (like Blender's tools), from where the value is
                # when it's pressed or released (no jump)
                fine = bool(getattr(event, "shift", False))
                if fine != getattr(self, "_fine", False):
                    self._fine = fine
                    self._start_x = event.mouse_x
                    self._start_width = self.width
                    self._start_profile = self.profile_shape
                dx = (event.mouse_x - self._start_x) * (0.1 if fine else 1.0)
                if getattr(self, "_mouse_profile", False) and self.shape == "ROUND":
                    self.profile_shape = max(0.0, min(1.0, self._start_profile + dx / 400.0))
                else:
                    self.width = max(0.0, self._start_width + dx / 200.0)
                self._touched = self._touched or True
                if late.pending(self):
                    _show_header(self, context)     # done with the number, once the wheel stops
                else:
                    self._apply(context)
            return {"RUNNING_MODAL"}
        if t in {"LEFTMOUSE", "RET", "NUMPAD_ENTER", "SPACE"} and v == "PRESS":
            last = getattr(self, "_last_ok", {}).get(self.swap)
            if self._err and last:
                # the current value can't be done: confirm the last one that worked instead
                bad = self.segments
                self.segments, self.shape, self.width, self.profile_shape, self._touched = last
                self._apply(context)
                if not self._err:
                    self.report({"WARNING"}, "%d segments isn't possible here: %d kept" % (bad, self.segments)
                                if bad != self.segments else "The last value that worked was kept")
                    self._store_counts()
                    self._cleanup(context)
                    return {"FINISHED"}
            if self._err:
                if any(d != self.swap for d in self._steps):
                    # this direction failed, but what was set in the other one is kept
                    self._steps.pop(self.swap, None)
                    self._restore_all(context)
                    self.report({"WARNING"}, self._err + " Only the first direction was changed.")
                    self._store_counts()
                    self._cleanup(context)
                    return {"FINISHED"}
                self._restore_all(context, original=True)
                self._cleanup(context)
                self.report({"ERROR"}, self._err)
                return {"CANCELLED"}
            self._store_counts()
            self._cleanup(context)
            return {"FINISHED"}
        if t in {"RIGHTMOUSE", "ESC"} and v == "PRESS":
            self._restore_all(context, original=True)
            self._cleanup(context)
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}

    # ----- the change itself (process.py)
    def process(self, context, obj):
        """Run the change, then carry UVs / seams / sharp edges over and triangulate if asked."""
        return proc.process(self, context, obj)

    def _note_wall(self, obj):
        proc._note_wall(self, obj)

    def _wall_change(self, context, obj, bm, comps, frames, infos):
        return proc._wall_change(self, context, obj, bm, comps, frames, infos)

    def _process(self, context, obj):
        return proc._process(self, context, obj)


_DIGITS = {name: str(i) for i, name in enumerate(
    ("ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE"))}
_DIGITS.update({"NUMPAD_%d" % i: str(i) for i in range(10)})

def _typing_target(op):
    """What a typed value sets: the shape after P, the width after W, else the segments."""
    if getattr(op, "_mouse_profile", False) and op.shape == "ROUND":
        return "shape"
    if getattr(op, "_mouse_width", False):
        return "width"
    return "segments"


def _show_header(op, context, extra=""):
    """Header: only the values (like Blender's Bevel); status bar: the shortcuts."""
    shape_txt = {"KEEP": "Keep Silhouette", "ROUND": "Round", "CUSTOM": "Custom Profile (Bevel tool's profile, straight by default)"}[op.shape]
    err = getattr(op, "_err", "")
    what = op.info.split("\n")[0] if (op.info and not err) else ""
    typed = getattr(op, "_typed", "")
    target = _typing_target(op)
    parts = ["Segments: %s|" % typed if typed and target == "segments" else "Segments: %d" % op.segments]
    if what:
        head = next((p for p in what.split(", ") if " -> " in p), what.split(",")[0])
        first = head.split(" -> ")[0]          # e.g. "around 48", "fillet 12", "round part"
        kind, _, old = first.rpartition(" ")
        if old.isdigit() and kind:
            parts.append("%s (was %s)" % (kind.capitalize(), old))
        else:
            parts.append(first.capitalize())
    parts.append("Profile Type: %s" % shape_txt)
    if op.shape != "KEEP" or getattr(op, "_mouse_width", False) or abs(op.width - 1.0) > 1e-6:
        parts.append("Width: %s|" % typed if typed and target == "width" else "Width: %.2f" % op.width)
    if op.shape == "ROUND":
        parts.append("Shape: %s|" % typed if typed and target == "shape" else "Shape: %.2f" % op.profile_shape)
    parts.append("Triangulate: %s" % ("On" if op.triangulate else "Off"))
    txt = ", ".join(parts)
    if err or extra:
        txt += "   —   " + (err or extra)
    op._header = txt
    context.area.header_text_set(txt)
    ws = getattr(context, "workspace", None)
    if ws is not None and hasattr(ws, "status_text_set"):
        ws.status_text_set(_status_draw(op.shape, getattr(op, "_mouse_width", False)))


_ICONS = None


def _icon(name):
    global _ICONS
    if _ICONS is None:
        try:
            _ICONS = {i.identifier for i in
                      bpy.types.UILayout.bl_rna.functions["label"].parameters["icon"].enum_items}
        except Exception:
            _ICONS = set()
    return name if name in _ICONS else "NONE"


def _status_draw(shape, mouse_width=False):
    """Status bar shortcuts, drawn like the ones of Blender's own modal tools."""
    def draw(header, context):
        lay = header.layout
        row = lay.row(align=True)
        row.label(text="Confirm", icon=_icon("MOUSE_LMB"))
        row.separator(factor=2)
        row.label(text="Cancel", icon=_icon("EVENT_ESC"))
        row.separator(factor=2)
        row.label(text="Segments", icon=_icon("MOUSE_MMB_SCROLL"))
        row.separator(factor=2)
        row.label(icon=_icon("EVENT_CTRL"))
        row.label(text="Multiple of 4", icon=_icon("MOUSE_MMB_SCROLL"))
        row.separator(factor=2)
        row.label(text="0-9  Type a Value")
        row.separator(factor=2)
        row.label(text="Other Direction", icon=_icon("EVENT_S"))
        row.separator(factor=2)
        row.label(text="Profile Type", icon=_icon("EVENT_R"))
        row.separator(factor=2)
        row.label(text="Width (Mouse)", icon=_icon("EVENT_W"))
        if shape != "KEEP" or mouse_width:
            row.separator(factor=2)
            row.label(text="Width", icon=_icon("MOUSE_MOVE"))
            row.separator(factor=2)
            row.label(text="Precision", icon=_icon("EVENT_SHIFT"))
        row.separator(factor=2)
        row.label(text="Shape", icon=_icon("EVENT_P"))
        row.separator(factor=2)
        row.label(text="Triangulate", icon=_icon("EVENT_T"))
        row.separator(factor=2)
        row.label(text="Navigate", icon=_icon("MOUSE_MMB"))
    return draw


def menu_func(self, context):
    self.layout.operator(MESH_OT_facetor.bl_idname)
