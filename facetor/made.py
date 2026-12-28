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

"""What the tool made, kept on the mesh: the count asked for and the way it runs, for the very faces of the
result. Opened again they are known, not guessed: a fillet of 16 fine segments reads like a chamfer, from one
side to the other, a round border like another number. A face moved, added or taken out since: read again."""

import functools
import hashlib
import json
import struct

import bmesh
from mathutils import Vector

KEY = "facetor_made"
MOST = 40           # results kept on a mesh, the last ones
POINTS = 24         # places where the direction is kept, for one result
UNKNOWN = 0


def _print_of(faces):
    """The same for the same faces only, whatever their order."""
    rows = sorted(b"".join(sorted(struct.pack("3f", *v.co) for v in f.verts)) for f in faces)
    return hashlib.blake2b(b"|".join(rows), digest_size=8).hexdigest()


@functools.lru_cache(maxsize=8)
def _read(text):
    """[(number of faces, print, count, count of the other direction, [(point, vector)])], never changed in place."""
    try:
        return [(n, mark, one, two, [(Vector(w[:3]), Vector(w[3:])) for w in way]) for n, mark, one, two, way in json.loads(text)]
    except (ValueError, TypeError):
        return []


def held(obj, faces=None):
    """What was made with exactly the selected faces, or None."""
    text = obj.data.get(KEY)
    if not isinstance(text, str):
        return None
    if faces is None:
        faces = [f for f in bmesh.from_edit_mesh(obj.data).faces if f.select]
    same = [e for e in _read(text) if e[0] == len(faces)]
    if not faces or not same:
        return None
    mark = _print_of(faces)
    return next((e for e in reversed(same) if e[1] == mark), None)


def count(op, obj):
    """(count, True) of the operator's direction when it is known, else None."""
    e = held(obj)
    n = e[3 if op.swap else 2] if e else UNKNOWN
    return (n, True) if n else None


def seed(op, obj):
    """The recorded direction of the selected faces, followed by selection.analyse."""
    dirs = getattr(op, "_dirs", None)
    if dirs is None or dirs.follow:
        return
    e = held(obj)
    dirs.known.discard(obj.name)
    if e and e[4]:
        dirs.samples[obj.name] = e[4]
        dirs.known.add(obj.name)


def start(op, context):
    """What is known of the selection before the change."""
    op._held = {o.name: held(o) for o in context.objects_in_mode_unique_data if o.type == "MESH"}


def exact(op, context):
    """True when every piece of the selection was given the number shown."""
    found = [held(o) for o in context.objects_in_mode_unique_data if o.type == "MESH"
             and any(f.select for f in bmesh.from_edit_mesh(o.data).faces)]
    return bool(found) and all(e and e[3 if op.swap else 2] == op.segments for e in found)


def _way(op, obj):
    """[(point, vector)] along the main direction: as the part was read, or as the arrows drawn on the result
    when nothing was read or when they say something else."""
    dirs, back = getattr(op, "_dirs", None), obj.matrix_world.inverted_safe()
    read = list(dirs.samples.get(obj.name, ())) if dirs else []
    drawn = []
    for pts, _, closed in getattr(op, "_ways", {}).get(False, {}).get(obj.name, ()):
        pts = [back @ p for p in pts]
        for a, b in zip(pts, pts[1:] + pts[:1] if closed else pts[1:]):
            if (b - a).length > 1e-9:
                drawn.append(((a + b) / 2, (b - a).normalized()))
    if read and drawn:
        near = dirs.near(obj.name)
        if sum(abs(near(p).dot(v)) for p, v in drawn) < 0.5 * len(drawn):
            read = []
    return read or drawn


def _thin(way, faces):
    """At most POINTS of them, spread over these faces."""
    if len(way) <= POINTS or not faces:
        return way[:POINTS]
    out = {}
    for f in faces[::max(1, len(faces) // POINTS)]:
        c = f.calc_center_median()
        k = min(range(len(way)), key=lambda i: (way[i][0] - c).length_squared)
        out[k] = way[k]
    return list(out.values())[:POINTS]


def note(op, context, main, other, split):
    """After a change: `main` and `other`, the numbers asked for in each direction, None for one that wasn't. What was
    known of that one still holds. split: the faces in separate areas, each one has the number too."""
    for obj in context.objects_in_mode_unique_data:
        if obj.type != "MESH":
            continue
        sel = [f for f in bmesh.from_edit_mesh(obj.data).faces if f.select]
        if not sel:
            continue
        was = getattr(op, "_held", {}).get(obj.name)
        one, two = (n or (was[k] if was else UNKNOWN) for n, k in ((main, 2), (other, 3)))
        way = _way(op, obj)
        if not (one or two or way):
            continue
        areas = split(sel)
        new = []
        for faces in ([sel] + areas if len(areas) > 1 else [sel]):
            new.append([len(faces), _print_of(faces), one, two,
                        [[round(x, 6) for x in (*p, *v)] for p, v in _thin(way, faces)]])
        text = obj.data.get(KEY)
        old = json.loads(text) if isinstance(text, str) and _read(text) else []
        marks = {e[1] for e in new}
        obj.data[KEY] = json.dumps([e for e in old if e[1] not in marks][-MOST:] + new[-MOST:], separators=(",", ":"))
