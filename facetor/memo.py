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

"""Detection results kept between the modal's steps.

Every wheel step restores the same snapshot and reads the part again: the axis, the rings, the
grids, whether it is a fillet network... come out the same each time. While the modal runs, the
functions marked with `cached` keep their result for a mesh state and give it back on the next
step instead of reading the part again.

A mesh state is: the snapshot it was restored from (a token the modal sets after each restore
and drops when a run returns), its element counts, the selection, the active face and, up to
LARGE vertices, every vertex position and face (its vertices, normal, material and smooth flag),
else the selected faces with their neighbours: all that the cached functions read. BMesh
elements die across restores: results are kept with element indices and rebuilt on the current
mesh, fresh objects each time (callers may change what they get). A result holding anything
else than plain values, containers, mathutils values, numpy arrays, BMesh elements, the add-on's
plain objects (Grid) and closures over those is not kept. Outside the modal (redo panel,
scripts) nothing is kept.

What is read all over the mesh before a change, to carry UVs, marks and normals (`reading`), is kept
too, by the content of the whole mesh.

FACETOR_MEMO_CHECK=1 in the environment recomputes every result given back and prints
"MEMO MISMATCH" when it differs (for the tests)."""

import hashlib
import os
import struct
import time
import types
from array import array

import bmesh
import numpy as np
from mathutils import Color, Euler, Matrix, Quaternion, Vector

CHECK = bool(os.environ.get("FACETOR_MEMO_CHECK"))
LARGE = 20000           # above this many vertices, only the selection and its neighbours are hashed
_ACTIVE = None          # the Memo of the modal step being run, else None
_STATS = {"hit": 0, "miss": 0, "skip": 0, "unsupported": 0, "mismatch": 0}
KEEP = 64               # results kept at most (the snapshot's are read again after each change)
_NONE = object()
_EMPTY = object()      # an empty closure cell


class Memo:
    """Kept on the operator from invoke to the end of the modal."""

    def __init__(self):
        self.store = {}
        self.tokens = {}        # id(bm) -> (bm, token)
        self.busy = False       # inside a cached function: nested calls are computed
        self.cheap = {}         # function -> the most faces it was quicker to run on than to look up
        self.readings = {}      # content of a mesh -> what was read all over it (see `reading`)
        self.faces = {}         # content of some faces -> what was read on them (see `of_faces`)


_PLAIN = (bool, int, float, str)
_ELEM_KIND = {bmesh.types.BMVert: ("verts", bmesh.types.BMVert), bmesh.types.BMEdge: ("edges", bmesh.types.BMEdge),
              bmesh.types.BMFace: ("faces", bmesh.types.BMFace)}


def _plain_keys(d):
    return all(k is None or type(k) in _PLAIN or
               (type(k) is tuple and all(y is None or type(y) in _PLAIN for y in k)) for k in d)


class _Unsupported(Exception):
    pass


# ---------------------------------------------------------------- tokens (set by the modal)

def start(op):
    """A new Memo for this modal (invoke)."""
    op._memo = Memo()


def stop(op):
    op._memo = None


def mark(op, bm, token):
    """`bm` is now exactly the state named `token` (restored from a snapshot, or untouched)."""
    m = getattr(op, "_memo", None)
    if m is not None:
        m.tokens[id(bm)] = (bm, token)


def forget(op):
    """The mesh may have changed: no state is known until the next mark."""
    m = getattr(op, "_memo", None)
    if m is not None:
        m.tokens.clear()
    elif getattr(op, "_readings", None):
        op._readings = None         # outside the modal, for the attempts of one run only


class use:
    """with use(op): the cached functions may keep / give back results for this operator."""

    def __init__(self, op):
        self.op = op

    def __enter__(self):
        global _ACTIVE
        self.prev = _ACTIVE
        m = getattr(self.op, "_memo", None)
        # the wall's own count read inside a run (its radius already changed): not kept
        _ACTIVE = m if m is not None and not getattr(self.op, "_in_wall", False) else None

    def __exit__(self, *a):
        global _ACTIVE
        _ACTIVE = self.prev


# ---------------------------------------------------------------- encoding

class _Node:
    """A mutable container or object in an encoded result (shared references stay shared)."""
    __slots__ = ("kind", "data", "cls")

    def __init__(self, kind, data=None, cls=None):
        self.kind, self.data, self.cls = kind, data, cls


class _Elem(tuple):
    """A BMesh element: (kind, index[, loop position])."""
    __slots__ = ()


class _Value(tuple):
    """A mathutils value or a tuple: (kind, payload)."""
    __slots__ = ()


def _encode(x, args, seen):
    t = type(x)
    if x is None or t in (bool, int, float, str, bytes) or isinstance(x, np.generic):
        return x
    if t is bmesh.types.BMVert:
        return _Elem(("v", x.index))
    if t is bmesh.types.BMFace:
        return _Elem(("f", x.index))
    if t is bmesh.types.BMEdge:
        return _Elem(("e", x.index))
    if t is bmesh.types.BMLoop:
        return _Elem(("l", x.face.index, list(x.face.loops).index(x)))
    if t in (Vector, Matrix, Quaternion, Euler, Color):
        return _Value((t.__name__, (x.copy(), x.is_frozen)))
    if t is tuple:
        if all(y is None or type(y) in _PLAIN for y in x):
            return x                            # plain values: kept as they are
        kind = _ELEM_KIND.get(type(x[0])) if x else None
        if kind and all(type(y) is kind[1] for y in x):
            return _Value(("etuple", (kind[0], tuple(y.index for y in x))))
        return _Value(("tuple", tuple(_encode(y, args, seen) for y in x)))
    if t is frozenset:
        return _Value(("frozenset", frozenset(_encode(y, args, seen) for y in x)))
    for i, a in enumerate(args):
        if x is a:
            return _Elem(("arg", i))
    if id(x) in seen:
        return seen[id(x)][1]
    if t in (list, set) and x:
        kind = _ELEM_KIND.get(type(next(iter(x))))
        if kind and all(type(y) is kind[1] for y in x):
            # elements of one kind (the most common case): their indices
            node = _Node("e" + t.__name__, (kind[0], [y.index for y in x]))
            seen[id(x)] = (x, node)
            return node
    if t is list:
        node = _Node("list")
        seen[id(x)] = (x, node)
        node.data = [_encode(y, args, seen) for y in x]
    elif t is set:
        node = _Node("set")
        seen[id(x)] = (x, node)
        node.data = [_encode(y, args, seen) for y in x]
    elif t is dict and x and _plain_keys(x) and _ELEM_KIND.get(type(next(iter(x.values())))) and \
            all(type(v) is type(next(iter(x.values()))) for v in x.values()):
        # plain keys, elements of one kind (a grid's vertices by (i, j))
        node = _Node("edict", (_ELEM_KIND[type(next(iter(x.values())))][0], list(x.keys()),
                               [v.index for v in x.values()]))
        seen[id(x)] = (x, node)
    elif t is dict and x and _ELEM_KIND.get(type(next(iter(x)))) and \
            all(type(k) is type(next(iter(x))) for k in x) and _plain_keys(x.values()):
        # elements of one kind to plain values (a grid face's corners: vertex -> (i, j))
        node = _Node("kdict", (_ELEM_KIND[type(next(iter(x)))][0], [k.index for k in x], list(x.values())))
        seen[id(x)] = (x, node)
    elif t is dict:
        node = _Node("dict")
        seen[id(x)] = (x, node)
        node.data = [(_encode(k, args, seen), _encode(v, args, seen)) for k, v in x.items()]
    elif t is np.ndarray:
        if x.dtype == object:
            raise _Unsupported(t)
        node = _Node("ndarray", x.copy())
        seen[id(x)] = (x, node)
    elif t is types.FunctionType and x.__module__.startswith(__package__ + ".") and not x.__kwdefaults__:
        # a closure made by the function (rh, surf_normal...): rebuilt around its encoded cells
        node = _Node("func", cls=x)
        seen[id(x)] = (x, node)
        cells = []
        for cell in x.__closure__ or ():
            try:
                cells.append(_encode(cell.cell_contents, args, seen))
            except ValueError:
                cells.append(_EMPTY)
        node.data = (_encode(x.__defaults__, args, seen), cells)
    elif t.__module__.startswith(__package__ + ".") and hasattr(x, "__dict__") and \
            not hasattr(t, "__slots__") and not callable(x):
        node = _Node("obj", cls=t)
        seen[id(x)] = (x, node)
        node.data = [(k, _encode(v, args, seen)) for k, v in vars(x).items()]
    else:
        raise _Unsupported(t)
    return node


def _decode(x, bm, args, made):
    t = type(x)
    if t is _Elem:
        k = x[0]
        if k == "v":
            return bm.verts[x[1]]
        if k == "f":
            return bm.faces[x[1]]
        if k == "e":
            return bm.edges[x[1]]
        if k == "l":
            return bm.faces[x[1]].loops[x[2]]
        return args[x[1]]
    if t is _Value:
        k, p = x
        if k == "tuple":
            return tuple(_decode(y, bm, args, made) for y in p)
        if k == "frozenset":
            return frozenset(_decode(y, bm, args, made) for y in p)
        if k == "etuple":
            seq = getattr(bm, p[0])
            return tuple([seq[i] for i in p[1]])
        v = p[0].copy()
        if p[1]:
            v.freeze()
        return v
    if t is not _Node:
        return x
    if id(x) in made:
        return made[id(x)]
    if x.kind in ("elist", "eset"):
        seq = getattr(bm, x.data[0])
        out = [seq[i] for i in x.data[1]]
        if x.kind == "eset":
            out = set(out)
        made[id(x)] = out
        return out
    if x.kind == "edict":
        seq = getattr(bm, x.data[0])
        out = {k: seq[i] for k, i in zip(x.data[1], x.data[2])}
        made[id(x)] = out
        return out
    if x.kind == "kdict":
        seq = getattr(bm, x.data[0])
        out = {seq[i]: v for i, v in zip(x.data[1], x.data[2])}
        made[id(x)] = out
        return out
    if x.kind == "list":
        out = []
        made[id(x)] = out
        out.extend(_decode(y, bm, args, made) for y in x.data)
    elif x.kind == "set":
        out = set()
        made[id(x)] = out
        out.update(_decode(y, bm, args, made) for y in x.data)
    elif x.kind == "dict":
        out = {}
        made[id(x)] = out
        for k, v in x.data:
            out[_decode(k, bm, args, made)] = _decode(v, bm, args, made)
    elif x.kind == "ndarray":
        out = x.data.copy()
        made[id(x)] = out
    elif x.kind == "func":
        f = x.cls
        defaults, cells = x.data
        new_cells = tuple(types.CellType() for _ in cells)
        out = types.FunctionType(f.__code__, f.__globals__, f.__name__, None, new_cells or None)
        out.__qualname__ = f.__qualname__
        made[id(x)] = out
        out.__defaults__ = _decode(defaults, bm, args, made)
        for cell, v in zip(new_cells, cells):
            if v is not _EMPTY:
                cell.cell_contents = _decode(v, bm, args, made)
    else:
        out = x.cls.__new__(x.cls)
        made[id(x)] = out
        for k, v in x.data:
            setattr(out, k, _decode(v, bm, args, made))
    return out


def _canon(x):
    """A comparable form of an encoded result (CHECK)."""
    t = type(x)
    if t is _Elem:
        return ("E",) + tuple(x)
    if t is _Value:
        k, p = x
        if k == "tuple":
            return ("T", tuple(_canon(y) for y in p))
        if k == "frozenset":
            return ("FS", tuple(sorted(repr(_canon(y)) for y in p)))
        if k == "etuple":
            return ("T", tuple(("E", p[0][0], i) for i in p[1]))
        return (k, repr(p[0]), p[1])
    if t is _Node:
        if x.kind == "elist":
            return ("L", tuple(("E", x.data[0][0], i) for i in x.data[1]))
        if x.kind == "eset":
            return ("S", tuple(sorted(repr(("E", x.data[0][0], i)) for i in x.data[1])))
        if x.kind == "kdict":
            return ("D", tuple((("E", x.data[0][0], i), _canon(v)) for i, v in zip(x.data[1], x.data[2])))
        if x.kind == "edict":
            return ("D", tuple((_canon(k), ("E", x.data[0][0], i)) for k, i in zip(x.data[1], x.data[2])))
        if x.kind == "list":
            return ("L", tuple(_canon(y) for y in x.data))
        if x.kind == "set":
            return ("S", tuple(sorted(repr(_canon(y)) for y in x.data)))
        if x.kind == "dict":
            return ("D", tuple((_canon(k), _canon(v)) for k, v in x.data))
        if x.kind == "ndarray":
            return ("A", x.data.shape, x.data.tobytes())
        if x.kind == "func":
            return ("FN", x.cls.__qualname__, _canon(x.data[0]), tuple(
                "empty" if v is _EMPTY else _canon(v) for v in x.data[1]))
        return ("O", x.cls.__name__, tuple((k, _canon(v)) for k, v in x.data))
    if t is float:
        return ("F", struct.pack("d", x))
    if t is tuple:
        return ("PT", tuple(_canon(y) for y in x))
    return x


# ---------------------------------------------------------------- the mesh state

def _bm_of(m, args):
    """The marked edit mesh the arguments belong to, or None."""
    marked = [bm for bm, tok in m.tokens.values() if tok is not None]
    if not marked:
        return None
    elem = None
    for a in args:
        if isinstance(a, bmesh.types.BMesh):
            return a if any(a is bm for bm in marked) else None
        if isinstance(a, (list, tuple, set, frozenset)) and a:
            elem = next(iter(a))
            break
    if not isinstance(elem, bmesh.types.BMFace):
        return None
    for bm in marked:
        if elem in bm.faces:
            return bm
    return None


def _arg_key(a, bm):
    t = type(a)
    if isinstance(a, bmesh.types.BMesh):
        return ("bm",)
    if a is None or t in (bool, int, float, str):
        return a
    if t in (list, tuple):
        if not all(type(f) is bmesh.types.BMFace for f in a):
            raise _Unsupported(t)
        return (t.__name__, tuple(f.index for f in a))
    if t in (set, frozenset):
        if not all(type(f) is bmesh.types.BMFace for f in a):
            raise _Unsupported(t)
        return ("set", tuple(sorted(f.index for f in a)))
    raise _Unsupported(t)


def _state(bm, token, args):
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    bm.faces.ensure_lookup_table()
    for a in args:
        if isinstance(a, (list, tuple, set, frozenset)):
            for f in a:
                if type(f) is bmesh.types.BMFace and (not f.is_valid or f.index >= len(bm.faces) or
                                                      bm.faces[f.index] is not f):
                    raise _Unsupported("faces of another mesh")
    act = bm.faces.active
    sel_f = tuple(f.index for f in bm.faces if f.select)
    sel_v = tuple(v.index for v in bm.verts if v.select)
    if len(bm.verts) <= LARGE:
        co = array("d", [c for v in bm.verts for c in v.co] + [c for f in bm.faces for c in f.normal]).tobytes()
        topo = array("q", [i for f in bm.faces
                           for i in (-1 - f.material_index - 32768 * f.smooth, *[v.index for v in f.verts])]).tobytes()
    else:
        faces = {bm.faces[i] for i in sel_f}
        for a in args:
            if isinstance(a, (list, tuple, set, frozenset)):
                faces.update(f for f in a if type(f) is bmesh.types.BMFace)
        near = {g for f in faces for v in f.verts for g in v.link_faces}
        near = sorted(near, key=lambda f: f.index)
        verts = sorted({v for f in near for v in f.verts}, key=lambda v: v.index)
        co = array("d", [c for v in verts for c in (v.index, *v.co)] +
                   [c for f in near for c in f.normal]).tobytes()
        topo = array("q", [i for f in near for i in (-1 - f.material_index - 32768 * f.smooth, f.index,
                                                     *[v.index for v in f.verts])]).tobytes()
    return (token, len(bm.verts), len(bm.edges), len(bm.faces),
            act.index if act is not None and act.is_valid else -1, sel_f, sel_v, co, topo)


# ---------------------------------------------------------------- what is read all over a mesh

READINGS = 4            # meshes kept at most: the original, the snapshots after S
_FIELDS = {"FLOAT": ("value", 1, np.float32), "INT": ("value", 1, np.int32), "INT8": ("value", 1, np.int8),
           "BOOLEAN": ("value", 1, bool), "FLOAT_VECTOR": ("vector", 3, np.float32),
           "FLOAT2": ("vector", 2, np.float32), "FLOAT_COLOR": ("color", 4, np.float32),
           "BYTE_COLOR": ("color", 4, np.float32), "INT16_2D": ("value", 2, np.int16),
           "INT32_2D": ("value", 2, np.int32), "QUATERNION": ("value", 4, np.float32),
           "FLOAT4X4": ("value", 16, np.float32)}


def content(bm, me):
    """A print of everything in a mesh: positions, faces, selection, UVs, normals, marks, weights and
    other layers. me: bm written as a mesh. None: it holds something that can't be read here."""
    out = hashlib.blake2b(digest_size=16)

    def add(seq, field, size, dtype):
        a = np.empty(size * len(seq), dtype)
        if len(a):
            seq.foreach_get(field, a)
        out.update(a.tobytes())
    add(me.vertices, "co", 3, np.float32)
    add(me.edges, "vertices", 2, np.int32)
    add(me.loops, "vertex_index", 1, np.int32)
    add(me.loops, "edge_index", 1, np.int32)
    add(me.polygons, "loop_start", 1, np.int32)
    for seq in (me.vertices, me.edges, me.polygons):
        add(seq, "select", 1, bool)
    for a in me.attributes:
        if a.data_type not in _FIELDS:
            return None
        out.update(repr((a.name, a.data_type, a.domain, len(a.data))).encode())
        add(a.data, *_FIELDS[a.data_type])
    if me.has_custom_normals and "custom_normal" not in me.attributes:
        add(me.corner_normals, "vector", 3, np.float32)         # (no attribute before Blender 5)
    out.update(array("f", [c for f in bm.faces for c in f.normal]).tobytes())
    lay = bm.verts.layers.deform.active
    if lay is not None:
        out.update(repr([v[lay].items() for v in bm.verts]).encode())
    return out.digest()


def reading(op, key, make, again, same):
    """What `make()` read on the mesh whose content is `key`, for every attempt and every step that
    starts from that very mesh; `again(kept)` fits it to the BMesh of this attempt. The content is the only
    key: after an edit nobody told about (undo, another object, another run) it is read again."""
    m = getattr(op, "_memo", None)
    kept = m.readings if m is not None else getattr(op, "_readings", None)
    if kept is None:
        kept = op._readings = {}
    if key is None:
        return make()
    if key in kept:
        kept[key] = x = kept.pop(key)       # the most recently used last
        if CHECK:
            fresh = make()
            _STATS["hit"] += 1
            if not same(x, fresh):
                _STATS["mismatch"] += 1
                print("MEMO MISMATCH reading")
                return fresh
        return again(x)
    kept[key] = x = make()
    while len(kept) > READINGS:
        del kept[next(iter(kept))]
    return x


def of_faces(name, sel, normals, uv, make):
    """What `make()` reads on the faces `sel` and nothing else than their positions, `normals`
    {(face index, vertex index): normal} and UVs, in plain values and face indices. Kept while the modal
    runs, for the attempts and steps that meet the same faces again. Never change it in place."""
    m = _ACTIVE
    if m is None:
        return make()
    corners = [(f.index, l) for f in sel for l in f.loops]
    out = hashlib.blake2b(digest_size=16)
    out.update(array("q", [i for f in sel for i in (f.index, len(f.verts))] +
                     [l.vert.index for _, l in corners]).tobytes())
    out.update(array("d", [c for i, l in corners for c in (*l.vert.co, *normals[i, l.vert.index], *l[uv].uv)]).tobytes())
    key = (name, out.digest())
    if key in m.faces:
        _STATS["hit"] += 1
        m.faces[key] = x = m.faces.pop(key)     # the most recently used last
        if CHECK:
            fresh = make()
            if repr(fresh) != repr(x):
                _STATS["mismatch"] += 1
                print("MEMO MISMATCH", name)
                return fresh
        return x
    _STATS["miss"] += 1
    m.faces[key] = x = make()
    while len(m.faces) > KEEP:
        del m.faces[next(iter(m.faces))]
    return x


# ---------------------------------------------------------------- the decorator

def _size(a):
    """The faces an argument gives to read."""
    if isinstance(a, bmesh.types.BMesh):
        return sum(f.select for f in a.faces)
    return len(a) if isinstance(a, (list, tuple, set, frozenset)) else 0


def cached(fn):
    """Keep fn's result while the modal runs (see the module's notes). fn must only read the mesh."""
    name = fn.__module__ + "." + fn.__qualname__

    def wrapped(*args, **kw):
        m = _ACTIVE
        if m is None or m.busy:
            return fn(*args, **kw)
        # quick on the few faces of one piece says nothing of the whole selection
        size = max((_size(a) for a in args), default=0)
        if size <= m.cheap.get(name, -1):
            return fn(*args, **kw)
        t0 = time.perf_counter()
        try:
            bm = _bm_of(m, args)
            if bm is None:
                raise _Unsupported("no marked mesh")
            token = m.tokens[id(bm)][1]
            key = (name, _state(bm, token, args), tuple(_arg_key(a, bm) for a in args),
                   tuple(sorted((k, _arg_key(v, bm)) for k, v in kw.items())))
        except _Unsupported:
            _STATS["skip"] += 1
            return fn(*args, **kw)
        enc = m.store.pop(key, _NONE)
        if enc is not _NONE:
            _STATS["hit"] += 1
            m.store[key] = enc                     # the most recently used last
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            out = _decode(enc, bm, args, {})
            if CHECK:
                m.busy = True
                try:
                    fresh = fn(*args, **kw)
                finally:
                    m.busy = False
                if _canon(_encode(fresh, args, {})) != _canon(enc):
                    _STATS["mismatch"] += 1
                    print("MEMO MISMATCH", name)
                    return fresh
            return out
        _STATS["miss"] += 1
        t1 = time.perf_counter()
        m.busy = True
        try:
            out = fn(*args, **kw)
        finally:
            m.busy = False
        if time.perf_counter() - t1 < 2.0 * (t1 - t0):
            m.cheap[name] = max(size, m.cheap.get(name, -1))     # not worth the lookup: computed from now on
        try:
            m.store[key] = _encode(out, args, {})
        except _Unsupported:
            _STATS["unsupported"] += 1
        while len(m.store) > KEEP:
            del m.store[next(iter(m.store))]        # the least recently used first
        return out

    wrapped.__name__, wrapped.__qualname__, wrapped.__doc__ = fn.__name__, fn.__qualname__, fn.__doc__
    wrapped.__wrapped__ = fn
    return wrapped


def using(forget_after=False):
    """Method decorator: the method runs `with use(self)`; forget_after: the mesh may have changed
    once it returns (a run), so no state is known until the next mark."""
    def deco(fn):
        def wrapped(self, *a, **k):
            try:
                with use(self):
                    return fn(self, *a, **k)
            finally:
                if forget_after:
                    forget(self)
        wrapped.__name__, wrapped.__qualname__, wrapped.__doc__ = fn.__name__, fn.__qualname__, fn.__doc__
        wrapped.__wrapped__ = fn
        return wrapped
    return deco
