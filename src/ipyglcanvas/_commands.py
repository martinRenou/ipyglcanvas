"""Command encoding and the replayable command log."""

import numbers

import numpy as np

from .expr import Expr, _encode as _encode_expr

# numpy dtypes WebGL cannot use as-is
_DTYPE_FIX = {
    np.dtype("float64"): np.float32,
    np.dtype("float16"): np.uint16,  # HALF_FLOAT data is passed as raw uint16
    np.dtype("int64"): np.int32,
    np.dtype("uint64"): np.uint32,
    np.dtype("bool"): np.uint8,
}

_JS_DTYPES = {
    "float32",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
}


def to_js_array(arr):
    """Convert to a contiguous numpy array with a JS-compatible dtype."""
    arr = np.asarray(arr)
    if arr.dtype == np.float16:
        arr = arr.view(np.uint16)
    fix = _DTYPE_FIX.get(arr.dtype)
    if fix is not None:
        arr = arr.astype(fix)
    if arr.dtype.name not in _JS_DTYPES:
        raise TypeError(f"Unsupported dtype {arr.dtype}")
    return np.ascontiguousarray(arr)


class GLRef:
    """Base class of objects encoded as references (resources, locations)."""

    def _encode(self):
        raise NotImplementedError


def encode_arg(arg, buffers):
    """Encode one command argument, appending binary data to ``buffers``."""
    if arg is None or isinstance(arg, (bool, str)):
        return arg
    if isinstance(arg, GLRef):
        return arg._encode()
    if isinstance(arg, Expr):
        return {"$e": arg.to_json()}
    if isinstance(arg, np.ndarray):
        if arg.ndim == 0:
            return arg.item()
        arr = to_js_array(arg)
        buffers.append(memoryview(arr).cast("B"))
        return {"$b": len(buffers) - 1, "t": arr.dtype.name}
    if isinstance(arg, (bytes, bytearray, memoryview)):
        buffers.append(memoryview(arg).cast("B"))
        return {"$b": len(buffers) - 1, "t": "uint8"}
    if isinstance(arg, numbers.Integral):
        return int(arg)
    if isinstance(arg, numbers.Real):
        return float(arg)
    if isinstance(arg, (list, tuple)):
        if any(isinstance(a, Expr) for a in arg):
            return {"$e": ["vec"] + [_encode_expr(a) for a in arg]}
        return [encode_arg(a, buffers) for a in arg]
    if isinstance(arg, dict):
        return {"$d": {k: encode_arg(v, buffers) for k, v in arg.items()}}
    raise TypeError(f"Cannot encode argument {arg!r}")


# kinds of log entries
KEEP = 0  # always replayed
SLOT = 1  # binding / pipeline state, can be superseded by a later one
UPLOAD = 2  # data upload, superseded by a later full upload of the same thing
SCREEN = 3  # draw to the default framebuffer, wiped by a later full clear


class Command:
    __slots__ = ("cmd", "buffers", "kind", "key", "uses", "epoch", "dead")

    def __init__(self, op, args, kind=KEEP, key=None, uses=()):
        buffers = []
        self.cmd = [op] + [encode_arg(a, buffers) for a in args]
        self.buffers = buffers
        self.kind = kind
        self.key = key
        self.uses = uses
        self.epoch = 0
        self.dead = False

    def nbytes(self):
        return sum(b.nbytes for b in self.buffers)


def pack(commands, buffers=None):
    """Pack commands into a message part: ``{"cmds", "bo"}`` + buffers."""
    if buffers is None:
        buffers = []
    cmds = []
    offsets = []
    for c in commands:
        cmds.append(c.cmd)
        offsets.append(len(buffers))
        buffers.extend(c.buffers)
    return {"cmds": cmds, "bo": offsets}, buffers


class CommandLog:
    """Replayable history of the GL commands sent to the frontend.

    Every view of a canvas has its own WebGL context, and views can be created
    at any time (new output area, page reload...). New views ask the kernel for
    a replay of this log. The log is kept small with a few rules:

    * a full upload (``buffer_data``, ``tex_image_*``, ``uniform*``) supersedes
      the previous uploads of the same target,
    * a full clear of the default framebuffer supersedes previous draws to it,
    * a binding or state change that is overridden before anything used it is
      dropped (done lazily in :meth:`compact`).

    Uploads are only superseded when no "persistent" draw (into a framebuffer
    object, or with transform feedback) happened in between, as such a draw may
    have consumed the old data.
    """

    def __init__(self):
        self.entries = []
        self._by_key = {}
        self._screen = []
        self.epoch = 0  # incremented by every persistent draw
        self._live_at_compact = 0

    def clear(self):
        self.__init__()

    def add(self, command):
        kind = command.kind
        command.epoch = self.epoch
        if kind == UPLOAD and command.key is not None:
            supersedes = command.key[0] == "full"
            group = command.key[1]
            entries = self._by_key.setdefault(group, [])
            if supersedes:
                for e in entries:
                    if e.epoch == self.epoch:
                        e.dead = True
                entries[:] = [e for e in entries if not e.dead]
            entries.append(command)
        elif kind == SCREEN:
            if command.key == "full_clear":
                for e in self._screen:
                    e.dead = True
                self._screen = []
            self._screen.append(command)
        self.entries.append(command)

        if len(self.entries) > 2 * self._live_at_compact + 2000:
            self.compact()

    def persistent_draw(self):
        self.epoch += 1

    def compact(self):
        """Drop dead entries and superseded bindings."""
        live = [e for e in self.entries if not e.dead]
        next_bind = {}
        use_pos = {}
        last_user = None
        for i in range(len(live) - 1, -1, -1):
            e = live[i]
            if e.kind == SLOT:
                k = e.key
                j = next_bind.get(k)
                if (
                    j is not None
                    and (last_user is None or last_user > j)
                    and (use_pos.get(k) is None or use_pos[k] > j)
                ):
                    e.dead = True
                    continue
                next_bind[k] = i
                for u in e.uses:
                    use_pos[u] = i
            else:
                last_user = i
        self.entries = [e for e in live if not e.dead]
        self._screen = [e for e in self._screen if not e.dead]
        for group, entries in list(self._by_key.items()):
            entries[:] = [e for e in entries if not e.dead]
            if not entries:
                del self._by_key[group]
        self._live_at_compact = len(self.entries)

    def nbytes(self):
        return sum(e.nbytes() for e in self.entries if not e.dead)
