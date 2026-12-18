"""Frontend-evaluated expressions.

An :class:`Expr` is a small, symbolic computation built in Python and evaluated
in the browser, every frame, without any round trip to the kernel. Expressions
are used as uniform values (or any numeric argument) inside a frame program
(see :meth:`ipyglcanvas.WebGLCanvas.frame`)::

    from ipyglcanvas.expr import time, sin, mat4

    angle = time * 0.5
    model = mat4.rotate_y(angle) @ mat4.scale(1 + 0.2 * sin(time * 3))

Values are scalars, vectors (2, 3 or 4 components) or square matrices
(3x3 or 4x4, stored column-major like WebGL expects). Arithmetic operators are
element-wise with scalar broadcasting; ``@`` is the matrix product.

Built-in inputs (all evaluated in the browser):

* ``time``: seconds of playing time (pauses when ``canvas.playing`` is False)
* ``dt``: seconds since the previous frame
* ``frame``: frame counter
* ``width``, ``height``, ``aspect``: drawing buffer size
* ``mouse``: mouse position in drawing-buffer pixels, origin at bottom-left
  (like ``gl_FragCoord``)
* ``pmouse``: ``mouse`` at the previous frame (to draw continuous strokes)
* ``mouse_down``: 1.0 while a mouse button is pressed over the canvas, else 0.0
* ``var(name)``: a variable you update from Python (``canvas.variables``) or
  link to another widget (``canvas.link_variable``)
"""

import math
import numbers

import numpy as np


def _encode(value):
    """Encode a Python value into the JSON expression tree."""
    if isinstance(value, Expr):
        return value._tree
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, numbers.Number):
        return float(value)
    if isinstance(value, np.ndarray) or isinstance(value, (list, tuple)):
        if isinstance(value, (list, tuple)) and any(
            isinstance(v, Expr) for v in value
        ):
            return ["vec"] + [_encode(v) for v in value]
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 2:
            if arr.shape[0] != arr.shape[1] or arr.shape[0] not in (2, 3, 4):
                raise ValueError(f"Unsupported matrix shape {arr.shape}")
            # numpy matrices are row-major math matrices, store column-major
            arr = arr.T
        return ["c", [float(v) for v in arr.ravel()]]
    raise TypeError(f"Cannot use {value!r} in an expression")


def _wrap(value):
    return value if isinstance(value, Expr) else Expr(_encode(value))


class Expr:
    """A symbolic value evaluated in the browser."""

    # Make numpy defer to our reflected operators (e.g. ``ndarray @ Expr``)
    __array_ufunc__ = None

    def __init__(self, tree):
        self._tree = tree

    def to_json(self):
        return self._tree

    def __repr__(self):
        return f"Expr({self._tree!r})"

    def __bool__(self):
        raise TypeError(
            "An Expr is evaluated in the browser and has no truth value in Python, "
            "use ipyglcanvas.expr.select(cond, a, b) instead"
        )

    # arithmetic
    def __add__(self, o):
        return Expr(["add", self._tree, _encode(o)])

    def __radd__(self, o):
        return Expr(["add", _encode(o), self._tree])

    def __sub__(self, o):
        return Expr(["sub", self._tree, _encode(o)])

    def __rsub__(self, o):
        return Expr(["sub", _encode(o), self._tree])

    def __mul__(self, o):
        return Expr(["mul", self._tree, _encode(o)])

    def __rmul__(self, o):
        return Expr(["mul", _encode(o), self._tree])

    def __truediv__(self, o):
        return Expr(["div", self._tree, _encode(o)])

    def __rtruediv__(self, o):
        return Expr(["div", _encode(o), self._tree])

    def __mod__(self, o):
        return Expr(["mod", self._tree, _encode(o)])

    def __rmod__(self, o):
        return Expr(["mod", _encode(o), self._tree])

    def __pow__(self, o):
        return Expr(["pow", self._tree, _encode(o)])

    def __rpow__(self, o):
        return Expr(["pow", _encode(o), self._tree])

    def __matmul__(self, o):
        return Expr(["matmul", self._tree, _encode(o)])

    def __rmatmul__(self, o):
        return Expr(["matmul", _encode(o), self._tree])

    def __neg__(self):
        return Expr(["neg", self._tree])

    def __pos__(self):
        return self

    def __abs__(self):
        return Expr(["abs", self._tree])

    # comparisons return 1.0 / 0.0
    def __lt__(self, o):
        return Expr(["lt", self._tree, _encode(o)])

    def __le__(self, o):
        return Expr(["le", self._tree, _encode(o)])

    def __gt__(self, o):
        return Expr(["lt", _encode(o), self._tree])

    def __ge__(self, o):
        return Expr(["le", _encode(o), self._tree])

    # component access
    def __getitem__(self, index):
        if isinstance(index, slice):
            return Expr(["slice", self._tree, index.start, index.stop, index.step or 1])
        return Expr(["idx", self._tree, int(index)])

    def __getattr__(self, name):
        # swizzles: v.x, v.xy, v.zyx, c.rgb ...
        if name.startswith("_") or not name or len(name) > 4:
            raise AttributeError(name)
        for alphabet in ("xyzw", "rgba", "stpq"):
            if all(ch in alphabet for ch in name):
                idx = [alphabet.index(ch) for ch in name]
                if len(idx) == 1:
                    return Expr(["idx", self._tree, idx[0]])
                return Expr(["swz", self._tree, idx])
        raise AttributeError(name)

    __hash__ = object.__hash__


def _fn(name, *args):
    return Expr([name] + [_encode(a) for a in args])


# ---------------------------------------------------------------- inputs
time = Expr(["time"])
dt = Expr(["dt"])
frame = Expr(["frame"])
width = Expr(["width"])
height = Expr(["height"])
aspect = Expr(["aspect"])
mouse = Expr(["mouse"])
pmouse = Expr(["pmouse"])
mouse_down = Expr(["mouse_down"])
pi = math.pi


def var(name, default=0.0):
    """A value controlled from Python via ``canvas.variables[name]``.

    ``default`` is used while the variable is not defined.
    """
    return Expr(["var", str(name), _encode(default)])


def const(value):
    """Wrap a constant value (number, vector or matrix) as an expression."""
    return _wrap(value)


# ---------------------------------------------------------------- math
def sin(x):
    return _fn("sin", x)


def cos(x):
    return _fn("cos", x)


def tan(x):
    return _fn("tan", x)


def asin(x):
    return _fn("asin", x)


def acos(x):
    return _fn("acos", x)


def atan(x):
    return _fn("atan", x)


def atan2(y, x):
    return _fn("atan2", y, x)


def sqrt(x):
    return _fn("sqrt", x)


def exp(x):
    return _fn("exp", x)


def log(x):
    return _fn("log", x)


def floor(x):
    return _fn("floor", x)


def ceil(x):
    return _fn("ceil", x)


def round(x):  # noqa: A001
    return _fn("round", x)


def fract(x):
    return _fn("fract", x)


def sign(x):
    return _fn("sign", x)


def minimum(a, b):
    return _fn("min", a, b)


def maximum(a, b):
    return _fn("max", a, b)


def clamp(x, lo, hi):
    return _fn("clamp", x, lo, hi)


def mix(a, b, t):
    """Linear interpolation ``a * (1 - t) + b * t``."""
    return _fn("mix", a, b, t)


def step(edge, x):
    return _fn("step", edge, x)


def smoothstep(e0, e1, x):
    return _fn("smoothstep", e0, e1, x)


def select(cond, a, b):
    """``a`` where ``cond > 0`` else ``b``."""
    return _fn("select", cond, a, b)


def length(v):
    return _fn("length", v)


def normalize(v):
    return _fn("normalize", v)


def dot(a, b):
    return _fn("dot", a, b)


def cross(a, b):
    return _fn("cross", a, b)


def radians(deg):
    return _wrap(deg) * (math.pi / 180.0)


# ---------------------------------------------------------------- vectors
def vec(*components):
    """Concatenate scalars and vectors into a vector."""
    return Expr(["vec"] + [_encode(c) for c in components])


vec2 = vec3 = vec4 = vec


def hsv(h, s=1.0, v=1.0):
    """An RGB vec3 from hue (0-1, wraps), saturation and value."""
    return _fn("hsv", h, s, v)


# ---------------------------------------------------------------- animation
def keyframes(times, values, t=None, loop=False, interpolation="linear"):
    """Interpolate between keyframes, evaluated in the browser.

    Parameters
    ----------
    times : sequence of float
        Increasing key times (seconds).
    values : sequence
        One value per key (scalars, vectors or matrices of the same size).
    t : Expr, optional
        The input, ``time`` by default.
    loop : bool
        Wrap ``t`` around the last key time.
    interpolation : {"linear", "step", "smooth"}
    """
    if len(times) != len(values) or len(times) == 0:
        raise ValueError("times and values must be non-empty and of equal length")
    modes = {"linear": 0, "step": 1, "smooth": 2}
    return Expr(
        [
            "kf",
            _encode(time if t is None else t),
            [float(x) for x in times],
            [_encode(v) for v in values],
            modes[interpolation],
            bool(loop),
        ]
    )


def oscillate(lo=0.0, hi=1.0, period=1.0, t=None):
    """A sine wave between ``lo`` and ``hi`` with the given period (seconds)."""
    t = time if t is None else t
    return mix(lo, hi, 0.5 - 0.5 * cos(_wrap(t) * (2 * math.pi / period)))


# ---------------------------------------------------------------- matrices
class mat4:
    """4x4 matrix builders (column-major, like gl-matrix / WebGL)."""

    @staticmethod
    def identity():
        return Expr(["mat4_identity"])

    @staticmethod
    def perspective(fovy, aspect_ratio=None, near=0.1, far=100.0):
        """Perspective projection, ``fovy`` in radians."""
        return _fn(
            "perspective",
            fovy,
            aspect if aspect_ratio is None else aspect_ratio,
            near,
            far,
        )

    @staticmethod
    def ortho(left, right, bottom, top, near=-1.0, far=1.0):
        return _fn("ortho", left, right, bottom, top, near, far)

    @staticmethod
    def look_at(eye, target=(0, 0, 0), up=(0, 1, 0)):
        return _fn("look_at", eye, target, up)

    @staticmethod
    def translate(x, y=None, z=None):
        v = x if y is None else vec(x, y, 0.0 if z is None else z)
        return _fn("translate", v)

    @staticmethod
    def scale(x, y=None, z=None):
        if y is None:
            v = _wrap(x)
            return _fn("scale", v)
        return _fn("scale", vec(x, y, 1.0 if z is None else z))

    @staticmethod
    def rotate(angle, axis):
        """Rotation of ``angle`` radians around ``axis`` (vec3)."""
        return _fn("rotate", angle, axis)

    @staticmethod
    def rotate_x(angle):
        return _fn("rotate", angle, [1.0, 0.0, 0.0])

    @staticmethod
    def rotate_y(angle):
        return _fn("rotate", angle, [0.0, 1.0, 0.0])

    @staticmethod
    def rotate_z(angle):
        return _fn("rotate", angle, [0.0, 0.0, 1.0])

    @staticmethod
    def inverse(m):
        return _fn("inverse", m)

    @staticmethod
    def transpose(m):
        return _fn("transpose", m)

    @staticmethod
    def normal_matrix(m):
        """The 3x3 inverse-transpose of the upper-left part of ``m``."""
        return _fn("normal_matrix", m)


__all__ = [
    "Expr",
    "time",
    "dt",
    "frame",
    "width",
    "height",
    "aspect",
    "mouse",
    "pmouse",
    "mouse_down",
    "pi",
    "var",
    "const",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atan2",
    "sqrt",
    "exp",
    "log",
    "floor",
    "ceil",
    "round",
    "fract",
    "sign",
    "minimum",
    "maximum",
    "clamp",
    "mix",
    "step",
    "smoothstep",
    "select",
    "length",
    "normalize",
    "dot",
    "cross",
    "radians",
    "vec",
    "vec2",
    "vec3",
    "vec4",
    "hsv",
    "keyframes",
    "oscillate",
    "mat4",
]
