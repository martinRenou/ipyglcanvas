"""The WebGLCanvas widget."""

import asyncio
import contextlib
import logging
import pathlib
import weakref

import anywidget
import numpy as np
from traitlets import Bool, Dict, Enum, Int, List, validate

from . import constants as GL
from ._commands import KEEP, SCREEN, SLOT, UPLOAD, Command, CommandLog, pack, to_js_array
from .expr import Expr
from .expr import mat4 as _mat4
from .resources import (
    AttribLocation,
    Buffer,
    Framebuffer,
    GLObject,
    Program,
    Query,
    Renderbuffer,
    Sampler,
    Shader,
    Texture,
    TransformFeedback,
    UniformBlockIndex,
    UniformLocation,
    VertexArray,
)

log = logging.getLogger("ipyglcanvas")

_STATIC = pathlib.Path(__file__).parent / "static"

_CUBE_FACES = {
    GL.TEXTURE_CUBE_MAP_POSITIVE_X,
    GL.TEXTURE_CUBE_MAP_NEGATIVE_X,
    GL.TEXTURE_CUBE_MAP_POSITIVE_Y,
    GL.TEXTURE_CUBE_MAP_NEGATIVE_Y,
    GL.TEXTURE_CUBE_MAP_POSITIVE_Z,
    GL.TEXTURE_CUBE_MAP_NEGATIVE_Z,
}

# --------------------------------------------------------------------------
# Auto flush: commands are batched until the kernel gets control back (end of
# the cell, or end of a widget / event callback).
_pending_canvases = weakref.WeakSet()
_hook_installed = False
_flush_scheduled = False


def _schedule_flush():
    """Flush pending canvases soon; returns False if we cannot defer."""
    global _flush_scheduled
    if _flush_scheduled:
        return True
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None:

        def run():
            global _flush_scheduled
            _flush_scheduled = False
            _flush_all()

        _flush_scheduled = True
        loop.call_soon(run)
        # the IPython hook also flushes at the end of cells, if the loop is
        # blocked by the cell for a while
        _install_hook()
        return True
    return _install_hook()


def _flush_all(*args, **kwargs):
    for canvas in list(_pending_canvases):
        try:
            canvas.flush()
        except Exception:  # pragma: no cover
            log.exception("ipyglcanvas: failed to flush canvas")


def _install_hook():
    global _hook_installed
    if _hook_installed:
        return True
    try:
        from IPython import get_ipython
    except ImportError:  # pragma: no cover
        return False
    ip = get_ipython()
    if ip is None:
        return False
    ip.events.register("post_execute", _flush_all)
    _hook_installed = True
    return True


def _value_to_json(value):
    """Convert a variable value to something the frontend understands."""
    if isinstance(value, np.ndarray) or isinstance(value, (list, tuple)):
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 0:
            return float(arr)
        if arr.ndim == 2:
            arr = arr.T  # column-major, like WebGL
        return [float(v) for v in arr.ravel()]
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, (int, float, np.number)):
        return float(value)
    raise TypeError(f"Unsupported variable value {value!r}")


# --------------------------------------------------------------------------
# Simple commands, generated as methods.
# name -> (parameters, kind, key function)
_STATE_COMMANDS = {
    "enable": (("cap",), lambda a: ("cap", a[0])),
    "disable": (("cap",), lambda a: ("cap", a[0])),
    "viewport": (("x", "y", "width", "height"), lambda a: ("viewport",)),
    "scissor": (("x", "y", "width", "height"), lambda a: ("scissor",)),
    "clear_color": (("red", "green", "blue", "alpha"), lambda a: ("clear_color",)),
    "clear_depth": (("depth",), lambda a: ("clear_depth",)),
    "clear_stencil": (("s",), lambda a: ("clear_stencil",)),
    "blend_func": (("sfactor", "dfactor"), lambda a: ("blend_func",)),
    "blend_func_separate": (
        ("src_rgb", "dst_rgb", "src_alpha", "dst_alpha"),
        lambda a: ("blend_func",),
    ),
    "blend_equation": (("mode",), lambda a: ("blend_equation",)),
    "blend_equation_separate": (
        ("mode_rgb", "mode_alpha"),
        lambda a: ("blend_equation",),
    ),
    "blend_color": (("red", "green", "blue", "alpha"), lambda a: ("blend_color",)),
    "depth_func": (("func",), lambda a: ("depth_func",)),
    "depth_mask": (("flag",), lambda a: ("depth_mask",)),
    "depth_range": (("z_near", "z_far"), lambda a: ("depth_range",)),
    "color_mask": (("red", "green", "blue", "alpha"), lambda a: ("color_mask",)),
    "cull_face": (("mode",), lambda a: ("cull_face",)),
    "front_face": (("mode",), lambda a: ("front_face",)),
    "line_width": (("width",), lambda a: ("line_width",)),
    "polygon_offset": (("factor", "units"), lambda a: ("polygon_offset",)),
    "stencil_func": (("func", "ref", "mask"), lambda a: ("stencil_func",)),
    "stencil_func_separate": (
        ("face", "func", "ref", "mask"),
        lambda a: ("stencil_func", a[0]),
    ),
    "stencil_op": (("fail", "zfail", "zpass"), lambda a: ("stencil_op",)),
    "stencil_op_separate": (
        ("face", "fail", "zfail", "zpass"),
        lambda a: ("stencil_op", a[0]),
    ),
    "stencil_mask": (("mask",), lambda a: ("stencil_mask",)),
    "stencil_mask_separate": (("face", "mask"), lambda a: ("stencil_mask", a[0])),
    "pixel_storei": (("pname", "param"), lambda a: ("pixel_store", a[0])),
    "hint": (("target", "mode"), lambda a: ("hint", a[0])),
    "sample_coverage": (("value", "invert"), lambda a: ("sample_coverage",)),
}

_KEEP_COMMANDS = {
    "shader_source": ("shader", "source"),
    "compile_shader": ("shader",),
    "attach_shader": ("program", "shader"),
    "detach_shader": ("program", "shader"),
    "link_program": ("program",),
    "validate_program": ("program",),
    "bind_attrib_location": ("program", "index", "name"),
    "transform_feedback_varyings": ("program", "varyings", "buffer_mode"),
    "uniform_block_binding": ("program", "block_index", "binding"),
    "vertex_attrib_pointer": (
        "index",
        "size",
        "type",
        "normalized",
        "stride",
        "offset",
    ),
    "vertex_attrib_i_pointer": ("index", "size", "type", "stride", "offset"),
    "enable_vertex_attrib_array": ("index",),
    "disable_vertex_attrib_array": ("index",),
    "vertex_attrib_divisor": ("index", "divisor"),
    "vertex_attrib1f": ("index", "x"),
    "vertex_attrib2f": ("index", "x", "y"),
    "vertex_attrib3f": ("index", "x", "y", "z"),
    "vertex_attrib4f": ("index", "x", "y", "z", "w"),
    "vertex_attrib4fv": ("index", "values"),
    "tex_parameteri": ("target", "pname", "param"),
    "tex_parameterf": ("target", "pname", "param"),
    "generate_mipmap": ("target",),
    "tex_storage_2d": ("target", "levels", "internalformat", "width", "height"),
    "tex_storage_3d": (
        "target",
        "levels",
        "internalformat",
        "width",
        "height",
        "depth",
    ),
    "framebuffer_texture_2d": ("target", "attachment", "textarget", "texture", "level"),
    "framebuffer_texture_layer": ("target", "attachment", "texture", "level", "layer"),
    "framebuffer_renderbuffer": (
        "target",
        "attachment",
        "renderbuffertarget",
        "renderbuffer",
    ),
    "renderbuffer_storage": ("target", "internalformat", "width", "height"),
    "renderbuffer_storage_multisample": (
        "target",
        "samples",
        "internalformat",
        "width",
        "height",
    ),
    "draw_buffers": ("buffers",),
    "read_buffer": ("src",),
    "invalidate_framebuffer": ("target", "attachments"),
    "sampler_parameteri": ("sampler", "pname", "param"),
    "sampler_parameterf": ("sampler", "pname", "param"),
    "bind_buffer_range": ("target", "index", "buffer", "offset", "size"),
    "copy_buffer_sub_data": (
        "read_target",
        "write_target",
        "read_offset",
        "write_offset",
        "size",
    ),
    "pause_transform_feedback": (),
    "resume_transform_feedback": (),
    "begin_query": ("target", "query"),
    "end_query": ("target",),
    "flush_gl": (),
}

_DELETE_COMMANDS = [
    "delete_buffer",
    "delete_texture",
    "delete_shader",
    "delete_program",
    "delete_vertex_array",
    "delete_framebuffer",
    "delete_renderbuffer",
    "delete_transform_feedback",
    "delete_sampler",
    "delete_query",
]

_UNIFORM_COMMANDS = {}
for _t in ("f", "i", "ui"):
    for _n, _names in ((1, "x"), (2, "xy"), (3, "xyz"), (4, "xyzw")):
        _UNIFORM_COMMANDS[f"uniform{_n}{_t}"] = ("location",) + tuple(_names)
        _UNIFORM_COMMANDS[f"uniform{_n}{_t}v"] = ("location", "value")
for _m in ("2", "3", "4", "2x3", "2x4", "3x2", "3x4", "4x2", "4x3"):
    _UNIFORM_COMMANDS[f"uniform_matrix{_m}fv"] = ("location", "transpose", "value")

_DRAW_COMMANDS = {
    "draw_arrays": ("mode", "first", "count"),
    "draw_elements": ("mode", "count", "type", "offset"),
    "draw_arrays_instanced": ("mode", "first", "count", "instance_count"),
    "draw_elements_instanced": ("mode", "count", "type", "offset", "instance_count"),
    "draw_range_elements": ("mode", "start", "end", "count", "type", "offset"),
    "clear_bufferfv": ("buffer", "drawbuffer", "values"),
    "clear_bufferiv": ("buffer", "drawbuffer", "values"),
    "clear_bufferuiv": ("buffer", "drawbuffer", "values"),
    "clear_bufferfi": ("buffer", "drawbuffer", "depth", "stencil"),
    "blit_framebuffer": (
        "src_x0",
        "src_y0",
        "src_x1",
        "src_y1",
        "dst_x0",
        "dst_y0",
        "dst_x1",
        "dst_y1",
        "mask",
        "filter",
    ),
    "copy_tex_image_2d": (
        "target",
        "level",
        "internalformat",
        "x",
        "y",
        "width",
        "height",
        "border",
    ),
    "copy_tex_sub_image_2d": (
        "target",
        "level",
        "xoffset",
        "yoffset",
        "x",
        "y",
        "width",
        "height",
    ),
}


def _make_method(name, params, emit):
    def method(self, *args):
        if len(args) != len(params):
            raise TypeError(
                f"{name}() takes {len(params)} arguments "
                f"({', '.join(params)}), got {len(args)}"
            )
        emit(self, name, args)

    camel = name.split("_")
    camel = camel[0] + "".join(p[:1].upper() + p[1:] for p in camel[1:])
    method.__name__ = name
    method.__qualname__ = f"WebGLCanvas.{name}"
    method.__doc__ = (
        f"{name}({', '.join(params)})\n\n"
        f"Mirror of ``gl.{camel}``, see "
        f"https://developer.mozilla.org/docs/Web/API/WebGL2RenderingContext"
    )
    return method


class OrbitCamera:
    """Handle on the canvas' frontend orbit camera.

    The camera is fully driven in the browser: drag to rotate, right-drag (or
    shift-drag) to pan, wheel to zoom. Use its expressions as uniform values in
    a frame program.
    """

    def __init__(self, canvas):
        self.canvas = canvas
        #: 4x4 view matrix
        self.view = Expr(["orbit", "view"])
        #: camera position (vec3)
        self.eye = Expr(["orbit", "eye"])
        #: point the camera looks at (vec3)
        self.target = Expr(["orbit", "target"])

    def projection(self, fov=0.8, near=0.1, far=1000.0):
        """A perspective projection matching the canvas aspect ratio."""
        return _mat4.perspective(fov, None, near, far)

    def view_projection(self, fov=0.8, near=0.1, far=1000.0):
        return self.projection(fov, near, far) @ self.view

    def reset(self):
        self.canvas.send({"type": "camera_reset"})


class WebGLCanvas(anywidget.AnyWidget):
    """A widget exposing the WebGL2 API of the browser.

    Calls are recorded in Python and sent to the browser in batches: at the end
    of each cell execution, when leaving a :meth:`hold` block, or on
    :meth:`flush`. Big data (numpy arrays) is sent as binary buffers.

    Use :meth:`frame` to define a *frame program*: a list of commands run by
    the browser on every animation frame, whose arguments can be
    :class:`~ipyglcanvas.expr.Expr` expressions of time, mouse, camera or
    variables. Animations then run at full speed without involving the kernel.

    All the WebGL2 constants are available as attributes (``canvas.TRIANGLES``).
    """

    _esm = _STATIC / "widget.js"

    width = Int(500).tag(sync=True)
    height = Int(500).tag(sync=True)
    #: animation playing; ``time`` is frozen while paused
    playing = Bool(True).tag(sync=True)
    #: "auto" renders continuously only if the frame program depends on time
    render_mode = Enum(["auto", "continuous", "on_demand"], "auto").tag(sync=True)
    #: values of ``var(name)`` expressions
    variables = Dict().tag(sync=True)
    #: check gl.getError() after every command (slow)
    debug = Bool(False).tag(sync=True)
    #: WebGL context creation attributes (antialias, alpha, depth, stencil...)
    context_attributes = Dict().tag(sync=True)
    #: show an fps counter
    show_fps = Bool(False).tag(sync=True)

    camera = Dict(allow_none=True, default_value=None).tag(sync=True)
    _widget_links = Dict().tag(sync=True)
    _listeners = List().tag(sync=True)

    def __init__(self, width=500, height=500, **kwargs):
        super().__init__(width=width, height=height, **kwargs)
        self._uid = 0
        self._log = CommandLog()
        self._pending = []
        self._frame = None
        self._recording = None
        self._hold = 0
        self._requests = {}
        self._req_id = 0
        self._handlers = {}
        self._error_callbacks = []
        self._view_ready_callbacks = []
        #: errors reported by the browser (shader compilation, GL errors...)
        self.errors = []
        #: last screenshot (PNG bytes)
        self.image = None
        self._reset_tracking()
        self.on_msg(self._on_custom_msg)

    # ------------------------------------------------------------------ core
    def _reset_tracking(self):
        self._st_program = None
        self._st_vao = None
        self._st_buffers = {}
        self._st_vao_elements = {}
        self._st_active = GL.TEXTURE0
        self._st_textures = {}
        self._st_draw_fb = None
        self._st_tf_active = False
        self._st_discard = False
        self._st_scissor = False

    def _next_id(self):
        self._uid += 1
        return self._uid

    def _emit(self, op, args=(), kind=KEEP, key=None, uses=()):
        cmd = Command(op, args, kind, key, uses)
        if self._recording is not None:
            self._recording.append(cmd)
            return cmd
        self._log.add(cmd)
        self._pending.append(cmd)
        if not self._hold and self not in _pending_canvases:
            _pending_canvases.add(self)
            if not _schedule_flush():
                self.flush()
        return cmd

    def _emit_transient(self, op, args):
        """Send a command without keeping it in the replay log."""
        cmd = Command(op, args)
        self._pending.append(cmd)
        if not self._hold and self not in _pending_canvases:
            _pending_canvases.add(self)
            if not _schedule_flush():
                self.flush()
        return cmd

    def flush(self):
        """Send the pending commands to the browser now."""
        _pending_canvases.discard(self)
        if not self._pending:
            return
        content, buffers = pack(self._pending)
        self._pending = []
        content["type"] = "cmds"
        self.send(content, buffers)

    @contextlib.contextmanager
    def hold(self):
        """Batch all the commands of the block into one message, sent at exit."""
        self._hold += 1
        try:
            yield self
        finally:
            self._hold -= 1
            if not self._hold:
                self.flush()

    def reset(self):
        """Forget everything: delete all objects and the frame program."""
        self._pending = []
        self._log.clear()
        self._frame = None
        self._reset_tracking()
        self.send({"type": "reset"})

    def compact(self):
        """Compact the replay log (done automatically)."""
        self._log.compact()

    # ---------------------------------------------------------- frame program
    @contextlib.contextmanager
    def frame(self):
        """Record the frame program, run by the browser on every frame.

        Example::

            with gl.frame():
                gl.clear(gl.COLOR_BUFFER_BIT)
                gl.use_program(prog)
                gl.uniform("u_time", time)
                gl.bind_vertex_array(vao)
                gl.draw_arrays(gl.TRIANGLES, 0, 3)

        Commands inside the block are not executed immediately. Arguments can
        be :class:`~ipyglcanvas.expr.Expr` and are re-evaluated every frame.
        Bindings changed by the frame program are restored after each frame,
        so it does not interfere with the commands you send afterwards.
        """
        if self._recording is not None:
            raise RuntimeError("Already recording a frame program")
        recording = []
        self._recording = recording
        try:
            yield self
        except BaseException:
            self._recording = None
            raise
        self._recording = None
        self.set_frame(recording)

    def set_frame(self, commands):
        self.flush()
        self._frame = list(commands) if commands else None
        if self._frame is None:
            self.send({"type": "frame", "frame": None})
            return
        content, buffers = pack(self._frame)
        self.send({"type": "frame", "frame": content}, buffers)

    def clear_frame(self):
        """Remove the frame program."""
        self.set_frame(None)

    def play(self):
        self.playing = True

    def pause(self):
        self.playing = False

    def render(self):
        """Ask the browser to run the frame program once (on-demand mode)."""
        self.send({"type": "render"})

    # ------------------------------------------------------------ variables
    @validate("variables")
    def _validate_variables(self, proposal):
        return {str(k): _value_to_json(v) for k, v in proposal["value"].items()}

    def set_variable(self, name, value):
        """Set the value of ``var(name)`` expressions (sent immediately)."""
        self.variables = {**self.variables, name: value}

    def set_variables(self, **values):
        self.variables = {**self.variables, **values}

    def link_variable(self, name, widget, trait="value"):
        """Drive ``var(name)`` from another widget's trait, in the browser.

        The link is made in JavaScript: moving a slider updates the canvas
        without any round trip to the kernel.
        """
        self._widget_links = {
            **self._widget_links,
            name: ["IPY_MODEL_" + widget.model_id, trait],
        }

    def unlink_variable(self, name):
        links = dict(self._widget_links)
        links.pop(name, None)
        self._widget_links = links

    # --------------------------------------------------------------- camera
    def orbit_camera(
        self,
        target=(0.0, 0.0, 0.0),
        distance=5.0,
        azimuth=0.0,
        elevation=0.3,
        min_distance=0.01,
        max_distance=1e6,
    ):
        """Enable the browser-side orbit camera, returns an :class:`OrbitCamera`."""
        self.camera = {
            "type": "orbit",
            "target": [float(v) for v in target],
            "distance": float(distance),
            "azimuth": float(azimuth),
            "elevation": float(elevation),
            "min_distance": float(min_distance),
            "max_distance": float(max_distance),
        }
        return OrbitCamera(self)

    # ---------------------------------------------------------------- events
    def _on(self, event, callback, remove):
        callbacks = self._handlers.setdefault(event, [])
        if remove:
            if callback in callbacks:
                callbacks.remove(callback)
        else:
            callbacks.append(callback)
        listeners = sorted(k for k, v in self._handlers.items() if v)
        if listeners != self._listeners:
            self._listeners = listeners

    def on_mouse_down(self, callback, remove=False):
        """``callback(x, y)`` in CSS pixels from the top-left corner."""
        self._on("mouse_down", callback, remove)

    def on_mouse_up(self, callback, remove=False):
        self._on("mouse_up", callback, remove)

    def on_mouse_move(self, callback, remove=False):
        """Throttled to one event per animation frame."""
        self._on("mouse_move", callback, remove)

    def on_wheel(self, callback, remove=False):
        """``callback(delta)``"""
        self._on("wheel", callback, remove)

    def on_key_down(self, callback, remove=False):
        """``callback(key, shift, ctrl, meta)``, the canvas needs the focus."""
        self._on("key_down", callback, remove)

    def on_key_up(self, callback, remove=False):
        self._on("key_up", callback, remove)

    def on_camera_change(self, callback, remove=False):
        """``callback(camera)`` when the orbit camera moves (at most once per frame).

        ``camera`` is a dict with ``eye``, ``target``, ``distance``,
        ``azimuth``, ``elevation``, and the canvas ``width`` and ``height`` in
        pixels. Called once when a view starts, then on every move.
        """
        self._on("camera_change", callback, remove)

    def on_view_ready(self, callback, remove=False):
        """``callback()`` when a new view has been rebuilt from the replay log.

        Data sent with :meth:`stream_texture` is not part of the replay log: use
        this to send it again to new views (new output area, page reload).
        """
        if remove:
            self._view_ready_callbacks.remove(callback)
        else:
            self._view_ready_callbacks.append(callback)

    def on_error(self, callback, remove=False):
        """``callback(message)`` for errors reported by the browser."""
        if remove:
            self._error_callbacks.remove(callback)
        else:
            self._error_callbacks.append(callback)

    def _on_custom_msg(self, _, content, buffers):
        mtype = content.get("type")
        if mtype == "ready":
            self._replay(content["view"])
            for cb in list(self._view_ready_callbacks):
                cb()
        elif mtype == "event":
            event = content["event"]
            for cb in self._handlers.get(event, []):
                cb(*content.get("args", []))
        elif mtype == "error":
            message = content["message"]
            if message not in self.errors[-20:]:
                self.errors.append(message)
                log.warning("ipyglcanvas: %s", message)
                for cb in self._error_callbacks:
                    cb(message)
        elif mtype == "response":
            req = self._requests.pop(content["req"], None)
            if req is not None:
                req(content, buffers)

    def _replay(self, view):
        self.flush()
        self._log.compact()
        buffers = []
        log_part, buffers = pack(self._log.entries, buffers)
        frame_part = None
        if self._frame is not None:
            frame_part, buffers = pack(self._frame, buffers)
        self.send(
            {"type": "replay", "view": view, "log": log_part, "frame": frame_part},
            buffers,
        )

    # --------------------------------------------------------------- readback
    def _request(self, payload, callback):
        self.flush()
        self._req_id += 1
        self._requests[self._req_id] = callback
        self.send({**payload, "req": self._req_id})

    def screenshot(self, callback=None):
        """Request a PNG screenshot of the canvas.

        The result arrives asynchronously (when the kernel is idle): it is
        stored in ``canvas.image`` and passed to ``callback(png_bytes)``.
        """

        def done(content, buffers):
            self.image = bytes(buffers[0])
            if callback is not None:
                callback(self.image)

        self._request({"type": "screenshot"}, done)

    def read_pixels(self, callback, x=0, y=0, width=None, height=None):
        """Read RGBA pixels of the default framebuffer.

        ``callback`` receives a ``(height, width, 4)`` uint8 array, first row on
        top (unlike ``gl.readPixels``).
        """

        def done(content, buffers):
            arr = np.frombuffer(bytes(buffers[0]), dtype=np.uint8)
            arr = arr.reshape(content["height"], content["width"], 4)[::-1]
            callback(arr)

        self._request(
            {
                "type": "read_pixels",
                "x": x,
                "y": y,
                "width": self.width if width is None else width,
                "height": self.height if height is None else height,
            },
            done,
        )

    # ------------------------------------------------------------ resources
    def _create(self, cls, op, *args):
        obj = cls(self, self._next_id())
        self._emit("create", (op, obj.id) + args)
        return obj

    def create_buffer(self):
        return self._create(Buffer, "buffer")

    def create_texture(self):
        return self._create(Texture, "texture")

    def create_shader(self, type):
        return self._create(Shader, "shader", type)

    def create_program(self):
        return self._create(Program, "program")

    def create_vertex_array(self):
        return self._create(VertexArray, "vertex_array")

    def create_framebuffer(self):
        return self._create(Framebuffer, "framebuffer")

    def create_renderbuffer(self):
        return self._create(Renderbuffer, "renderbuffer")

    def create_transform_feedback(self):
        return self._create(TransformFeedback, "transform_feedback")

    def create_sampler(self):
        return self._create(Sampler, "sampler")

    def create_query(self):
        return self._create(Query, "query")

    def get_uniform_location(self, program, name):
        """Returns a location resolved by name in the browser (no round trip)."""
        return UniformLocation(program, name)

    def get_attrib_location(self, program, name):
        """Returns a location resolved by name in the browser (no round trip)."""
        return AttribLocation(program, name)

    def get_uniform_block_index(self, program, name):
        return UniformBlockIndex(program, name)

    def swap(self, a, b):
        """Swap the browser objects behind two handles (ping-pong rendering).

        Typically used at the end of a frame program, to alternate between two
        buffers / framebuffers / vertex arrays for GPU simulations.
        """
        if type(a) is not type(b):
            raise TypeError("Can only swap objects of the same type")
        if self._recording is None:
            self._log.persistent_draw()
        self._emit("swap", (a, b))

    # ------------------------------------------------------------- bindings
    def _slot(self, op, args, key, uses=()):
        if self._recording is not None:
            return self._emit(op, args)
        return self._emit(op, args, SLOT, key, uses)

    def bind_buffer(self, target, buffer):
        if self._recording is None:
            if target == GL.ELEMENT_ARRAY_BUFFER and self._st_vao is not None:
                # element binding is vertex array state
                self._st_vao_elements[self._st_vao] = _id(buffer)
                return self._emit("bind_buffer", (target, buffer))
            self._st_buffers[target] = _id(buffer)
        self._slot("bind_buffer", (target, buffer), ("buffer", target))

    def bind_buffer_base(self, target, index, buffer):
        if self._recording is None:
            self._st_buffers[target] = _id(buffer)
        self._emit("bind_buffer_base", (target, index, buffer))

    def bind_texture(self, target, texture):
        unit = self._st_active
        if self._recording is None:
            self._st_textures[(unit, target)] = _id(texture)
        self._slot(
            "bind_texture", (target, texture), ("texture", unit, target), (("active",),)
        )

    def active_texture(self, texture):
        if self._recording is None:
            self._st_active = texture
        self._slot("active_texture", (texture,), ("active",))

    def use_program(self, program):
        if self._recording is None:
            self._st_program = _id(program)
        self._slot("use_program", (program,), ("program",))

    def bind_vertex_array(self, vertex_array):
        if self._recording is None:
            self._st_vao = _id(vertex_array)
        self._slot("bind_vertex_array", (vertex_array,), ("vertex_array",))

    def bind_framebuffer(self, target, framebuffer):
        if self._recording is None and target in (
            GL.FRAMEBUFFER,
            GL.DRAW_FRAMEBUFFER,
        ):
            self._st_draw_fb = _id(framebuffer)
        self._slot("bind_framebuffer", (target, framebuffer), ("framebuffer", target))

    def bind_renderbuffer(self, target, renderbuffer):
        self._slot("bind_renderbuffer", (target, renderbuffer), ("renderbuffer",))

    def bind_transform_feedback(self, target, transform_feedback):
        self._slot(
            "bind_transform_feedback",
            (target, transform_feedback),
            ("transform_feedback",),
        )

    def bind_sampler(self, unit, sampler):
        self._slot("bind_sampler", (unit, sampler), ("sampler", unit))

    def begin_transform_feedback(self, primitive_mode):
        if self._recording is None:
            self._st_tf_active = True
        self._emit("begin_transform_feedback", (primitive_mode,))

    def end_transform_feedback(self):
        if self._recording is None:
            self._st_tf_active = False
        self._emit("end_transform_feedback")

    # --------------------------------------------------------------- uploads
    def _buffer_group(self, target):
        if target == GL.ELEMENT_ARRAY_BUFFER and self._st_vao is not None:
            bid = self._st_vao_elements.get(self._st_vao)
        else:
            bid = self._st_buffers.get(target)
        return None if bid is None else ("buffer", bid)

    def _upload(self, op, args, group, full):
        if self._recording is not None or group is None:
            return self._emit(op, args)
        return self._emit(op, args, UPLOAD, ("full" if full else "sub", group))

    def buffer_data(self, target, data, usage):
        """``data`` is a numpy array (or any buffer), or a size in bytes."""
        if isinstance(data, (list, tuple)):
            data = np.asarray(data, dtype=np.float32)
        self._upload("buffer_data", (target, data, usage), self._buffer_group(target), True)

    def buffer_sub_data(self, target, dst_byte_offset, data):
        if isinstance(data, (list, tuple)):
            data = np.asarray(data, dtype=np.float32)
        self._upload(
            "buffer_sub_data",
            (target, dst_byte_offset, data),
            self._buffer_group(target),
            False,
        )

    def _texture_group(self, target, level):
        base = GL.TEXTURE_CUBE_MAP if target in _CUBE_FACES else target
        tid = self._st_textures.get((self._st_active, base))
        return None if tid is None else ("texture", tid, target, level)

    def tex_image_2d(
        self, target, level, internalformat, width, height, border, format, type, data=None
    ):
        self._upload(
            "tex_image_2d",
            (target, level, internalformat, width, height, border, format, type, data),
            self._texture_group(target, level),
            True,
        )

    def tex_sub_image_2d(
        self, target, level, xoffset, yoffset, width, height, format, type, data
    ):
        self._upload(
            "tex_sub_image_2d",
            (target, level, xoffset, yoffset, width, height, format, type, data),
            self._texture_group(target, level),
            False,
        )

    def tex_image_3d(
        self,
        target,
        level,
        internalformat,
        width,
        height,
        depth,
        border,
        format,
        type,
        data=None,
    ):
        self._upload(
            "tex_image_3d",
            (target, level, internalformat, width, height, depth, border, format, type, data),
            self._texture_group(target, level),
            True,
        )

    def tex_sub_image_3d(
        self,
        target,
        level,
        xoffset,
        yoffset,
        zoffset,
        width,
        height,
        depth,
        format,
        type,
        data,
    ):
        self._upload(
            "tex_sub_image_3d",
            (target, level, xoffset, yoffset, zoffset, width, height, depth, format, type, data),
            self._texture_group(target, level),
            False,
        )

    def stream_texture(self, texture, target, data, offset=(0, 0, 0), level=0, format=None, type=None):
        """Update a region of a texture, for data streamed into the GPU.

        Unlike :meth:`tex_sub_image_3d` / :meth:`tex_sub_image_2d`, the update
        is **not kept in the replay log**, so the kernel does not hold on to
        streamed data, and no binding or pixel store state changes. New views
        do not get it: re-send it from an :meth:`on_view_ready` callback.

        ``data`` has shape ``(depth, height, width[, channels])`` for 3D
        targets (``TEXTURE_3D``, ``TEXTURE_2D_ARRAY``), ``(height, width[,
        channels])`` for ``TEXTURE_2D``; ``offset`` is ``(x, y[, z])``.
        ``format`` and ``type`` are inferred from the dtype and the number of
        channels, give them for integer textures (``RED_INTEGER``...).
        """
        data = to_js_array(data)
        three_d = target in (GL.TEXTURE_3D, GL.TEXTURE_2D_ARRAY)
        dims = 3 if three_d else 2
        if data.ndim == dims:
            channels = 1
        elif data.ndim == dims + 1:
            channels = data.shape[-1]
        else:
            raise ValueError(f"data must have {dims} or {dims + 1} dimensions, not {data.ndim}")
        if format is None or type is None:
            auto = _TEXTURE_FORMATS.get((data.dtype.name, channels))
            if auto is None:
                raise ValueError(
                    f"Cannot infer the format of {data.dtype} x {channels}, give format and type"
                )
            format = auto[1] if format is None else format
            type = auto[2] if type is None else type
        if three_d:
            d, h, w = data.shape[:3]
        else:
            (h, w), d = data.shape[:2], 1
        x, y, z = (tuple(offset) + (0, 0, 0))[:3]
        self._emit_transient(
            "stream_texture",
            (target, texture, level, x, y, z, w, h, d, format, type, data),
        )

    def _emit_uniform(self, op, args):
        loc = args[0]
        group = None
        if isinstance(loc, UniformLocation):
            group = ("uniform", loc.program.id, loc.name)
        self._upload(op, args, group, True)

    def uniform(self, name, value):
        """Set a uniform of the current program by name, whatever its type.

        The browser looks up the uniform type (float, vec3, mat4, sampler...)
        and calls the right ``gl.uniform*``. ``value`` can be a number, a
        sequence, a numpy array (2D arrays are matrices in the usual row-major
        math layout) or an :class:`~ipyglcanvas.expr.Expr`.
        """
        if isinstance(value, (list, tuple)) and not any(isinstance(v, Expr) for v in value):
            value = np.asarray(value)
        if isinstance(value, np.ndarray):
            arr = value
            if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
                arr = arr.T
            elif arr.ndim == 3 and arr.shape[1] == arr.shape[2]:
                arr = arr.transpose(0, 2, 1)
            value = np.ascontiguousarray(arr).ravel()
            if value.dtype.kind == "f":
                value = value.astype(np.float32)
        group = None
        if self._st_program is not None:
            group = ("uniform", self._st_program, name)
        self._upload("uniform", (name, value), group, True)

    def uniforms(self, **values):
        """Set several uniforms of the current program by name."""
        for name, value in values.items():
            self.uniform(name, value)

    # ----------------------------------------------------------------- draws
    def _emit_draw(self, op, args, clear_mask=None):
        if self._recording is not None:
            return self._emit(op, args)
        to_screen = (
            self._st_draw_fb is None and not self._st_tf_active and not self._st_discard
        ) and op not in ("copy_tex_image_2d", "copy_tex_sub_image_2d")
        if not to_screen:
            self._log.persistent_draw()
            return self._emit(op, args)
        key = None
        if (
            clear_mask is not None
            and clear_mask & GL.COLOR_BUFFER_BIT
            and not self._st_scissor
        ):
            key = "full_clear"
        return self._emit(op, args, SCREEN, key)

    def clear(self, mask):
        self._emit_draw("clear", (mask,), clear_mask=mask)

    def _emit_state(self, op, args):
        if self._recording is None:
            if op in ("enable", "disable"):
                on = op == "enable"
                if args[0] == GL.SCISSOR_TEST:
                    self._st_scissor = on
                elif args[0] == GL.RASTERIZER_DISCARD:
                    self._st_discard = on
            return self._emit(op, args, SLOT, _STATE_COMMANDS[op][1](args))
        return self._emit(op, args)

    # --------------------------------------------------------------- helpers
    def buffer(self, data, target=GL.ARRAY_BUFFER, usage=GL.STATIC_DRAW):
        """Create a buffer and upload ``data`` (numpy array or size in bytes)."""
        buf = self.create_buffer()
        self.bind_buffer(target, buf)
        if isinstance(data, (list, tuple)):
            data = np.asarray(
                data, dtype=np.uint32 if target == GL.ELEMENT_ARRAY_BUFFER else np.float32
            )
        if isinstance(data, np.ndarray):
            if data.dtype == np.float64:
                data = data.astype(np.float32)
            elif data.dtype == np.int64:
                data = data.astype(np.int32)
            buf.shape = data.shape
            buf.dtype = data.dtype
        self.buffer_data(target, data, usage)
        return buf

    def update_buffer(self, buffer, data, offset=0, target=GL.ARRAY_BUFFER):
        """Replace the content of ``buffer`` (binds it to ``target``)."""
        self.bind_buffer(target, buffer)
        data = np.asarray(data)
        if data.dtype == np.float64:
            data = data.astype(np.float32)
        if offset == 0 and buffer.shape is not None and data.nbytes == np.prod(
            buffer.shape
        ) * np.dtype(buffer.dtype).itemsize:
            self.buffer_sub_data(target, 0, data)
        elif offset == 0:
            buffer.shape = data.shape
            buffer.dtype = data.dtype
            self.buffer_data(target, data, GL.DYNAMIC_DRAW)
        else:
            self.buffer_sub_data(target, offset, data)

    def program(
        self,
        vertex_shader,
        fragment_shader,
        transform_feedback_varyings=None,
        buffer_mode=GL.SEPARATE_ATTRIBS,
    ):
        """Compile and link a program from GLSL sources.

        Compilation errors are displayed on the canvas and reported in
        ``canvas.errors``.
        """
        prog = self.create_program()
        for stype, src in ((GL.VERTEX_SHADER, vertex_shader), (GL.FRAGMENT_SHADER, fragment_shader)):
            shader = self.create_shader(stype)
            self.shader_source(shader, src)
            self.compile_shader(shader)
            self.attach_shader(prog, shader)
        if transform_feedback_varyings:
            self.transform_feedback_varyings(
                prog, list(transform_feedback_varyings), buffer_mode
            )
        self.link_program(prog)
        return prog

    def vertex_array(self, program, attributes, indices=None):
        """Create a vertex array from ``{attribute_name: spec}``.

        ``spec`` is either a :class:`Buffer` (component count and type inferred
        from the uploaded numpy array), a numpy array (a buffer is created), or
        a dict with keys ``buffer``, ``size``, ``type``, ``normalized``,
        ``stride``, ``offset``, ``divisor`` and ``integer``.

        ``indices`` is an optional element buffer or numpy array.
        """
        vao = self.create_vertex_array()
        self.bind_vertex_array(vao)
        count = None
        for name, spec in attributes.items():
            if not isinstance(spec, dict):
                spec = {"buffer": spec}
            buf = spec["buffer"]
            if not isinstance(buf, Buffer):
                buf = self.buffer(np.asarray(buf))
            shape = buf.shape or (0, 1)
            size = spec.get("size", shape[-1] if len(shape) > 1 else 1)
            dtype = np.dtype(buf.dtype) if buf.dtype is not None else np.dtype("float32")
            gltype = spec.get("type", _GL_TYPES.get(dtype.name, GL.FLOAT))
            divisor = spec.get("divisor", 0)
            if count is None and divisor == 0 and buf.shape is not None:
                count = shape[0] if len(shape) > 1 else shape[0] // size
            loc = name if isinstance(name, int) else AttribLocation(program, name)
            self.bind_buffer(GL.ARRAY_BUFFER, buf)
            self.enable_vertex_attrib_array(loc)
            if spec.get("integer", False):
                self.vertex_attrib_i_pointer(
                    loc, size, gltype, spec.get("stride", 0), spec.get("offset", 0)
                )
            else:
                self.vertex_attrib_pointer(
                    loc,
                    size,
                    gltype,
                    spec.get("normalized", False),
                    spec.get("stride", 0),
                    spec.get("offset", 0),
                )
            if divisor:
                self.vertex_attrib_divisor(loc, divisor)
        if indices is not None:
            if not isinstance(indices, Buffer):
                arr = np.asarray(indices)
                if arr.dtype.kind in "iu" and arr.dtype.itemsize > 4 or arr.dtype.kind == "i":
                    arr = arr.astype(np.uint32)
                indices = self.buffer(arr.ravel(), GL.ELEMENT_ARRAY_BUFFER)
                self.bind_vertex_array(vao)
            self.bind_buffer(GL.ELEMENT_ARRAY_BUFFER, indices)
            if indices.shape is not None:
                count = int(np.prod(indices.shape))
                vao.index_type = _GL_TYPES[np.dtype(indices.dtype).name]
        self.bind_vertex_array(None)
        # leave ARRAY_BUFFER unbound: WebGL refuses transform feedback into a
        # buffer that is still bound to another target
        self.bind_buffer(GL.ARRAY_BUFFER, None)
        vao.count = count
        return vao

    def draw(self, vertex_array, mode=GL.TRIANGLES, count=None, instances=None):
        """Draw a vertex array made by :meth:`vertex_array`."""
        self.bind_vertex_array(vertex_array)
        count = vertex_array.count if count is None else count
        if count is None:
            raise ValueError("Unknown vertex count, pass count=")
        if vertex_array.index_type is not None:
            if instances is None:
                self.draw_elements(mode, count, vertex_array.index_type, 0)
            else:
                self.draw_elements_instanced(
                    mode, count, vertex_array.index_type, 0, instances
                )
        elif instances is None:
            self.draw_arrays(mode, 0, count)
        else:
            self.draw_arrays_instanced(mode, 0, count, instances)

    def texture(
        self,
        data=None,
        width=None,
        height=None,
        internalformat=None,
        format=None,
        type=None,
        min_filter=GL.LINEAR,
        mag_filter=GL.LINEAR,
        wrap=GL.CLAMP_TO_EDGE,
        mipmap=False,
        flip_y=True,
    ):
        """Create a 2D texture from an image array (H, W[, C]) or empty.

        ``data`` can be a numpy array or a PIL image. uint8 data gives
        normalized RGBA8-like textures, float32 data gives float textures.
        Image rows are flipped (``flip_y``) so that row 0 is at the top, the
        texture coordinate (0, 0) being the bottom-left corner in WebGL.
        """
        if data is not None:
            data = np.asarray(data)
            if data.ndim == 2:
                data = data[:, :, None]
            if flip_y:
                data = data[::-1]
            if data.dtype == np.float64:
                data = data.astype(np.float32)
            data = np.ascontiguousarray(data)
            height, width, channels = data.shape
            kind = data.dtype.name
        else:
            if width is None or height is None:
                raise ValueError("width and height are required for empty textures")
            channels = 4
            kind = "uint8"
        auto = _TEXTURE_FORMATS.get((kind, channels))
        if auto is None and (internalformat is None or format is None or type is None):
            raise ValueError(f"Cannot infer the texture format of {kind} x {channels}")
        internalformat = internalformat if internalformat is not None else auto[0]
        format = format if format is not None else auto[1]
        type = type if type is not None else auto[2]

        tex = self.create_texture()
        tex.width, tex.height = width, height
        self.bind_texture(GL.TEXTURE_2D, tex)
        if data is not None:
            self.pixel_storei(GL.UNPACK_ALIGNMENT, 1)
        self.tex_image_2d(
            GL.TEXTURE_2D, 0, internalformat, width, height, 0, format, type, data
        )
        if mipmap:
            self.generate_mipmap(GL.TEXTURE_2D)
            if min_filter == GL.LINEAR:
                min_filter = GL.LINEAR_MIPMAP_LINEAR
        self.tex_parameteri(GL.TEXTURE_2D, GL.TEXTURE_MIN_FILTER, min_filter)
        self.tex_parameteri(GL.TEXTURE_2D, GL.TEXTURE_MAG_FILTER, mag_filter)
        self.tex_parameteri(GL.TEXTURE_2D, GL.TEXTURE_WRAP_S, wrap)
        self.tex_parameteri(GL.TEXTURE_2D, GL.TEXTURE_WRAP_T, wrap)
        return tex

    def framebuffer(self, color=None, depth=False):
        """Create a framebuffer rendering into ``color`` texture(s).

        ``depth=True`` attaches a depth renderbuffer of the same size.
        The framebuffer is left unbound.
        """
        fb = self.create_framebuffer()
        self.bind_framebuffer(GL.FRAMEBUFFER, fb)
        colors = [] if color is None else (color if isinstance(color, (list, tuple)) else [color])
        for i, tex in enumerate(colors):
            self.framebuffer_texture_2d(
                GL.FRAMEBUFFER, GL.COLOR_ATTACHMENT0 + i, GL.TEXTURE_2D, tex, 0
            )
        if len(colors) > 1:
            self.draw_buffers([GL.COLOR_ATTACHMENT0 + i for i in range(len(colors))])
        if depth:
            w = colors[0].width if colors else self.width
            h = colors[0].height if colors else self.height
            rb = self.create_renderbuffer()
            self.bind_renderbuffer(GL.RENDERBUFFER, rb)
            self.renderbuffer_storage(GL.RENDERBUFFER, GL.DEPTH_COMPONENT24, w, h)
            self.framebuffer_renderbuffer(
                GL.FRAMEBUFFER, GL.DEPTH_ATTACHMENT, GL.RENDERBUFFER, rb
            )
        self.bind_framebuffer(GL.FRAMEBUFFER, None)
        return fb


def _id(obj):
    return None if obj is None else obj.id


_GL_TYPES = {
    "float32": GL.FLOAT,
    "int8": GL.BYTE,
    "uint8": GL.UNSIGNED_BYTE,
    "int16": GL.SHORT,
    "uint16": GL.UNSIGNED_SHORT,
    "int32": GL.INT,
    "uint32": GL.UNSIGNED_INT,
}

_TEXTURE_FORMATS = {
    ("uint8", 1): (GL.R8, GL.RED, GL.UNSIGNED_BYTE),
    ("uint8", 2): (GL.RG8, GL.RG, GL.UNSIGNED_BYTE),
    ("uint8", 3): (GL.RGB8, GL.RGB, GL.UNSIGNED_BYTE),
    ("uint8", 4): (GL.RGBA8, GL.RGBA, GL.UNSIGNED_BYTE),
    ("float32", 1): (GL.R32F, GL.RED, GL.FLOAT),
    ("float32", 2): (GL.RG32F, GL.RG, GL.FLOAT),
    ("float32", 3): (GL.RGB32F, GL.RGB, GL.FLOAT),
    ("float32", 4): (GL.RGBA32F, GL.RGBA, GL.FLOAT),
}


# ------------------------------------------------------------ generated API
def _install():
    def emit_state(self, op, args):
        return self._emit_state(op, args)

    def emit_keep(self, op, args):
        return self._emit("flush" if op == "flush_gl" else op, args)

    def emit_uniform(self, op, args):
        return self._emit_uniform(op, args)

    def emit_draw(self, op, args):
        return self._emit_draw(op, args)

    for name, (params, _) in _STATE_COMMANDS.items():
        setattr(WebGLCanvas, name, _make_method(name, params, emit_state))
    for name, params in _KEEP_COMMANDS.items():
        setattr(WebGLCanvas, name, _make_method(name, params, emit_keep))
    for name in _DELETE_COMMANDS:
        setattr(WebGLCanvas, name, _make_method(name, ("object",), emit_keep))
    for name, params in _UNIFORM_COMMANDS.items():
        setattr(WebGLCanvas, name, _make_method(name, params, emit_uniform))
    for name, params in _DRAW_COMMANDS.items():
        setattr(WebGLCanvas, name, _make_method(name, params, emit_draw))
    for name in GL.__all__:
        setattr(WebGLCanvas, name, getattr(GL, name))


_install()

__all__ = ["WebGLCanvas", "OrbitCamera", "GLObject"]
