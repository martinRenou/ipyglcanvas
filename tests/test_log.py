"""Replay-log compaction (pure Python)."""
import numpy as np
import pytest

import ipyglcanvas


class Sink(ipyglcanvas.WebGLCanvas):
    """A canvas that records messages instead of sending them."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.sent = []

    def send(self, content, buffers=None):
        self.sent.append((content, buffers))


def ops(gl):
    gl.compact()
    return [e.cmd[0] for e in gl._log.entries]


def test_batching_and_hold():
    gl = Sink()
    with gl.hold():
        gl.clear_color(0, 0, 0, 1)
        gl.clear(gl.COLOR_BUFFER_BIT)
    cmds = [m for m in gl.sent if m[0].get("type") == "cmds"]
    assert len(cmds) == 1 and len(cmds[0][0]["cmds"]) == 2


def test_numpy_goes_binary():
    gl = Sink()
    with gl.hold():
        buf = gl.buffer(np.arange(6, dtype=np.float64).reshape(3, 2))
    content, buffers = gl.sent[-1]
    data_cmd = [c for c in content["cmds"] if c[0] == "buffer_data"][0]
    assert data_cmd[2] == {"$b": 0, "t": "float32"}  # float64 converted
    assert bytes(buffers[0]) == np.arange(6, dtype=np.float32).tobytes()
    assert buf.shape == (3, 2)


def test_python_animation_loop_stays_bounded():
    gl = Sink()
    with gl.hold():
        prog = gl.program("v", "f")
        vao = gl.vertex_array(prog, {"a": np.zeros((3, 2))})
    setup = len(ops(gl))
    for i in range(500):
        with gl.hold():
            gl.viewport(0, 0, 10, 10)
            gl.clear(gl.COLOR_BUFFER_BIT)
            gl.use_program(prog)
            gl.uniform("u_t", i)
            gl.update_buffer(vao and gl._log.entries[0] and _first_buffer(gl), np.full((3, 2), i))
            gl.draw(vao)
    final = ops(gl)
    assert len(final) < setup + 12, final[setup:]
    # the last state is what matters
    uniforms = [e for e in gl._log.entries if e.cmd[0] == "uniform"]
    assert len(uniforms) == 1 and uniforms[0].cmd[2] == 499


def _first_buffer(gl):
    from ipyglcanvas import Buffer

    return Buffer(gl, [e for e in gl._log.entries if e.cmd[:2] == ["create", "buffer"]][0].cmd[2])


def test_persistent_draw_keeps_uploads():
    """Data drawn into a framebuffer must survive in the replay."""
    gl = Sink()
    with gl.hold():
        prog = gl.program("v", "f")
        tex = gl.texture(width=4, height=4)
        fb = gl.framebuffer(tex)
        gl.bind_framebuffer(gl.FRAMEBUFFER, fb)
        gl.use_program(prog)
        gl.uniform("u", 1)
        gl.draw_arrays(gl.TRIANGLES, 0, 3)  # into fb
        gl.uniform("u", 2)
        gl.draw_arrays(gl.TRIANGLES, 0, 3)
        gl.bind_framebuffer(gl.FRAMEBUFFER, None)
    log = ops(gl)
    assert log.count("draw_arrays") == 2
    assert log.count("uniform") == 2


def test_clear_drops_previous_screen_draws():
    gl = Sink()
    with gl.hold():
        gl.clear(gl.COLOR_BUFFER_BIT)
        gl.draw_arrays(gl.TRIANGLES, 0, 3)
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
        gl.draw_arrays(gl.POINTS, 0, 1)
    log = [e.cmd for e in gl._log.entries if not e.dead]
    assert log == [["clear", 16640], ["draw_arrays", 0, 0, 1]]


def test_frame_program_not_in_log():
    gl = Sink()
    from ipyglcanvas.expr import time

    with gl.frame():
        gl.clear(gl.COLOR_BUFFER_BIT)
        gl.uniform("t", time)
    assert gl._log.entries == []
    content, _ = gl.sent[-1]
    assert content["type"] == "frame"
    assert content["frame"]["cmds"][1] == ["uniform", "t", {"$e": ["time"]}]


def test_replay_message():
    gl = Sink()
    with gl.hold():
        gl.clear_color(1, 0, 0, 1)
    with gl.frame():
        gl.clear(gl.COLOR_BUFFER_BIT)
    gl._on_custom_msg(gl, {"type": "ready", "view": "v1"}, [])
    content, _ = gl.sent[-1]
    assert content["type"] == "replay" and content["view"] == "v1"
    assert content["log"]["cmds"] == [["clear_color", 1, 0, 0, 1]]
    assert content["frame"]["cmds"] == [["clear", 16384]]


def test_variables_numpy_matrix_column_major():
    gl = Sink()
    m = np.arange(16.0).reshape(4, 4)
    gl.set_variable("m", m)
    assert gl.variables["m"] == list(m.T.ravel())


def test_geometry_winding_is_ccw_outward():
    from ipyglcanvas import geometry as g

    for name, m in [("plane", g.plane(segments=3)), ("cube", g.cube()), ("sphere", g.sphere()), ("torus", g.torus())]:
        p, n, i = m["positions"], m["normals"], m["indices"].reshape(-1, 3)
        a, b, c = p[i[:, 0]], p[i[:, 1]], p[i[:, 2]]
        fn = np.cross(b - a, c - a)
        ok = np.linalg.norm(fn, axis=1) > 1e-9
        d = np.einsum("ij,ij->i", fn[ok], (n[i[:, 0]] + n[i[:, 1]] + n[i[:, 2]])[ok])
        assert (d > 0).all(), name


def test_stream_texture_is_sent_but_not_logged():
    import ipyglcanvas

    c = ipyglcanvas.WebGLCanvas(8, 8)
    sent = []
    c.send = lambda content, buffers=None: sent.append((content, buffers))
    tex = c.create_texture()
    c.bind_texture(c.TEXTURE_3D, tex)
    c.tex_storage_3d(c.TEXTURE_3D, 1, c.R8, 4, 4, 4)
    n = len(c._log.entries)
    c.stream_texture(tex, c.TEXTURE_3D, np.zeros((2, 3, 4), np.uint8), offset=(1, 0, 2))
    c.flush()
    assert len(c._log.entries) == n
    cmd = sent[-1][0]["cmds"][-1]
    # target, texture, level, x, y, z, w, h, d, format, type, data
    assert cmd[0] == "stream_texture" and cmd[4:10] == [1, 0, 2, 4, 3, 2]
    assert cmd[10:12] == [c.RED, c.UNSIGNED_BYTE]
    assert sent[-1][1][0].nbytes == 24
    with pytest.raises(ValueError):
        c.stream_texture(tex, c.TEXTURE_3D, np.zeros((2, 3), np.uint8))
