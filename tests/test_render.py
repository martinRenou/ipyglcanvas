import numpy as np
import pytest

import ipyglcanvas
from ipyglcanvas import geometry
from ipyglcanvas.expr import mat4, time, var, vec4, keyframes

VS = """#version 300 es
in vec2 a_pos;
void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }
"""

FS_COLOR = """#version 300 es
precision highp float;
uniform vec4 u_color;
out vec4 color;
void main() { color = u_color; }
"""

TRI = np.array([[-1, -1], [3, -1], [-1, 3]], dtype=np.float32)  # covers the screen


def make(bridge, w=64, h=64, **kw):
    c = bridge.add(ipyglcanvas.WebGLCanvas(w, h, **kw))
    return c


def near(px, rgba, tol=3):
    return all(abs(a - b) <= tol for a, b in zip(px, rgba))


def test_immediate_triangle(bridge):
    gl = make(bridge)
    view = bridge.render(gl)
    with gl.hold():
        prog = gl.program(VS, FS_COLOR)
        vao = gl.vertex_array(prog, {"a_pos": np.array([[-1, -1], [1, -1], [-1, 1]])})
        gl.clear_color(1, 0, 0, 1)
        gl.clear(gl.COLOR_BUFFER_BIT)
        gl.use_program(prog)
        gl.uniform("u_color", [0, 1, 0, 1])
        gl.draw(vao)
    assert near(bridge.pixel(view, 5, 58), [0, 255, 0, 255])  # bottom-left half
    assert near(bridge.pixel(view, 58, 5), [255, 0, 0, 255])  # top-right corner
    assert bridge.overlay(view) == ""


def test_low_level_api(bridge):
    gl = make(bridge)
    view = bridge.render(gl)
    with gl.hold():
        vs = gl.create_shader(gl.VERTEX_SHADER)
        gl.shader_source(vs, VS)
        gl.compile_shader(vs)
        fs = gl.create_shader(gl.FRAGMENT_SHADER)
        gl.shader_source(fs, FS_COLOR)
        gl.compile_shader(fs)
        prog = gl.create_program()
        gl.attach_shader(prog, vs)
        gl.attach_shader(prog, fs)
        gl.link_program(prog)
        buf = gl.create_buffer()
        gl.bind_buffer(gl.ARRAY_BUFFER, buf)
        gl.buffer_data(gl.ARRAY_BUFFER, TRI, gl.STATIC_DRAW)
        vao = gl.create_vertex_array()
        gl.bind_vertex_array(vao)
        loc = gl.get_attrib_location(prog, "a_pos")
        gl.enable_vertex_attrib_array(loc)
        gl.vertex_attrib_pointer(loc, 2, gl.FLOAT, False, 0, 0)
        gl.use_program(prog)
        gl.uniform4f(gl.get_uniform_location(prog, "u_color"), 0, 0, 1, 1)
        gl.draw_arrays(gl.TRIANGLES, 0, 3)
    assert near(bridge.pixel(view, 32, 32), [0, 0, 255, 255])


def test_shader_error_reported(bridge):
    gl = make(bridge)
    view = bridge.render(gl)
    with gl.hold():
        gl.program(VS, "#version 300 es\nprecision highp float;\nvoid main() { oops; }")
    assert any("compilation failed" in e for e in gl.errors)
    assert "oops" in bridge.overlay(view)


def setup_scene(gl):
    prog = gl.program(VS, FS_COLOR)
    vao = gl.vertex_array(prog, {"a_pos": TRI})
    return prog, vao


def test_frame_program_variables(bridge):
    gl = make(bridge)
    view = bridge.render(gl)
    with gl.hold():
        prog, vao = setup_scene(gl)
    with gl.frame():
        gl.use_program(prog)
        gl.uniform("u_color", vec4(var("r", 0.0), 0, 1 - var("r", 0.0), 1))
        gl.draw(vao)
    bridge.frames()
    assert near(bridge.pixel(view, 32, 32), [0, 0, 255, 255])
    gl.set_variable("r", 1.0)
    bridge.frames()
    assert near(bridge.pixel(view, 32, 32), [255, 0, 0, 255])


def test_frame_program_animates_in_browser(bridge):
    gl = make(bridge)
    view = bridge.render(gl)
    with gl.hold():
        prog, vao = setup_scene(gl)
    with gl.frame():
        gl.use_program(prog)
        # green goes 0 -> 1 in 0.5s then stays
        gl.uniform("u_color", vec4(0, keyframes([0, 0.5], [0, 1]), 0, 1))
        gl.draw(vao)
    bridge.frames(2)
    g0 = bridge.pixel(view, 32, 32)[1]
    bridge.page.wait_for_timeout(700)
    bridge.frames(2)
    g1 = bridge.pixel(view, 32, 32)[1]
    assert g0 < 128 and g1 == 255
    # pause freezes time
    gl.playing = False
    gl.set_frame(gl._frame)  # same program, time is kept


def test_replay_on_new_view(bridge):
    gl = make(bridge)
    v1 = bridge.render(gl)
    with gl.hold():
        prog, vao = setup_scene(gl)
        gl.clear_color(0, 0, 0, 1)
        gl.clear(gl.COLOR_BUFFER_BIT)
        gl.use_program(prog)
        gl.uniform("u_color", [1, 1, 0, 1])
        gl.draw(vao)
    v2 = bridge.render(gl)  # created after the commands: gets a replay
    assert near(bridge.pixel(v1, 10, 10), [255, 255, 0, 255])
    assert near(bridge.pixel(v2, 10, 10), [255, 255, 0, 255])
    # new commands reach both views
    with gl.hold():
        gl.uniform("u_color", [0, 1, 1, 1])
        gl.draw(vao)
    assert near(bridge.pixel(v1, 10, 10), [0, 255, 255, 255])
    assert near(bridge.pixel(v2, 10, 10), [0, 255, 255, 255])


def test_replay_with_frame_program(bridge):
    gl = make(bridge)
    with gl.hold():
        prog, vao = setup_scene(gl)
    with gl.frame():
        gl.use_program(prog)
        gl.uniform("u_color", [1, 0, 1, 1])
        gl.draw(vao)
    view = bridge.render(gl)  # displayed after everything
    bridge.frames()
    assert near(bridge.pixel(view, 32, 32), [255, 0, 255, 255])


def test_texture_orientation(bridge):
    gl = make(bridge)
    view = bridge.render(gl)
    img = np.zeros((2, 2, 4), np.uint8)
    img[0, 0] = [255, 0, 0, 255]  # top-left red
    img[1, 1] = [0, 0, 255, 255]  # bottom-right blue
    fs = """#version 300 es
    precision highp float;
    uniform sampler2D u_tex;
    uniform vec2 u_size;
    out vec4 color;
    void main() { color = texture(u_tex, gl_FragCoord.xy / u_size); }
    """
    with gl.hold():
        tex = gl.texture(img, min_filter=gl.NEAREST, mag_filter=gl.NEAREST)
        prog = gl.program(VS, fs)
        vao = gl.vertex_array(prog, {"a_pos": TRI})
        gl.use_program(prog)
        gl.active_texture(gl.TEXTURE0)
        gl.bind_texture(gl.TEXTURE_2D, tex)
        gl.uniforms(u_tex=0, u_size=[64, 64])
        gl.draw(vao)
    assert near(bridge.pixel(view, 5, 5), [255, 0, 0, 255])  # top-left (screen coords)
    assert near(bridge.pixel(view, 58, 58), [0, 0, 255, 255])


def test_ping_pong_swap(bridge):
    """A frame program accumulating into two textures, swapped every frame."""
    gl = make(bridge, 8, 8, render_mode="continuous")
    view = bridge.render(gl)
    fs_step = """#version 300 es
    precision highp float;
    uniform sampler2D u_prev;
    out vec4 color;
    void main() { color = texelFetch(u_prev, ivec2(gl_FragCoord.xy), 0) + vec4(1.0 / 255.0); }
    """
    fs_show = """#version 300 es
    precision highp float;
    uniform sampler2D u_tex;
    out vec4 color;
    void main() { color = vec4(texelFetch(u_tex, ivec2(gl_FragCoord.xy), 0).rgb, 1.0); }
    """
    with gl.hold():
        a = gl.texture(width=8, height=8, min_filter=gl.NEAREST, mag_filter=gl.NEAREST)
        b = gl.texture(width=8, height=8, min_filter=gl.NEAREST, mag_filter=gl.NEAREST)
        fa = gl.framebuffer(a)
        fb = gl.framebuffer(b)
        step = gl.program(VS, fs_step)
        show = gl.program(VS, fs_show)
        vstep = gl.vertex_array(step, {"a_pos": TRI})
        vshow = gl.vertex_array(show, {"a_pos": TRI})
    gl.playing = False
    with gl.frame():
        gl.bind_framebuffer(gl.FRAMEBUFFER, fb)  # write b, read a
        gl.use_program(step)
        gl.bind_texture(gl.TEXTURE_2D, a)
        gl.draw(vstep)
        gl.bind_framebuffer(gl.FRAMEBUFFER, None)
        gl.use_program(show)
        gl.bind_texture(gl.TEXTURE_2D, b)
        gl.draw(vshow)
        gl.swap(a, b)
        gl.swap(fa, fb)
    bridge.frames(3)
    n0 = bridge.pixel(view, 4, 4)[0]
    gl.playing = True
    bridge.frames(10)
    gl.playing = False
    n1 = bridge.pixel(view, 4, 4)[0]
    assert n1 - n0 >= 8, (n0, n1)


def test_transform_feedback(bridge):
    """GPU-side update of a vertex buffer every frame."""
    gl = make(bridge, 16, 16, render_mode="continuous", debug=True)
    view = bridge.render(gl)
    vs_update = """#version 300 es
    in float a_value;
    out float v_value;
    void main() { v_value = a_value + 1.0; }
    """
    fs_empty = """#version 300 es
    precision highp float;
    out vec4 c;
    void main() { c = vec4(0.0); }
    """
    vs_show = """#version 300 es
    in float a_value;
    out float v_value;
    void main() { v_value = a_value; gl_Position = vec4(0.0, 0.0, 0.0, 1.0); gl_PointSize = 16.0; }
    """
    fs_show = """#version 300 es
    precision highp float;
    in float v_value;
    out vec4 c;
    void main() { c = vec4(v_value / 255.0, 0.0, 0.0, 1.0); }
    """
    with gl.hold():
        update = gl.program(vs_update, fs_empty, transform_feedback_varyings=["v_value"])
        show = gl.program(vs_show, fs_show)
        b1 = gl.buffer(np.zeros(1, np.float32), usage=gl.DYNAMIC_COPY)
        b2 = gl.buffer(np.zeros(1, np.float32), usage=gl.DYNAMIC_COPY)
        v1 = gl.vertex_array(update, {"a_value": b1})
        v2 = gl.vertex_array(update, {"a_value": b2})
        s1 = gl.vertex_array(show, {"a_value": b1})
        s2 = gl.vertex_array(show, {"a_value": b2})
        tf = gl.create_transform_feedback()
    gl.playing = False
    with gl.frame():
        gl.use_program(update)
        gl.bind_vertex_array(v1)
        gl.bind_transform_feedback(gl.TRANSFORM_FEEDBACK, tf)
        gl.bind_buffer_base(gl.TRANSFORM_FEEDBACK_BUFFER, 0, b2)
        gl.enable(gl.RASTERIZER_DISCARD)
        gl.begin_transform_feedback(gl.POINTS)
        gl.draw_arrays(gl.POINTS, 0, 1)
        gl.end_transform_feedback()
        gl.disable(gl.RASTERIZER_DISCARD)
        gl.bind_buffer_base(gl.TRANSFORM_FEEDBACK_BUFFER, 0, None)
        gl.bind_transform_feedback(gl.TRANSFORM_FEEDBACK, None)
        gl.clear_color(0, 0, 0, 1)
        gl.clear(gl.COLOR_BUFFER_BIT)
        gl.use_program(show)
        gl.bind_vertex_array(s2)
        gl.draw_arrays(gl.POINTS, 0, 1)
        gl.swap(b1, b2)
        gl.swap(v1, v2)
        gl.swap(s1, s2)
    bridge.frames(3)
    n0 = bridge.pixel(view, 8, 8)[0]
    gl.playing = True
    bridge.frames(10)
    gl.playing = False
    n1 = bridge.pixel(view, 8, 8)[0]
    assert n1 - n0 >= 8, (n0, n1)
    assert bridge.overlay(view) == ""


def test_3d_mesh_with_camera_and_readback(bridge):
    gl = make(bridge, 64, 64)
    view = bridge.render(gl)
    vs = """#version 300 es
    in vec3 a_pos; in vec3 a_normal;
    uniform mat4 u_mvp;
    out vec3 v_n;
    void main() { v_n = a_normal; gl_Position = u_mvp * vec4(a_pos, 1.0); }
    """
    fs = """#version 300 es
    precision highp float;
    in vec3 v_n; out vec4 c;
    void main() { c = vec4(abs(v_n), 1.0); }
    """
    cube = geometry.cube()
    with gl.hold():
        prog = gl.program(vs, fs)
        vao = gl.vertex_array(
            prog, {"a_pos": cube["positions"], "a_normal": cube["normals"]}, indices=cube["indices"]
        )
    cam = gl.orbit_camera(distance=3, azimuth=0, elevation=0)
    with gl.frame():
        gl.enable(gl.DEPTH_TEST)
        gl.clear_color(0, 0, 0, 1)
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
        gl.use_program(prog)
        gl.uniform("u_mvp", cam.view_projection() @ mat4.identity())
        gl.draw(vao)
    bridge.frames()
    # looking down -Z at the +Z face: normal (0, 0, 1) -> blue
    assert near(bridge.pixel(view, 32, 32), [0, 0, 255, 255])
    assert near(bridge.pixel(view, 1, 1), [0, 0, 0, 255])
    got = []
    gl.read_pixels(got.append)
    bridge.pump()
    assert got and got[0].shape == (64, 64, 4)
    assert near(got[0][32, 32], [0, 0, 255, 255])
    shots = []
    gl.screenshot(shots.append)
    assert shots and shots[0][:8] == b"\x89PNG\r\n\x1a\n"


def test_link_variable_to_widget(bridge):
    import ipywidgets as widgets

    slider = widgets.FloatSlider(value=1.0)
    bridge.page.evaluate(
        "([id, s]) => createModel(id, s)", [slider.model_id, {"value": 1.0}]
    )
    gl = make(bridge)
    view = bridge.render(gl)
    with gl.hold():
        prog, vao = setup_scene(gl)
    gl.link_variable("g", slider)
    with gl.frame():
        gl.use_program(prog)
        gl.uniform("u_color", vec4(0, var("g"), 0, 1))
        gl.draw(vao)
    bridge.frames()
    assert near(bridge.pixel(view, 32, 32), [0, 255, 0, 255])
    # the frontend slider model changes: no kernel involved
    bridge.page.evaluate("(id) => models[id].set('value', 0.0)", slider.model_id)
    bridge.frames()
    assert near(bridge.pixel(view, 32, 32), [0, 0, 0, 255])


def test_events(bridge):
    gl = make(bridge)
    view = bridge.render(gl)
    got = []
    gl.on_mouse_down(lambda x, y: got.append((x, y)))
    box = bridge.page.locator("canvas").nth(view).bounding_box()
    bridge.page.mouse.click(box["x"] + 10, box["y"] + 20)
    bridge.pump()
    assert got and abs(got[0][0] - 10) < 1.5 and abs(got[0][1] - 20) < 1.5


FS_SLICE = """#version 300 es
precision highp float;
precision highp sampler3D;
uniform sampler3D u_volume;
out vec4 color;
void main() { color = vec4(texture(u_volume, vec3(gl_FragCoord.xy / 64.0, 0.75)).r, 0.0, 0.0, 1.0); }
"""


def test_stream_texture_and_view_ready(bridge):
    gl = make(bridge)
    view = bridge.render(gl)
    with gl.hold():
        tex = gl.create_texture()
        gl.bind_texture(gl.TEXTURE_3D, tex)
        gl.tex_storage_3d(gl.TEXTURE_3D, 1, gl.R8, 2, 2, 2)
        for p in (gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER):
            gl.tex_parameteri(gl.TEXTURE_3D, p, gl.NEAREST)
        gl.bind_texture(gl.TEXTURE_3D, None)
        prog = gl.program(VS, FS_SLICE)
        vao = gl.vertex_array(prog, {"a_pos": TRI})
    with gl.frame():
        gl.use_program(prog)
        gl.active_texture(gl.TEXTURE0)
        gl.bind_texture(gl.TEXTURE_3D, tex)
        gl.uniform("u_volume", 0)
        gl.draw(vao)
    bridge.frames()
    assert near(bridge.pixel(view, 10, 10), [0, 0, 0, 255])

    def send():
        # z = 1 layer, row y = 0 (bottom of the screen) is 200, y = 1 is 100
        with gl.hold():  # sent right away (no event loop in the test harness)
            gl.stream_texture(tex, gl.TEXTURE_3D, np.array([[[200, 200], [100, 100]]], np.uint8), offset=(0, 0, 1))

    send()
    bridge.frames()
    assert near(bridge.pixel(view, 10, 60), [200, 0, 0, 255])
    assert near(bridge.pixel(view, 10, 5), [100, 0, 0, 255])
    assert not any(c.cmd[0] == "stream_texture" for c in gl._log.entries)

    # a new view is rebuilt without the streamed data, until it is sent again
    gl.on_view_ready(send)
    view2 = bridge.render(gl)
    bridge.pump()
    bridge.frames()
    assert near(bridge.pixel(view2, 10, 60), [200, 0, 0, 255])
    assert not bridge.overlay(view) and not bridge.overlay(view2)


def test_camera_change_event(bridge):
    gl = make(bridge)
    gl.orbit_camera(distance=4.0, azimuth=0.0, elevation=0.0)
    got = []
    gl.on_camera_change(got.append)
    view = bridge.render(gl)
    bridge.frames()
    bridge.pump()
    assert got, "the initial camera is reported"
    cam = got[-1]
    assert abs(cam["distance"] - 4.0) < 1e-6 and abs(cam["eye"][2] - 4.0) < 1e-5
    assert cam["width"] == 64 and cam["height"] == 64
    box = bridge.page.locator("canvas").nth(view).bounding_box()
    bridge.page.mouse.move(box["x"] + 32, box["y"] + 32)
    bridge.page.mouse.wheel(0, 500)
    bridge.frames()
    bridge.pump()
    assert got[-1]["distance"] > 4.5
