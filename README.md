# ipyglcanvas

[![Try it on Notebook.link](https://img.shields.io/badge/notebook-link-e2d610?logo=jupyter&logoColor=white)](https://notebook.link/github/martinRenou/ipyglcanvas/)

The browser's **WebGL2** API as a Jupyter widget, driven from Python, with
animations that run entirely in the browser.

**Try it in your browser, nothing to install:** open
[Notebook.link](https://notebook.link/github/martinRenou/ipyglcanvas/) and run
the notebooks in `examples/`.

```python
import numpy as np
from ipyglcanvas import WebGLCanvas, geometry
from ipyglcanvas.expr import time, mat4

gl = WebGLCanvas(width=500, height=400)

prog = gl.program(VERTEX_SHADER, FRAGMENT_SHADER)        # GLSL ES 3.00
cube = geometry.cube()
vao = gl.vertex_array(prog, {"a_position": cube["positions"],
                             "a_normal": cube["normals"]}, indices=cube["indices"])
camera = gl.orbit_camera(distance=4)                     # drag / wheel, in the browser

with gl.frame():                                         # runs on every animation frame
    gl.enable(gl.DEPTH_TEST)
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
    gl.use_program(prog)
    gl.uniform("u_view_projection", camera.view_projection())
    gl.uniform("u_model", mat4.rotate_y(time))           # evaluated in JavaScript
    gl.draw(vao)

gl
```

## Design

**A faithful WebGL2 API.** `WebGLCanvas` mirrors `WebGL2RenderingContext` with
snake_case names (`gl.buffer_data`, `gl.vertex_attrib_pointer`,
`gl.tex_image_2d`, `gl.draw_elements_instanced`, transform feedback, framebuffers,
samplers, UBO bindings...) and all the constants (`gl.TRIANGLES`). If you know
WebGL, you know ipyglcanvas. A few helpers (`program`, `buffer`, `vertex_array`,
`texture`, `framebuffer`, `draw`, `uniform`) cover the boilerplate.

**No round trips.** Every call is recorded in Python and sent in a batch. GL
objects are Python handles on browser objects. Calls that return something in
WebGL don't need an answer from the browser here: `get_uniform_location` and
`get_attrib_location` give locations that the browser resolves by name, and
`gl.uniform(name, value)` looks up the uniform's type (float, vec3, mat4,
sampler...) in the browser. numpy arrays travel as binary buffers, with
float64/int64 converted to float32/int32. 2D numpy arrays given to
`gl.uniform` are row-major math matrices.

**Batching.** Commands are sent when the kernel gets control back, at the end
of a cell or of a widget/event callback. Use `with gl.hold():` to batch a block
explicitly, for example one frame of a Python-driven loop, or call `gl.flush()`.

**Frame programs: animations in the browser.** `with gl.frame():` records a
command list that the browser replays on every `requestAnimationFrame`.
Arguments can be **expressions** (`ipyglcanvas.expr`) built with Python operators
and evaluated in JavaScript each frame:

* inputs: `time`, `dt`, `frame`, `width`, `height`, `aspect`, `mouse`,
  `pmouse` (previous frame), `mouse_down`, the orbit camera (`camera.view`, `camera.eye`), and `var(name)`
* math: `+ - * / % **`, `@` (matrix product), `sin`, `mix`, `clamp`,
  `smoothstep`, `select`, `dot`, `cross`, `normalize`, swizzles (`v.xy`), `hsv`
* matrices: `mat4.perspective / look_at / rotate_x / translate / scale /
  inverse / normal_matrix`...
* animation: `keyframes(times, values, loop=True, interpolation="smooth")`,
  `oscillate(lo, hi, period)`

The frame program only renders continuously when it depends on time. Otherwise
it re-renders when an input changes (a variable, the mouse, the camera, new
data). Bindings changed by the frame program are restored after each frame, so
it doesn't interfere with the immediate commands you send afterwards.

**Variables.** `var("speed")` reads `gl.variables["speed"]`, which you set from
Python (`gl.set_variable("speed", 2)`, a tiny message). You can also link it to
another widget **in the browser**: `gl.link_variable("speed", slider)`. Moving
the slider then doesn't involve the kernel at all.

**GPU simulations.** `gl.swap(a, b)` swaps the browser objects behind two
handles. Put it at the end of a frame program to ping-pong between buffers,
framebuffers or vertex arrays: transform-feedback particle systems, GPGPU with
render-to-texture... (see `examples/04_gpu_particles.ipynb`, 200k particles).

**Replay.** Each view has its own WebGL context, and views can appear at any
time: a second output, a reloaded page, a lost and restored context. A new
view asks the kernel for a replay of the command log. The log is compacted as
you go, so a Python-driven animation loop doesn't grow it:

* superseded uploads and uniforms are dropped,
* draws to the screen before a full clear are dropped,
* bindings overridden before use are dropped.

**Errors.** Shader compilation errors show on the canvas, with the offending
GLSL line, and are kept in `gl.errors`. Set `gl.debug = True` to check
`gl.getError()` after every command.

**Readback and events.** `gl.screenshot(callback)` (PNG bytes),
`gl.read_pixels(callback)` (numpy array), and `gl.on_mouse_down / up / move`,
`on_wheel`, `on_key_down / up`.

## Examples

| notebook | shows |
| --- | --- |
| `01_hello_triangle` | the raw WebGL2 API, then the helpers |
| `02_animated_cube` | frame program, orbit camera, slider linked in the browser |
| `03_shader_art` | full-screen fragment shader with time and mouse |
| `04_gpu_particles` | 200k particles with transform feedback and `swap` |
| `05_instancing` | 20k instanced cubes, recolored from Python |
| `06_shadow_mapping` | depth texture + `sampler2DShadow` with PCF, animated objects and light |
| `07_falling_sand` | interactive sandbox: sand, water, trees, fire, steam... a GPU cellular automaton |
| `08_pbr` | a glTF model (SciFi Helmet) with Cook-Torrance PBR, normal mapping and image based lighting computed on the GPU (cubemaps, mips, BRDF LUT) |

The examples use `ipywidgets`, and `pillow` for `08_pbr`.

### Third-party assets

`examples/assets/SciFiHelmet/SciFiHelmet.glb` is the *SciFi Helmet* by Michael
Pavlovich (glTF conversion by Norbert Nopper), from the Khronos
[glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/SciFiHelmet),
public domain ([CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)).
It was resized and repacked, see
[its README](examples/assets/SciFiHelmet/README.md). It is not part of the
Python package.

## Development

```bash
pip install -e ".[test]"
python -m pytest            # browser tests run in headless Chromium (playwright)
```

The frontend is a single, dependency-free ES module
(`src/ipyglcanvas/static/widget.js`) loaded through
[anywidget](https://anywidget.dev), with no build step. Set
`ANYWIDGET_HMR=1` to hot-reload it while developing. If your Playwright
version's browser isn't installed, point `IPYGLCANVAS_CHROME` at a Chromium
executable.

## Limitations / next steps

* Calls that return values (`get_parameter`, `get_error`, `check_framebuffer_status`,
  queries) are not available synchronously. Readback goes through callbacks.
* Images must be numpy arrays or PIL images. DOM sources (video, image elements) are
  not supported yet.
* Static HTML export (nbconvert, docs) doesn't contain the command log yet,
  because views get it from the kernel.
* With "Run All", the browser→kernel messages (view replay, events) are only
  processed once every queued cell has run, which is normal for Jupyter, so
  canvases appear when the kernel becomes idle.
