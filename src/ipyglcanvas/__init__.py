"""ipyglcanvas: the WebGL2 API of the browser, in Jupyter, driven from Python."""

from . import constants, expr, geometry
from .canvas import OrbitCamera, WebGLCanvas
from .resources import (
    AttribLocation,
    Buffer,
    Framebuffer,
    Program,
    Renderbuffer,
    Sampler,
    Shader,
    Texture,
    TransformFeedback,
    UniformLocation,
    VertexArray,
)

__version__ = "0.2.0"

__all__ = [
    "WebGLCanvas",
    "OrbitCamera",
    "constants",
    "expr",
    "geometry",
    "Buffer",
    "Texture",
    "Shader",
    "Program",
    "VertexArray",
    "Framebuffer",
    "Renderbuffer",
    "TransformFeedback",
    "Sampler",
    "UniformLocation",
    "AttribLocation",
]
