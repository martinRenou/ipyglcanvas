"""Python handles on WebGL objects living in the browser."""

from ._commands import GLRef


class GLObject(GLRef):
    """A WebGL object (buffer, texture, program...) owned by a canvas.

    The object only exists in the browser; this is a lightweight handle that
    can be passed to the canvas methods.
    """

    kind = "object"

    def __init__(self, canvas, uid):
        self.canvas = canvas
        self.id = uid

    def _encode(self):
        return {"$o": self.id}

    def __repr__(self):
        return f"<{type(self).__name__} #{self.id}>"


class Buffer(GLObject):
    kind = "buffer"

    def __init__(self, canvas, uid):
        super().__init__(canvas, uid)
        # shape/dtype of the last uploaded numpy array, used by helpers
        self.shape = None
        self.dtype = None


class Texture(GLObject):
    kind = "texture"

    def __init__(self, canvas, uid):
        super().__init__(canvas, uid)
        self.width = None
        self.height = None


class Shader(GLObject):
    kind = "shader"


class Program(GLObject):
    kind = "program"

    def uniform_location(self, name):
        return UniformLocation(self, name)

    def attrib_location(self, name):
        return AttribLocation(self, name)


class VertexArray(GLObject):
    kind = "vertex_array"

    def __init__(self, canvas, uid):
        super().__init__(canvas, uid)
        self.count = None  # number of vertices / indices, when known
        self.index_type = None


class Framebuffer(GLObject):
    kind = "framebuffer"


class Renderbuffer(GLObject):
    kind = "renderbuffer"


class TransformFeedback(GLObject):
    kind = "transform_feedback"


class Sampler(GLObject):
    kind = "sampler"


class Query(GLObject):
    kind = "query"


class UniformLocation(GLRef):
    """A uniform location, resolved by name in the browser (no round trip)."""

    def __init__(self, program, name):
        self.program = program
        self.name = name

    def _encode(self):
        return {"$u": [self.program.id, self.name]}

    def __repr__(self):
        return f"<UniformLocation {self.name!r} of {self.program!r}>"


class AttribLocation(GLRef):
    """An attribute location, resolved by name in the browser (no round trip)."""

    def __init__(self, program, name):
        self.program = program
        self.name = name

    def _encode(self):
        return {"$a": [self.program.id, self.name]}

    def __repr__(self):
        return f"<AttribLocation {self.name!r} of {self.program!r}>"


class UniformBlockIndex(GLRef):
    def __init__(self, program, name):
        self.program = program
        self.name = name

    def _encode(self):
        return {"$ub": [self.program.id, self.name]}
