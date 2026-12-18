"""Simple meshes as numpy arrays, ready for :meth:`WebGLCanvas.vertex_array`.

Every function returns a dict with ``positions`` (N, 3), ``normals`` (N, 3),
``uvs`` (N, 2) float32 arrays and ``indices`` (M,) uint32 array (triangles).
"""

import numpy as np


def _mesh(positions, normals, uvs, indices):
    return {
        "positions": np.ascontiguousarray(positions, dtype=np.float32),
        "normals": np.ascontiguousarray(normals, dtype=np.float32),
        "uvs": np.ascontiguousarray(uvs, dtype=np.float32),
        "indices": np.ascontiguousarray(indices, dtype=np.uint32).ravel(),
    }


def _grid_indices(nu, nv):
    """Triangles of a (nu + 1) x (nv + 1) vertex grid."""
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    a = i * (nv + 1) + j
    b = a + nv + 1
    return np.stack([a, b, a + 1, a + 1, b, b + 1], axis=-1).ravel()


def plane(width=2.0, depth=2.0, segments=1):
    """An XZ plane facing +Y, centered at the origin."""
    n = segments
    u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1), indexing="ij")
    positions = np.stack([(u - 0.5) * width, np.zeros_like(u), (0.5 - v) * depth], -1)
    normals = np.zeros_like(positions)
    normals[..., 1] = 1
    uvs = np.stack([u, v], -1)
    return _mesh(positions.reshape(-1, 3), normals.reshape(-1, 3), uvs.reshape(-1, 2), _grid_indices(n, n))


def cube(size=1.0):
    """A cube with per-face normals (24 vertices)."""
    h = size / 2
    faces = [
        # normal, u axis, v axis
        ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
        ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
        ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
        ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
        ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
        ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
    ]
    positions, normals, uvs, indices = [], [], [], []
    for k, (n, u, v) in enumerate(faces):
        n, u, v = np.array(n), np.array(u), np.array(v)
        for cu, cv in ((0, 0), (1, 0), (1, 1), (0, 1)):
            positions.append((n + (2 * cu - 1) * u + (2 * cv - 1) * v) * h)
            normals.append(n)
            uvs.append((cu, cv))
        b = 4 * k
        indices += [b, b + 1, b + 2, b, b + 2, b + 3]
    return _mesh(positions, normals, uvs, indices)


def sphere(radius=1.0, segments=32, rings=16):
    """A UV sphere."""
    u, v = np.meshgrid(np.linspace(0, 1, segments + 1), np.linspace(0, 1, rings + 1), indexing="ij")
    theta = u * 2 * np.pi
    phi = v * np.pi
    normals = np.stack([np.sin(phi) * np.sin(theta), np.cos(phi), np.sin(phi) * np.cos(theta)], -1)
    uvs = np.stack([u, 1 - v], -1)
    return _mesh(
        (normals * radius).reshape(-1, 3),
        normals.reshape(-1, 3),
        uvs.reshape(-1, 2),
        _grid_indices(segments, rings)[::-1],
    )


def torus(radius=1.0, tube=0.35, segments=48, sides=24):
    """A torus around the Y axis."""
    u, v = np.meshgrid(np.linspace(0, 1, segments + 1), np.linspace(0, 1, sides + 1), indexing="ij")
    a = u * 2 * np.pi
    b = v * 2 * np.pi
    center = np.stack([np.cos(a), np.zeros_like(a), np.sin(a)], -1) * radius
    normals = np.stack([np.cos(b) * np.cos(a), np.sin(b), np.cos(b) * np.sin(a)], -1)
    positions = center + tube * normals
    uvs = np.stack([u, v], -1)
    return _mesh(positions.reshape(-1, 3), normals.reshape(-1, 3), uvs.reshape(-1, 2), _grid_indices(segments, sides)[::-1])


def fullscreen_quad():
    """Two triangles covering clip space, positions only (6, 2)."""
    return np.array([[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]], dtype=np.float32)
