"""Expressions evaluated by the frontend, compared to numpy references."""
import json
import math

import numpy as np
import pytest

from ipyglcanvas import expr as E
from ipyglcanvas.expr import mat4


def perspective(fovy, aspect, near, far):
    f = 1 / math.tan(fovy / 2)
    return np.array(
        [[f / aspect, 0, 0, 0], [0, f, 0, 0], [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]]
    )


def look_at(eye, target, up):
    eye, target, up = map(np.asarray, (eye, target, up))
    z = eye - target
    z = z / np.linalg.norm(z)
    x = np.cross(up, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = x, y, z
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]])


@pytest.fixture
def evaluate(bridge):
    def run(e, env=None):
        env = {"time": 0.0, "dt": 0.0, "frame": 0, "width": 200, "height": 100, "aspect": 2.0,
               "mouse": [0, 0], "pmouse": [0, 0], "mouse_down": 0, "vars": {}, "orbit": {}, **(env or {})}
        out = bridge.page.evaluate(
            "([t, env]) => { const v = compileExpr(t, new Set())(env); return typeof v === 'number' ? v : Array.from(v); }",
            [json.loads(json.dumps(E._encode(e))), env],
        )
        return np.asarray(out)

    return run


def as_mat(flat):
    n = int(round(math.sqrt(len(flat))))
    return np.asarray(flat).reshape(n, n).T  # column-major -> math


def test_matrices(evaluate):
    t = 0.7
    e = mat4.perspective(0.9, None, 0.1, 50) @ mat4.look_at([1, 2, 3], [0, 0.5, 0]) @ mat4.rotate_y(E.time)
    ref = perspective(0.9, 2.0, 0.1, 50) @ look_at([1, 2, 3], [0, 0.5, 0], [0, 1, 0]) @ rot_y(t)
    np.testing.assert_allclose(as_mat(evaluate(e, {"time": t})), ref, rtol=1e-5, atol=1e-5)


def test_numpy_matrix_constants_and_inverse(evaluate):
    rng = np.random.default_rng(0)
    m = rng.normal(size=(4, 4))
    np.testing.assert_allclose(as_mat(evaluate(mat4.inverse(E.const(m)))), np.linalg.inv(m), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(as_mat(evaluate(m @ mat4.identity())), m, rtol=1e-6, atol=1e-6)
    nm = as_mat(evaluate(mat4.normal_matrix(E.const(m))))
    np.testing.assert_allclose(nm, np.linalg.inv(m)[:3, :3].T, rtol=1e-4, atol=1e-4)
    v = evaluate(E.const(m) @ E.vec(1, 2, 3, 1))
    np.testing.assert_allclose(v, m @ [1, 2, 3, 1], rtol=1e-5)


def test_scalar_vector_ops(evaluate):
    assert evaluate(E.time * 2 + 1, {"time": 3}) == pytest.approx(7)
    np.testing.assert_allclose(evaluate(E.vec(1, 2, 3) * 2 - E.vec(0, 1, 0)), [2, 3, 6])
    assert evaluate(E.vec(1, 2, 3, 4).zy.x) == 3
    np.testing.assert_allclose(evaluate(E.vec(5, 6, 7)[1:]), [6, 7])
    assert evaluate(E.clamp(E.var("x", 5), 0, 1)) == 1
    assert evaluate(E.var("x"), {"vars": {"x": 0.25}}) == 0.25
    assert evaluate(E.select(E.time > 1, 10, 20), {"time": 2}) == 10
    np.testing.assert_allclose(evaluate(E.cross([1, 0, 0], [0, 1, 0])), [0, 0, 1])
    assert evaluate(E.length(E.vec(3, 4))) == pytest.approx(5)
    np.testing.assert_allclose(evaluate(E.hsv(0.0)), [1, 0, 0], atol=1e-6)
    assert evaluate((E.time % 1.0), {"time": -0.25}) == pytest.approx(0.75)


def test_keyframes(evaluate):
    kf = E.keyframes([0, 1, 3], [0, 10, 30])
    assert evaluate(kf, {"time": 0.5}) == pytest.approx(5)
    assert evaluate(kf, {"time": 2}) == pytest.approx(20)
    assert evaluate(kf, {"time": 9}) == pytest.approx(30)
    loop = E.keyframes([0, 1, 2], [[0, 0], [1, 2], [0, 0]], loop=True)
    np.testing.assert_allclose(evaluate(loop, {"time": 2.5}), [0.5, 1])
    step = E.keyframes([0, 1], [1, 2], interpolation="step")
    assert evaluate(step, {"time": 0.9}) == 1
