"""Guards against clobbering ipywidgets internals."""
import ipywidgets

import ipyglcanvas


def test_does_not_override_widget_internals():
    own = set(vars(ipyglcanvas.WebGLCanvas)) - {"__init__", "__doc__", "__module__", "send"}
    base = {n for cls in ipywidgets.DOMWidget.__mro__ for n in vars(cls)}
    clobbered = sorted(n for n in own & base if not n.startswith("__") and not n.startswith("_trait"))
    # traits declared on purpose
    allowed = {"_esm", "_all_trait_default_generators", "_descriptors", "_instance_inits", "_static_immutable_initial_values"}
    assert set(clobbered) <= allowed, clobbered


def test_comm_messages_reach_handler():
    gl = ipyglcanvas.WebGLCanvas()
    sent = []
    gl.send = lambda content, buffers=None: sent.append(content)
    # what ipywidgets does with an incoming comm message
    gl._handle_msg({"content": {"data": {"method": "custom", "content": {"type": "ready", "view": "v"}}}, "buffers": []})
    assert sent and sent[-1]["type"] == "replay"
