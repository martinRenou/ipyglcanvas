import base64
import json
import os
import pathlib

import pytest

ROOT = pathlib.Path(__file__).parent
WIDGET_JS = ROOT.parent / "src" / "ipyglcanvas" / "static" / "widget.js"

CHROME = os.environ.get("IPYGLCANVAS_CHROME")
SYNC_KEYS = [
    "width", "height", "playing", "render_mode", "variables", "debug",
    "context_attributes", "show_fps", "camera", "_widget_links", "_listeners",
]


@pytest.fixture(scope="session")
def browser():
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        kwargs = {"args": ["--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--ignore-gpu-blocklist"]}
        if CHROME:
            kwargs["executable_path"] = CHROME
        b = p.chromium.launch(**kwargs)
        yield b
        b.close()


class Bridge:
    """Connects real WebGLCanvas widgets to mock frontend models in a page."""

    def __init__(self, page):
        self.page = page
        self.canvases = {}
        self.errors = []
        page.on("pageerror", lambda e: self.errors.append(str(e)))

    def add(self, canvas):
        mid = canvas.model_id
        self.canvases[mid] = canvas
        state = {k: getattr(canvas, k) for k in SYNC_KEYS}
        self.page.evaluate("([id, s]) => createModel(id, s)", [mid, state])

        def send(content, buffers=None):
            bufs = [base64.b64encode(bytes(b)).decode() for b in (buffers or [])]
            self.page.evaluate(
                "([id, c, b]) => deliver(id, c, b)", [mid, json.dumps(content), bufs]
            )
            self.pump()

        canvas.send = send

        def on_change(change):
            self.page.evaluate(
                "([id, k, v]) => models[id].set(k, v)", [mid, change["name"], change["new"]]
            )

        canvas.observe(on_change, names=SYNC_KEYS)
        return canvas

    def render(self, canvas):
        idx = self.page.evaluate("(id) => renderView(id)", canvas.model_id)
        self.pump()
        return idx

    def pump(self):
        """Deliver frontend -> kernel messages until there are none left."""
        while True:
            msgs = self.page.evaluate("() => drain()")
            if not msgs:
                return
            for mid, content, bufs in msgs:
                content = json.loads(content)
                buffers = [memoryview(base64.b64decode(b)) for b in bufs]
                c = self.canvases[mid]
                # through the real ipywidgets comm handler
                c._handle_msg(
                    {"content": {"data": {"method": "custom", "content": content}}, "buffers": buffers}
                )

    def frames(self, n=2):
        self.page.evaluate("(n) => frames(n)", n)
        self.pump()

    def pixel(self, view, x, y):
        return self.page.evaluate("([v, x, y]) => pixel(v, x, y)", [view, x, y])

    def overlay(self, view):
        return self.page.evaluate("(v) => overlay(v)", view)


@pytest.fixture
def bridge(browser):
    page = browser.new_page()
    page.route(
        "http://ipyglcanvas.test/**",
        lambda route: route.fulfill(
            body=(WIDGET_JS if route.request.url.endswith("widget.js") else ROOT / "harness.html").read_bytes(),
            content_type="text/javascript" if route.request.url.endswith(".js") else "text/html",
        ),
    )
    page.goto("http://ipyglcanvas.test/index.html")
    page.wait_for_function("() => window.harnessReady === true")
    b = Bridge(page)
    yield b
    assert not b.errors, b.errors
    page.close()
