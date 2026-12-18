// ipyglcanvas frontend: executes WebGL2 commands recorded in Python, and runs
// frame programs (command lists with expressions) on every animation frame.

const DTYPES = {
  float32: Float32Array,
  int8: Int8Array,
  uint8: Uint8Array,
  int16: Int16Array,
  uint16: Uint16Array,
  int32: Int32Array,
  uint32: Uint32Array,
};

function viewOf(buf) {
  if (buf instanceof ArrayBuffer) return { ab: buf, off: 0, len: buf.byteLength };
  return { ab: buf.buffer, off: buf.byteOffset, len: buf.byteLength };
}

function typed(buf, Ctor) {
  let { ab, off, len } = viewOf(buf);
  if (off % Ctor.BYTES_PER_ELEMENT !== 0) {
    const copy = new Uint8Array(len);
    copy.set(new Uint8Array(ab, off, len));
    ab = copy.buffer;
    off = 0;
  }
  return new Ctor(ab, off, Math.floor(len / Ctor.BYTES_PER_ELEMENT));
}

function camel(name) {
  return name.replace(/_([23])d(?=_|$)/g, "$1D").replace(/_([a-z0-9])/g, (_, c) => c.toUpperCase());
}

let viewCounter = 0;

// ---------------------------------------------------------------------------
// Expressions

function isNum(v) {
  return typeof v === "number";
}

function unary(f) {
  return (a) => {
    if (isNum(a)) return f(a);
    const o = new Float32Array(a.length);
    for (let i = 0; i < a.length; i++) o[i] = f(a[i]);
    return o;
  };
}

function binary(f) {
  return (a, b) => {
    if (isNum(a)) {
      if (isNum(b)) return f(a, b);
      const o = new Float32Array(b.length);
      for (let i = 0; i < b.length; i++) o[i] = f(a, b[i]);
      return o;
    }
    if (isNum(b)) {
      const o = new Float32Array(a.length);
      for (let i = 0; i < a.length; i++) o[i] = f(a[i], b);
      return o;
    }
    const n = Math.min(a.length, b.length);
    const o = new Float32Array(n);
    for (let i = 0; i < n; i++) o[i] = f(a[i], b[i]);
    return o;
  };
}

function ternary(f) {
  return (a, b, c) => {
    if (isNum(a) && isNum(b) && isNum(c)) return f(a, b, c);
    const n = Math.min(
      isNum(a) ? Infinity : a.length,
      isNum(b) ? Infinity : b.length,
      isNum(c) ? Infinity : c.length
    );
    const o = new Float32Array(n);
    for (let i = 0; i < n; i++)
      o[i] = f(isNum(a) ? a : a[i], isNum(b) ? b : b[i], isNum(c) ? c : c[i]);
    return o;
  };
}

const fract = (x) => x - Math.floor(x);
const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);
const smooth = (e0, e1, x) => {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
};

function asArray(v) {
  return isNum(v) ? [v] : v;
}

function dot(a, b) {
  a = asArray(a);
  b = asArray(b);
  let s = 0;
  for (let i = 0; i < Math.min(a.length, b.length); i++) s += a[i] * b[i];
  return s;
}

function normalize(a) {
  if (isNum(a)) return Math.sign(a);
  const l = Math.hypot(...a) || 1;
  return a.map((x) => x / l);
}

function cross(a, b) {
  return new Float32Array([
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ]);
}

function identity4() {
  const o = new Float32Array(16);
  o[0] = o[5] = o[10] = o[15] = 1;
  return o;
}

function matSize(len) {
  return len === 16 ? 4 : len === 9 ? 3 : len === 4 ? 2 : 0;
}

function matmul(a, b) {
  if (isNum(a) || isNum(b)) return binary((x, y) => x * y)(a, b);
  const n = matSize(a.length);
  if (!n) throw new Error(`matmul: left operand is not a matrix (${a.length})`);
  if (b.length === n * n) {
    const o = new Float32Array(n * n);
    for (let c = 0; c < n; c++)
      for (let r = 0; r < n; r++) {
        let s = 0;
        for (let k = 0; k < n; k++) s += a[k * n + r] * b[c * n + k];
        o[c * n + r] = s;
      }
    return o;
  }
  if (b.length === n || b.length === n - 1) {
    const v = b.length === n ? b : [...b, 1];
    const o = new Float32Array(n);
    for (let r = 0; r < n; r++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += a[k * n + r] * v[k];
      o[r] = s;
    }
    return b.length === n ? o : o.subarray(0, n - 1);
  }
  throw new Error(`matmul: incompatible sizes ${a.length} and ${b.length}`);
}

function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2);
  const o = new Float32Array(16);
  o[0] = f / aspect;
  o[5] = f;
  o[11] = -1;
  if (far !== Infinity) {
    const nf = 1 / (near - far);
    o[10] = (far + near) * nf;
    o[14] = 2 * far * near * nf;
  } else {
    o[10] = -1;
    o[14] = -2 * near;
  }
  return o;
}

function ortho(l, r, b, t, n, f) {
  const lr = 1 / (l - r),
    bt = 1 / (b - t),
    nf = 1 / (n - f);
  const o = new Float32Array(16);
  o[0] = -2 * lr;
  o[5] = -2 * bt;
  o[10] = 2 * nf;
  o[12] = (l + r) * lr;
  o[13] = (t + b) * bt;
  o[14] = (f + n) * nf;
  o[15] = 1;
  return o;
}

function lookAt(eye, center, up) {
  let z = normalize([eye[0] - center[0], eye[1] - center[1], eye[2] - center[2]]);
  let x = cross(up, z);
  if (Math.hypot(...x) < 1e-9) x = cross([0, 0, 1], z);
  x = normalize(x);
  const y = cross(z, x);
  return new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -dot(x, eye), -dot(y, eye), -dot(z, eye), 1,
  ]);
}

function rotate(angle, axis) {
  const [x, y, z] = normalize(axis);
  const c = Math.cos(angle),
    s = Math.sin(angle),
    t = 1 - c;
  return new Float32Array([
    x * x * t + c, y * x * t + z * s, z * x * t - y * s, 0,
    x * y * t - z * s, y * y * t + c, z * y * t + x * s, 0,
    x * z * t + y * s, y * z * t - x * s, z * z * t + c, 0,
    0, 0, 0, 1,
  ]);
}

function invert4(a) {
  const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = a;
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10, b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30, b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!det) return new Float32Array(16);
  det = 1 / det;
  return new Float32Array([
    (a11 * b11 - a12 * b10 + a13 * b09) * det,
    (a02 * b10 - a01 * b11 - a03 * b09) * det,
    (a31 * b05 - a32 * b04 + a33 * b03) * det,
    (a22 * b04 - a21 * b05 - a23 * b03) * det,
    (a12 * b08 - a10 * b11 - a13 * b07) * det,
    (a00 * b11 - a02 * b08 + a03 * b07) * det,
    (a32 * b02 - a30 * b05 - a33 * b01) * det,
    (a20 * b05 - a22 * b02 + a23 * b01) * det,
    (a10 * b10 - a11 * b08 + a13 * b06) * det,
    (a01 * b08 - a00 * b10 - a03 * b06) * det,
    (a30 * b04 - a31 * b02 + a33 * b00) * det,
    (a21 * b02 - a20 * b04 - a23 * b00) * det,
    (a11 * b07 - a10 * b09 - a12 * b06) * det,
    (a00 * b09 - a01 * b07 + a02 * b06) * det,
    (a31 * b01 - a30 * b03 - a32 * b00) * det,
    (a20 * b03 - a21 * b01 + a22 * b00) * det,
  ]);
}

function transpose(a) {
  const n = matSize(a.length);
  const o = new Float32Array(a.length);
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) o[c * n + r] = a[r * n + c];
  return o;
}

function normalMatrix(m) {
  const inv = invert4(m);
  // upper 3x3 of the inverse, transposed
  return new Float32Array([
    inv[0], inv[4], inv[8],
    inv[1], inv[5], inv[9],
    inv[2], inv[6], inv[10],
  ]);
}

function hsv(h, s, v) {
  const out = new Float32Array(3);
  const offs = [0, 2 / 3, 1 / 3];
  for (let i = 0; i < 3; i++) {
    const k = clamp(Math.abs(fract(h + offs[i]) * 6 - 3) - 1, 0, 1);
    out[i] = v * (1 + (k - 1) * s);
  }
  return out;
}

function concat(values) {
  let n = 0;
  for (const v of values) n += isNum(v) ? 1 : v.length;
  if (n === 1) return isNum(values[0]) ? values[0] : values[0][0];
  const o = new Float32Array(n);
  let i = 0;
  for (const v of values) {
    if (isNum(v)) o[i++] = v;
    else {
      o.set(v, i);
      i += v.length;
    }
  }
  return o;
}

const FUNCS = {
  add: binary((a, b) => a + b),
  sub: binary((a, b) => a - b),
  mul: binary((a, b) => a * b),
  div: binary((a, b) => a / b),
  mod: binary((a, b) => a - b * Math.floor(a / b)),
  pow: binary(Math.pow),
  min: binary(Math.min),
  max: binary(Math.max),
  atan2: binary(Math.atan2),
  step: binary((e, x) => (x < e ? 0 : 1)),
  lt: binary((a, b) => (a < b ? 1 : 0)),
  le: binary((a, b) => (a <= b ? 1 : 0)),
  neg: unary((a) => -a),
  abs: unary(Math.abs),
  sin: unary(Math.sin),
  cos: unary(Math.cos),
  tan: unary(Math.tan),
  asin: unary(Math.asin),
  acos: unary(Math.acos),
  atan: unary(Math.atan),
  sqrt: unary(Math.sqrt),
  exp: unary(Math.exp),
  log: unary(Math.log),
  floor: unary(Math.floor),
  ceil: unary(Math.ceil),
  round: unary(Math.round),
  fract: unary(fract),
  sign: unary(Math.sign),
  clamp: ternary(clamp),
  mix: ternary((a, b, t) => a + (b - a) * t),
  smoothstep: ternary(smooth),
  select: (c, a, b) => (isNum(c) ? (c > 0 ? a : b) : ternary((cc, x, y) => (cc > 0 ? x : y))(c, a, b)),
  length: (a) => (isNum(a) ? Math.abs(a) : Math.hypot(...a)),
  normalize: (a) => normalize(a),
  dot: dot,
  cross: cross,
  matmul: matmul,
  hsv: hsv,
  mat4_identity: identity4,
  perspective: perspective,
  ortho: ortho,
  look_at: lookAt,
  translate: (v) => {
    const o = identity4();
    o[12] = v[0];
    o[13] = v[1];
    o[14] = v[2] || 0;
    return o;
  },
  scale: (v) => {
    const o = identity4();
    if (isNum(v)) o[0] = o[5] = o[10] = v;
    else {
      o[0] = v[0];
      o[5] = v[1];
      o[10] = v.length > 2 ? v[2] : 1;
    }
    return o;
  },
  rotate: rotate,
  inverse: invert4,
  transpose: transpose,
  normal_matrix: normalMatrix,
};

const TIME_INPUTS = new Set(["time", "dt", "frame"]);

// Compile an expression tree into a closure `(env) => value`.
// `deps` collects the inputs the expression depends on.
function compileExpr(tree, deps) {
  if (isNum(tree)) return () => tree;
  const [op, ...args] = tree;
  switch (op) {
    case "c": {
      const v = args[0].length === 1 ? args[0][0] : new Float32Array(args[0]);
      return () => v;
    }
    case "time":
    case "dt":
    case "frame":
    case "width":
    case "height":
    case "aspect":
    case "mouse":
    case "pmouse":
    case "mouse_down":
      deps.add(op);
      return (env) => env[op];
    case "var": {
      const name = args[0];
      const dflt = compileExpr(args[1], deps);
      deps.add("var");
      return (env) => {
        const v = env.vars[name];
        return v === undefined ? dflt(env) : v;
      };
    }
    case "orbit": {
      const what = args[0];
      deps.add("orbit");
      return (env) => env.orbit[what];
    }
    case "idx": {
      const v = compileExpr(args[0], deps);
      const i = args[1];
      return (env) => {
        const x = v(env);
        return isNum(x) ? x : x[i];
      };
    }
    case "swz": {
      const v = compileExpr(args[0], deps);
      const idx = args[1];
      return (env) => {
        const x = v(env);
        if (isNum(x)) return idx.length === 1 ? x : new Float32Array(idx.map(() => x));
        return idx.length === 1 ? x[idx[0]] : new Float32Array(idx.map((i) => x[i]));
      };
    }
    case "slice": {
      const v = compileExpr(args[0], deps);
      const [start, stop, step] = args.slice(1);
      return (env) => {
        const x = asArray(v(env));
        const n = x.length;
        const norm = (i, d) => (i === null ? d : i < 0 ? Math.max(0, n + i) : Math.min(i, n));
        const out = [];
        if (step > 0) for (let i = norm(start, 0); i < norm(stop, n); i += step) out.push(x[i]);
        else for (let i = start === null ? n - 1 : norm(start, 0); i > (stop === null ? -1 : norm(stop, 0)); i += step) out.push(x[i]);
        return out.length === 1 ? out[0] : new Float32Array(out);
      };
    }
    case "vec": {
      const parts = args.map((a) => compileExpr(a, deps));
      return (env) => concat(parts.map((p) => p(env)));
    }
    case "kf": {
      const t = compileExpr(args[0], deps);
      const times = args[1];
      const values = args[2].map((a) => compileExpr(a, deps));
      const mode = args[3];
      const loop = args[4];
      const t0 = times[0],
        tn = times[times.length - 1];
      const mix = FUNCS.mix;
      return (env) => {
        let x = t(env);
        if (loop && tn > t0) x = t0 + ((((x - t0) % (tn - t0)) + (tn - t0)) % (tn - t0));
        if (x <= t0) return values[0](env);
        if (x >= tn) return values[values.length - 1](env);
        let i = 0;
        while (i < times.length - 2 && x >= times[i + 1]) i++;
        const a = values[i](env);
        if (mode === 1) return a;
        let w = (x - times[i]) / (times[i + 1] - times[i]);
        if (mode === 2) w = w * w * (3 - 2 * w);
        return mix(a, values[i + 1](env), w);
      };
    }
    default: {
      const f = FUNCS[op];
      if (!f) throw new Error(`Unknown expression operation "${op}"`);
      const fargs = args.map((a) => compileExpr(a, deps));
      switch (fargs.length) {
        case 0:
          return () => f();
        case 1: {
          const [a] = fargs;
          return (env) => f(a(env));
        }
        case 2: {
          const [a, b] = fargs;
          return (env) => f(a(env), b(env));
        }
        case 3: {
          const [a, b, c] = fargs;
          return (env) => f(a(env), b(env), c(env));
        }
        default:
          return (env) => f(...fargs.map((g) => g(env)));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// The view

class GLView {
  constructor(model, el) {
    this.model = model;
    this.el = el;
    this.id = `view-${Date.now().toString(36)}-${viewCounter++}`;
    this.ready = false;
    this.objects = new Map();
    this.uniformInfo = new WeakMap();
    this.attribCache = new WeakMap();
    this.frame = null;
    this.mode = "immediate";
    this.shadow = new Map();
    this.restorers = new Map();
    this.touched = new Set();
    this.currentProgram = null;
    this.dirty = true;
    this.raf = null;
    this.lastNow = null;
    this.env = {
      time: 0,
      dt: 0,
      frame: 0,
      width: 1,
      height: 1,
      aspect: 1,
      mouse: new Float32Array([0, 0]),
      pmouse: new Float32Array([0, 0]),
      mouse_down: 0,
      vars: {},
      orbit: {},
    };
    this.pythonVars = {};
    this.linkedVars = {};
    this.linkCleanups = [];
    this.disposers = [];
    this.errorLines = [];
    this.fpsFrames = 0;
    this.fpsStart = performance.now();

    this.buildDom();
    this.createContext();
    this.setupInputs();
    this.syncVars();
    this.setupLinks();
    this.setupCamera();

    const onMsg = (msg, buffers) => this.onMessage(msg, buffers || []);
    model.on("msg:custom", onMsg);
    this.disposers.push(() => model.off("msg:custom", onMsg));
    this.listen("change:width change:height", () => this.resize());
    this.listen("change:variables", () => this.syncVars());
    this.listen("change:_widget_links", () => this.setupLinks());
    this.listen("change:camera", () => this.setupCamera());
    this.listen("change:_listeners", () => this.queueCameraEvent());
    this.listen("change:playing change:render_mode", () => {
      this.lastNow = null;
      this.schedule();
    });
    this.listen("change:show_fps", () => {
      this.fps.style.display = model.get("show_fps") ? "block" : "none";
    });

    model.send({ type: "ready", view: this.id });
  }

  listen(events, cb) {
    for (const ev of events.split(" ")) {
      this.model.on(ev, cb);
      this.disposers.push(() => this.model.off(ev, cb));
    }
  }

  buildDom() {
    const root = document.createElement("div");
    root.style.position = "relative";
    root.style.display = "inline-block";
    root.style.lineHeight = "0";
    const canvas = document.createElement("canvas");
    canvas.tabIndex = 0;
    canvas.style.outline = "none";
    canvas.style.maxWidth = "100%";
    canvas.style.touchAction = "none";
    root.appendChild(canvas);
    const overlay = document.createElement("pre");
    Object.assign(overlay.style, {
      position: "absolute",
      left: "0",
      right: "0",
      bottom: "0",
      margin: "0",
      maxHeight: "60%",
      overflow: "auto",
      padding: "6px 8px",
      font: "12px/1.4 monospace",
      color: "#ffd7d7",
      background: "rgba(120, 0, 0, 0.85)",
      whiteSpace: "pre-wrap",
      display: "none",
      cursor: "pointer",
    });
    overlay.title = "Click to dismiss";
    overlay.addEventListener("click", () => {
      overlay.style.display = "none";
      this.errorLines = [];
    });
    root.appendChild(overlay);
    const fps = document.createElement("div");
    Object.assign(fps.style, {
      position: "absolute",
      top: "4px",
      left: "4px",
      font: "11px/1.2 monospace",
      color: "#fff",
      background: "rgba(0,0,0,0.5)",
      padding: "2px 4px",
      display: this.model.get("show_fps") ? "block" : "none",
      pointerEvents: "none",
    });
    root.appendChild(fps);
    this.el.appendChild(root);
    this.canvas = canvas;
    this.overlay = overlay;
    this.fps = fps;
  }

  createContext() {
    const attrs = Object.assign(
      { preserveDrawingBuffer: true, antialias: true },
      this.model.get("context_attributes") || {}
    );
    this.canvas.width = this.model.get("width");
    this.canvas.height = this.model.get("height");
    const gl = this.canvas.getContext("webgl2", attrs);
    if (!gl) {
      this.report("WebGL2 is not available in this browser");
      return;
    }
    this.gl = gl;
    this.preserve = !!gl.getContextAttributes().preserveDrawingBuffer;
    for (const ext of ["EXT_color_buffer_float", "OES_texture_float_linear", "EXT_float_blend"])
      gl.getExtension(ext);
    this.updateSize();

    const lost = (e) => {
      e.preventDefault();
      this.ready = false;
      if (this.raf) cancelAnimationFrame(this.raf);
      this.raf = null;
    };
    const restored = () => {
      this.objects.clear();
      this.uniformInfo = new WeakMap();
      this.attribCache = new WeakMap();
      this.shadow.clear();
      this.frame = null;
      this.model.send({ type: "ready", view: this.id });
    };
    this.canvas.addEventListener("webglcontextlost", lost);
    this.canvas.addEventListener("webglcontextrestored", restored);
    this.buildUniformSetters();
  }

  updateSize() {
    const gl = this.gl;
    this.env.width = gl.drawingBufferWidth;
    this.env.height = gl.drawingBufferHeight;
    this.env.aspect = this.env.width / Math.max(1, this.env.height);
  }

  resize() {
    this.canvas.width = this.model.get("width");
    this.canvas.height = this.model.get("height");
    if (!this.gl) return;
    this.updateSize();
    this.gl.viewport(0, 0, this.env.width, this.env.height);
    this.invalidate();
  }

  report(message) {
    console.warn(`ipyglcanvas: ${message}`);
    this.errorLines.push(message);
    if (this.errorLines.length > 30) this.errorLines.shift();
    this.overlay.textContent = this.errorLines.join("\n");
    this.overlay.style.display = "block";
    try {
      this.model.send({ type: "error", message });
    } catch (e) {
      // ignore
    }
  }

  // ------------------------------------------------------------- variables
  syncVars() {
    const vars = this.model.get("variables") || {};
    const out = {};
    for (const [k, v] of Object.entries(vars))
      out[k] = Array.isArray(v) ? (v.length === 1 ? v[0] : new Float32Array(v)) : v;
    this.pythonVars = out;
    this.mergeVars();
  }

  mergeVars() {
    this.env.vars = Object.assign({}, this.pythonVars, this.linkedVars);
    if (this.deps === undefined || this.deps.has("var")) this.invalidate();
  }

  async setupLinks() {
    for (const c of this.linkCleanups) c();
    this.linkCleanups = [];
    this.linkedVars = {};
    const links = this.model.get("_widget_links") || {};
    const manager = this.model.widget_manager;
    for (const [name, [ref, trait]] of Object.entries(links)) {
      if (!manager) {
        this.report("Linking variables to widgets is not supported here");
        break;
      }
      try {
        const other = await manager.get_model(ref.replace(/^IPY_MODEL_/, ""));
        const update = () => {
          const v = other.get(trait);
          this.linkedVars[name] = Array.isArray(v)
            ? new Float32Array(v.map(Number))
            : typeof v === "boolean"
              ? Number(v)
              : Number(v);
          this.mergeVars();
        };
        other.on(`change:${trait}`, update);
        this.linkCleanups.push(() => other.off(`change:${trait}`, update));
        update();
      } catch (e) {
        this.report(`Could not link variable "${name}": ${e}`);
      }
    }
  }

  // ---------------------------------------------------------------- camera
  setupCamera() {
    const cfg = this.model.get("camera");
    this.cameraCfg = cfg && cfg.type === "orbit" ? cfg : null;
    if (this.cameraCfg) {
      this.cam = {
        target: [...cfg.target],
        distance: cfg.distance,
        azimuth: cfg.azimuth,
        elevation: cfg.elevation,
      };
    } else {
      this.cam = { target: [0, 0, 0], distance: 5, azimuth: 0, elevation: 0 };
    }
    this.updateCamera();
  }

  updateCamera() {
    const c = this.cam;
    const lim = Math.PI / 2 - 1e-3;
    c.elevation = clamp(c.elevation, -lim, lim);
    if (this.cameraCfg)
      c.distance = clamp(c.distance, this.cameraCfg.min_distance, this.cameraCfg.max_distance);
    const ce = Math.cos(c.elevation);
    const eye = new Float32Array([
      c.target[0] + c.distance * ce * Math.sin(c.azimuth),
      c.target[1] + c.distance * Math.sin(c.elevation),
      c.target[2] + c.distance * ce * Math.cos(c.azimuth),
    ]);
    this.env.orbit = {
      eye,
      target: new Float32Array(c.target),
      view: lookAt(eye, c.target, [0, 1, 0]),
    };
    if (this.deps === undefined || this.deps.has("orbit")) this.invalidate();
    this.queueCameraEvent();
  }

  // tell the kernel about camera moves, at most once per animation frame
  queueCameraEvent() {
    if (this.cameraQueued || !(this.model.get("_listeners") || []).includes("camera_change")) return;
    this.cameraQueued = requestAnimationFrame(() => {
      this.cameraQueued = null;
      const c = this.cam;
      const o = this.env.orbit;
      this.model.send({
        type: "event",
        event: "camera_change",
        args: [
          {
            eye: Array.from(o.eye),
            target: Array.from(o.target),
            distance: c.distance,
            azimuth: c.azimuth,
            elevation: c.elevation,
            width: this.canvas.width,
            height: this.canvas.height,
          },
        ],
      });
    });
  }

  // ---------------------------------------------------------------- inputs
  setupInputs() {
    const canvas = this.canvas;
    let drag = null;
    let moveQueued = null;
    const pos = (e) => {
      const r = canvas.getBoundingClientRect();
      return [e.clientX - r.left, e.clientY - r.top, r];
    };
    const emit = (event, args) => {
      if ((this.model.get("_listeners") || []).includes(event))
        this.model.send({ type: "event", event, args });
    };
    const updateMouse = (e) => {
      const [x, y, r] = pos(e);
      const sx = canvas.width / Math.max(1, r.width);
      const sy = canvas.height / Math.max(1, r.height);
      this.env.mouse = new Float32Array([x * sx, (r.height - y) * sy]);
      if (this.deps && this.deps.has("mouse")) this.invalidate();
      return [x, y];
    };
    const on = (target, ev, fn, opts) => {
      target.addEventListener(ev, fn, opts);
      this.disposers.push(() => target.removeEventListener(ev, fn, opts));
    };
    on(canvas, "pointerdown", (e) => {
      const [x, y] = updateMouse(e);
      this.env.mouse_down = 1;
      if (this.deps && this.deps.has("mouse_down")) this.invalidate();
      canvas.setPointerCapture(e.pointerId);
      if (this.cameraCfg) {
        drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey || e.button === 1 };
        e.preventDefault();
      }
      emit("mouse_down", [x, y]);
    });
    on(canvas, "pointermove", (e) => {
      const [x, y] = updateMouse(e);
      if (drag && this.cameraCfg) {
        const dx = e.clientX - drag.x,
          dy = e.clientY - drag.y;
        drag.x = e.clientX;
        drag.y = e.clientY;
        const c = this.cam;
        if (drag.pan) {
          const h = canvas.getBoundingClientRect().height || 1;
          const s = (2 * c.distance) / h;
          const v = this.env.orbit.view;
          // camera right and up vectors are the first two rows of the view matrix
          for (let i = 0; i < 3; i++)
            c.target[i] += -dx * s * v[i * 4] + dy * s * v[i * 4 + 1];
        } else {
          c.azimuth -= dx * 0.01;
          c.elevation += dy * 0.01;
        }
        this.updateCamera();
      }
      if (!moveQueued) {
        moveQueued = requestAnimationFrame(() => {
          moveQueued = null;
          emit("mouse_move", [x, y]);
        });
      }
    });
    const up = (e) => {
      const [x, y] = updateMouse(e);
      this.env.mouse_down = 0;
      if (this.deps && this.deps.has("mouse_down")) this.invalidate();
      drag = null;
      emit("mouse_up", [x, y]);
    };
    on(canvas, "pointerup", up);
    on(canvas, "pointercancel", up);
    on(canvas, "contextmenu", (e) => {
      if (this.cameraCfg) e.preventDefault();
    });
    on(
      canvas,
      "wheel",
      (e) => {
        if (this.cameraCfg) {
          e.preventDefault();
          this.cam.distance *= Math.exp(e.deltaY * 0.001);
          this.updateCamera();
        }
        emit("wheel", [e.deltaY]);
      },
      { passive: false }
    );
    on(canvas, "keydown", (e) => emit("key_down", [e.key, e.shiftKey, e.ctrlKey, e.metaKey]));
    on(canvas, "keyup", (e) => emit("key_up", [e.key, e.shiftKey, e.ctrlKey, e.metaKey]));
  }

  // -------------------------------------------------------------- messages
  onMessage(msg, buffers) {
    if (!this.gl) return;
    switch (msg.type) {
      case "replay":
        if (msg.view !== this.id) return;
        this.resetObjects();
        this.execBatch(msg.log, buffers);
        this.setFrame(msg.frame, buffers);
        this.ready = true;
        this.invalidate();
        return;
      case "cmds":
        if (!this.ready) return;
        this.execBatch(msg, buffers);
        this.invalidate();
        return;
      case "frame":
        if (!this.ready) return;
        this.setFrame(msg.frame, buffers);
        this.invalidate();
        return;
      case "reset":
        this.resetObjects();
        this.frame = null;
        this.deps = undefined;
        this.gl.clearColor(0, 0, 0, 0);
        this.gl.clear(this.gl.COLOR_BUFFER_BIT | this.gl.DEPTH_BUFFER_BIT | this.gl.STENCIL_BUFFER_BIT);
        return;
      case "render":
        this.invalidate();
        return;
      case "camera_reset":
        this.setupCamera();
        return;
      case "screenshot":
        if (this.ready) this.screenshot(msg.req);
        return;
      case "read_pixels":
        if (this.ready) this.readPixels(msg);
        return;
    }
  }

  resetObjects() {
    const gl = this.gl;
    for (const obj of this.objects.values()) {
      try {
        if (obj instanceof WebGLBuffer) gl.deleteBuffer(obj);
        else if (obj instanceof WebGLTexture) gl.deleteTexture(obj);
        else if (obj instanceof WebGLProgram) gl.deleteProgram(obj);
        else if (obj instanceof WebGLShader) gl.deleteShader(obj);
        else if (obj instanceof WebGLFramebuffer) gl.deleteFramebuffer(obj);
        else if (obj instanceof WebGLRenderbuffer) gl.deleteRenderbuffer(obj);
        else if (obj instanceof WebGLVertexArrayObject) gl.deleteVertexArray(obj);
        else if (obj instanceof WebGLTransformFeedback) gl.deleteTransformFeedback(obj);
        else if (obj instanceof WebGLSampler) gl.deleteSampler(obj);
        else if (obj instanceof WebGLQuery) gl.deleteQuery(obj);
      } catch (e) {
        // ignore
      }
    }
    this.objects.clear();
    this.shadow.clear();
    this.currentProgram = null;
  }

  // ------------------------------------------------------------- decoding
  decode(arg, buffers, bo) {
    if (arg === null || typeof arg !== "object") return arg;
    if (Array.isArray(arg)) return arg.map((a) => this.decode(a, buffers, bo));
    if ("$o" in arg) {
      const obj = this.objects.get(arg.$o);
      return obj === undefined ? null : obj;
    }
    if ("$b" in arg) return typed(buffers[bo + arg.$b], DTYPES[arg.t]);
    if ("$u" in arg) return this.uniformLocation(arg.$u[0], arg.$u[1]);
    if ("$a" in arg) return this.attribLocation(arg.$a[0], arg.$a[1]);
    if ("$ub" in arg) {
      const p = this.objects.get(arg.$ub[0]);
      return p ? this.gl.getUniformBlockIndex(p, arg.$ub[1]) : -1;
    }
    if ("$e" in arg) return compileExpr(arg.$e, new Set())(this.env);
    if ("$d" in arg) {
      const out = {};
      for (const [k, v] of Object.entries(arg.$d)) out[k] = this.decode(v, buffers, bo);
      return out;
    }
    return arg;
  }

  // like decode, but returns a getter evaluated at each frame
  compileArg(arg, buffers, bo, deps) {
    if (arg !== null && typeof arg === "object" && !Array.isArray(arg)) {
      if ("$o" in arg) {
        const id = arg.$o;
        return () => {
          const obj = this.objects.get(id);
          return obj === undefined ? null : obj;
        };
      }
      if ("$e" in arg) {
        const f = compileExpr(arg.$e, deps);
        return () => f(this.env);
      }
      if ("$u" in arg) {
        const [pid, name] = arg.$u;
        return () => this.uniformLocation(pid, name);
      }
      if ("$a" in arg) {
        const [pid, name] = arg.$a;
        return () => this.attribLocation(pid, name);
      }
    }
    if (Array.isArray(arg) && arg.some((a) => a !== null && typeof a === "object")) {
      const getters = arg.map((a) => this.compileArg(a, buffers, bo, deps));
      return () => getters.map((g) => g());
    }
    const value = this.decode(arg, buffers, bo);
    return () => value;
  }

  uniformLocation(pid, name) {
    const p = this.objects.get(pid);
    if (!p) return null;
    let cache = this.uniformInfo.get(p);
    if (!cache) {
      cache = this.reflectUniforms(p);
    }
    const info = cache[name] || cache[`${name}[0]`];
    if (info) return info.loc;
    if (!(name in cache.__locs)) cache.__locs[name] = this.gl.getUniformLocation(p, name);
    return cache.__locs[name];
  }

  attribLocation(pid, name) {
    const p = this.objects.get(pid);
    if (!p) return -1;
    let cache = this.attribCache.get(p);
    if (!cache) {
      cache = new Map();
      this.attribCache.set(p, cache);
    }
    if (!cache.has(name)) cache.set(name, this.gl.getAttribLocation(p, name));
    return cache.get(name);
  }

  reflectUniforms(p) {
    const gl = this.gl;
    const info = { __locs: {} };
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) || 0;
    for (let i = 0; i < n; i++) {
      const u = gl.getActiveUniform(p, i);
      if (!u) continue;
      const loc = gl.getUniformLocation(p, u.name);
      if (loc === null) continue; // in a uniform block
      const entry = { loc, type: u.type, size: u.size };
      info[u.name] = entry;
      if (u.name.endsWith("[0]")) info[u.name.slice(0, -3)] = entry;
    }
    this.uniformInfo.set(p, info);
    return info;
  }

  buildUniformSetters() {
    const gl = this.gl;
    const f32 = (v) => (v instanceof Float32Array ? v : new Float32Array(isNum(v) ? [v] : v));
    const i32 = (v) => (v instanceof Int32Array ? v : Int32Array.from(isNum(v) ? [v] : v, (x) => Math.round(x)));
    const u32 = (v) => (v instanceof Uint32Array ? v : Uint32Array.from(isNum(v) ? [v] : v, (x) => Math.max(0, Math.round(x))));
    const S = {};
    S[gl.FLOAT] = (l, v) => gl.uniform1fv(l, f32(v));
    S[gl.FLOAT_VEC2] = (l, v) => gl.uniform2fv(l, f32(v));
    S[gl.FLOAT_VEC3] = (l, v) => gl.uniform3fv(l, f32(v));
    S[gl.FLOAT_VEC4] = (l, v) => gl.uniform4fv(l, f32(v));
    S[gl.INT] = S[gl.BOOL] = (l, v) => gl.uniform1iv(l, i32(v));
    S[gl.INT_VEC2] = S[gl.BOOL_VEC2] = (l, v) => gl.uniform2iv(l, i32(v));
    S[gl.INT_VEC3] = S[gl.BOOL_VEC3] = (l, v) => gl.uniform3iv(l, i32(v));
    S[gl.INT_VEC4] = S[gl.BOOL_VEC4] = (l, v) => gl.uniform4iv(l, i32(v));
    S[gl.UNSIGNED_INT] = (l, v) => gl.uniform1uiv(l, u32(v));
    S[gl.UNSIGNED_INT_VEC2] = (l, v) => gl.uniform2uiv(l, u32(v));
    S[gl.UNSIGNED_INT_VEC3] = (l, v) => gl.uniform3uiv(l, u32(v));
    S[gl.UNSIGNED_INT_VEC4] = (l, v) => gl.uniform4uiv(l, u32(v));
    S[gl.FLOAT_MAT2] = (l, v) => gl.uniformMatrix2fv(l, false, f32(v));
    S[gl.FLOAT_MAT3] = (l, v) => gl.uniformMatrix3fv(l, false, f32(v));
    S[gl.FLOAT_MAT4] = (l, v) => gl.uniformMatrix4fv(l, false, f32(v));
    S[gl.FLOAT_MAT2x3] = (l, v) => gl.uniformMatrix2x3fv(l, false, f32(v));
    S[gl.FLOAT_MAT2x4] = (l, v) => gl.uniformMatrix2x4fv(l, false, f32(v));
    S[gl.FLOAT_MAT3x2] = (l, v) => gl.uniformMatrix3x2fv(l, false, f32(v));
    S[gl.FLOAT_MAT3x4] = (l, v) => gl.uniformMatrix3x4fv(l, false, f32(v));
    S[gl.FLOAT_MAT4x2] = (l, v) => gl.uniformMatrix4x2fv(l, false, f32(v));
    S[gl.FLOAT_MAT4x3] = (l, v) => gl.uniformMatrix4x3fv(l, false, f32(v));
    for (const name of [
      "SAMPLER_2D", "SAMPLER_3D", "SAMPLER_CUBE", "SAMPLER_2D_SHADOW", "SAMPLER_2D_ARRAY",
      "SAMPLER_2D_ARRAY_SHADOW", "SAMPLER_CUBE_SHADOW", "INT_SAMPLER_2D", "INT_SAMPLER_3D",
      "INT_SAMPLER_CUBE", "INT_SAMPLER_2D_ARRAY", "UNSIGNED_INT_SAMPLER_2D",
      "UNSIGNED_INT_SAMPLER_3D", "UNSIGNED_INT_SAMPLER_CUBE", "UNSIGNED_INT_SAMPLER_2D_ARRAY",
    ])
      S[gl[name]] = S[gl.INT];
    this.uniformSetters = S;
  }

  // ------------------------------------------------------------- execution
  track(key, value, restore) {
    if (this.mode === "immediate") this.shadow.set(key, value);
    else {
      this.touched.add(key);
      if (!this.restorers.has(key)) this.restorers.set(key, restore);
    }
  }

  restoreState() {
    const gl = this.gl;
    const keys = [...this.touched];
    this.touched.clear();
    // texture units first (they change the active unit), then the rest
    keys.sort((a, b) => (a.startsWith("tex:") ? 0 : 1) - (b.startsWith("tex:") ? 0 : 1));
    for (const key of keys) {
      const value = this.shadow.has(key) ? this.shadow.get(key) : null;
      this.restorers.get(key)(value);
    }
    if (keys.includes("program")) this.currentProgram = this.shadow.get("program") || null;
    if (keys.includes("active") || keys.some((k) => k.startsWith("tex:"))) {
      this.activeUnit = this.shadow.has("active") ? this.shadow.get("active") : gl.TEXTURE0;
      gl.activeTexture(this.activeUnit);
    }
  }

  handler(op) {
    const gl = this.gl;
    const H = this.handlers || (this.handlers = this.buildHandlers());
    if (H[op]) return H[op];
    const fn = gl[camel(op)];
    if (typeof fn !== "function") throw new Error(`Unknown command "${op}"`);
    const bound = fn.bind(gl);
    H[op] = bound;
    return bound;
  }

  buildHandlers() {
    const gl = this.gl;
    const self = this;
    const skipNegative = (f) => (index, ...rest) => {
      if (index === null || index < 0) return;
      f(index, ...rest);
    };
    const asType = (data, type) => {
      if (!data || !ArrayBuffer.isView(data)) return data;
      const C =
        type === gl.FLOAT ? Float32Array
          : type === gl.HALF_FLOAT || type === gl.UNSIGNED_SHORT || type === gl.UNSIGNED_SHORT_5_6_5 ||
            type === gl.UNSIGNED_SHORT_4_4_4_4 || type === gl.UNSIGNED_SHORT_5_5_5_1 ? Uint16Array
          : type === gl.SHORT ? Int16Array
          : type === gl.INT ? Int32Array
          : type === gl.UNSIGNED_INT || type === gl.UNSIGNED_INT_24_8 || type === gl.UNSIGNED_INT_2_10_10_10_REV ||
            type === gl.UNSIGNED_INT_10F_11F_11F_REV || type === gl.UNSIGNED_INT_5_9_9_9_REV ? Uint32Array
          : type === gl.BYTE ? Int8Array
          : Uint8Array;
      return data instanceof C ? data : typed(data, C);
    };
    return {
      create(kind, id, arg) {
        const makers = {
          buffer: () => gl.createBuffer(),
          texture: () => gl.createTexture(),
          shader: () => gl.createShader(arg),
          program: () => gl.createProgram(),
          vertex_array: () => gl.createVertexArray(),
          framebuffer: () => gl.createFramebuffer(),
          renderbuffer: () => gl.createRenderbuffer(),
          transform_feedback: () => gl.createTransformFeedback(),
          sampler: () => gl.createSampler(),
          query: () => gl.createQuery(),
        };
        self.objects.set(id, makers[kind]());
      },
      compile_shader(shader) {
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
          const logText = gl.getShaderInfoLog(shader) || "";
          const src = (gl.getShaderSource(shader) || "").split("\n");
          const kind = gl.getShaderParameter(shader, gl.SHADER_TYPE) === gl.VERTEX_SHADER ? "Vertex" : "Fragment";
          const lines = logText
            .trim()
            .split("\n")
            .map((l) => {
              const m = l.match(/ERROR:\s*\d+:(\d+):/);
              if (m && src[+m[1] - 1] !== undefined) return `${l}\n    ${m[1]} | ${src[+m[1] - 1].trim()}`;
              return l;
            });
          self.report(`${kind} shader compilation failed:\n${lines.join("\n")}`);
        }
      },
      link_program(program) {
        gl.linkProgram(program);
        self.uniformInfo.delete(program);
        self.attribCache.delete(program);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
          const shaders = gl.getAttachedShaders(program) || [];
          const compiled = shaders.every((s) => gl.getShaderParameter(s, gl.COMPILE_STATUS));
          if (compiled) self.report(`Program link failed: ${gl.getProgramInfoLog(program)}`);
        }
      },
      use_program(program) {
        gl.useProgram(program);
        self.currentProgram = program;
        self.track("program", program, (v) => gl.useProgram(v));
      },
      uniform(name, value) {
        const p = self.currentProgram;
        if (!p) throw new Error(`uniform("${name}"): no current program`);
        const info = self.uniformInfo.get(p) || self.reflectUniforms(p);
        const u = info[name];
        if (!u) return; // unknown or optimized out
        const setter = self.uniformSetters[u.type];
        if (!setter) throw new Error(`uniform("${name}"): unsupported type 0x${u.type.toString(16)}`);
        setter(u.loc, value);
      },
      bind_buffer(target, buffer) {
        gl.bindBuffer(target, buffer);
        if (target !== gl.ELEMENT_ARRAY_BUFFER)
          self.track(`buf:${target}`, buffer, (v) => gl.bindBuffer(target, v));
      },
      bind_buffer_base(target, index, buffer) {
        gl.bindBufferBase(target, index, buffer);
        self.track(`buf:${target}`, buffer, (v) => gl.bindBuffer(target, v));
      },
      bind_buffer_range(target, index, buffer, offset, size) {
        gl.bindBufferRange(target, index, buffer, offset, size);
        self.track(`buf:${target}`, buffer, (v) => gl.bindBuffer(target, v));
      },
      bind_vertex_array(vao) {
        gl.bindVertexArray(vao);
        self.track("vao", vao, (v) => gl.bindVertexArray(v));
      },
      active_texture(unit) {
        gl.activeTexture(unit);
        self.activeUnit = unit;
        self.track("active", unit, (v) => gl.activeTexture(v === null ? gl.TEXTURE0 : v));
      },
      bind_texture(target, texture) {
        gl.bindTexture(target, texture);
        const unit = self.activeUnit || gl.TEXTURE0;
        self.track(`tex:${unit}:${target}`, texture, (v) => {
          gl.activeTexture(unit);
          gl.bindTexture(target, v);
        });
      },
      bind_framebuffer(target, fb) {
        gl.bindFramebuffer(target, fb);
        const targets = target === gl.FRAMEBUFFER ? [gl.DRAW_FRAMEBUFFER, gl.READ_FRAMEBUFFER] : [target];
        for (const t of targets) self.track(`fb:${t}`, fb, (v) => gl.bindFramebuffer(t, v));
      },
      bind_renderbuffer(target, rb) {
        gl.bindRenderbuffer(target, rb);
        self.track("rb", rb, (v) => gl.bindRenderbuffer(gl.RENDERBUFFER, v));
      },
      bind_transform_feedback(target, tf) {
        gl.bindTransformFeedback(target, tf);
        self.track("tf", tf, (v) => gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, v));
      },
      bind_sampler(unit, sampler) {
        gl.bindSampler(unit, sampler);
        self.track(`sampler:${unit}`, sampler, (v) => gl.bindSampler(unit, v));
      },
      enable_vertex_attrib_array: skipNegative((i) => gl.enableVertexAttribArray(i)),
      disable_vertex_attrib_array: skipNegative((i) => gl.disableVertexAttribArray(i)),
      vertex_attrib_pointer: skipNegative((i, size, type, norm, stride, offset) =>
        gl.vertexAttribPointer(i, size, type, norm, stride, offset)
      ),
      vertex_attrib_i_pointer: skipNegative((i, size, type, stride, offset) =>
        gl.vertexAttribIPointer(i, size, type, stride, offset)
      ),
      vertex_attrib_divisor: skipNegative((i, d) => gl.vertexAttribDivisor(i, d)),
      buffer_data(target, data, usage) {
        if (Array.isArray(data)) data = new Float32Array(data);
        gl.bufferData(target, data, usage);
      },
      buffer_sub_data(target, offset, data) {
        if (Array.isArray(data)) data = new Float32Array(data);
        gl.bufferSubData(target, offset, data);
      },
      tex_image_2d(target, level, ifmt, w, h, border, fmt, type, data) {
        if (typeof data === "number") gl.texImage2D(target, level, ifmt, w, h, border, fmt, type, data);
        else gl.texImage2D(target, level, ifmt, w, h, border, fmt, type, asType(data, type) || null);
      },
      tex_sub_image_2d(target, level, x, y, w, h, fmt, type, data) {
        if (typeof data === "number") gl.texSubImage2D(target, level, x, y, w, h, fmt, type, data);
        else gl.texSubImage2D(target, level, x, y, w, h, fmt, type, asType(data, type));
      },
      tex_image_3d(target, level, ifmt, w, h, d, border, fmt, type, data) {
        if (typeof data === "number") gl.texImage3D(target, level, ifmt, w, h, d, border, fmt, type, data);
        else gl.texImage3D(target, level, ifmt, w, h, d, border, fmt, type, asType(data, type) || null);
      },
      tex_sub_image_3d(target, level, x, y, z, w, h, d, fmt, type, data) {
        if (typeof data === "number") gl.texSubImage3D(target, level, x, y, z, w, h, d, fmt, type, data);
        else gl.texSubImage3D(target, level, x, y, z, w, h, d, fmt, type, asType(data, type));
      },
      // streamed (not replayed) texture update, leaves all the GL state untouched
      stream_texture(target, texture, level, x, y, z, w, h, d, fmt, type, data) {
        const bindings = {
          [gl.TEXTURE_2D]: gl.TEXTURE_BINDING_2D,
          [gl.TEXTURE_3D]: gl.TEXTURE_BINDING_3D,
          [gl.TEXTURE_2D_ARRAY]: gl.TEXTURE_BINDING_2D_ARRAY,
        };
        const prev = gl.getParameter(bindings[target]);
        const align = gl.getParameter(gl.UNPACK_ALIGNMENT);
        const flip = gl.getParameter(gl.UNPACK_FLIP_Y_WEBGL);
        const premul = gl.getParameter(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL);
        const unpackBuffer = gl.getParameter(gl.PIXEL_UNPACK_BUFFER_BINDING);
        gl.bindTexture(target, texture);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
        if (unpackBuffer) gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
        try {
          data = asType(data, type);
          if (target === gl.TEXTURE_2D) gl.texSubImage2D(target, level, x, y, w, h, fmt, type, data);
          else gl.texSubImage3D(target, level, x, y, z, w, h, d, fmt, type, data);
        } finally {
          gl.bindTexture(target, prev);
          gl.pixelStorei(gl.UNPACK_ALIGNMENT, align);
          gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, flip);
          gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, premul);
          if (unpackBuffer) gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, unpackBuffer);
        }
      },
    };
  }

  // raw-id commands, executed before argument decoding
  execRaw(op, args) {
    if (op === "swap") {
      const a = args[1].$o,
        b = args[2].$o;
      const oa = this.objects.get(a);
      this.objects.set(a, this.objects.get(b));
      this.objects.set(b, oa);
      return true;
    }
    if (op.startsWith("delete_")) {
      const id = args[1] && args[1].$o;
      const obj = this.objects.get(id);
      if (obj) this.gl[camel(op)](obj);
      this.objects.delete(id);
      return true;
    }
    return false;
  }

  exec(cmd, buffers, bo) {
    const op = cmd[0];
    if (this.execRaw(op, cmd)) return;
    const args = new Array(cmd.length - 1);
    for (let i = 1; i < cmd.length; i++) args[i - 1] = this.decode(cmd[i], buffers, bo);
    this.handler(op)(...args);
  }

  checkError(op) {
    const err = this.gl.getError();
    if (err !== this.gl.NO_ERROR) {
      const names = {};
      for (const k of ["INVALID_ENUM", "INVALID_VALUE", "INVALID_OPERATION", "INVALID_FRAMEBUFFER_OPERATION", "OUT_OF_MEMORY", "CONTEXT_LOST_WEBGL"])
        names[this.gl[k]] = k;
      this.report(`${names[err] || err} in ${op}`);
    }
  }

  execBatch(part, buffers) {
    if (!part) return;
    const debug = this.model.get("debug");
    const { cmds, bo } = part;
    for (let i = 0; i < cmds.length; i++) {
      try {
        this.exec(cmds[i], buffers, bo[i]);
        if (debug) this.checkError(cmds[i][0]);
      } catch (e) {
        this.report(`${cmds[i][0]}: ${e.message || e}`);
      }
    }
  }

  setFrame(part, buffers) {
    if (!part) {
      this.frame = null;
      this.deps = undefined;
      return;
    }
    const deps = new Set();
    const steps = [];
    part.cmds.forEach((cmd, i) => {
      const op = cmd[0];
      const bo = part.bo[i];
      if (op === "swap" || op.startsWith("delete_")) {
        steps.push({ op, run: () => this.execRaw(op, cmd) });
        return;
      }
      try {
        const getters = cmd.slice(1).map((a) => this.compileArg(a, buffers, bo, deps));
        const fn = this.handler(op);
        const n = getters.length;
        const args = new Array(n);
        steps.push({
          op,
          run: () => {
            for (let k = 0; k < n; k++) args[k] = getters[k]();
            fn(...args);
          },
        });
      } catch (e) {
        this.report(`frame program, ${op}: ${e.message || e}`);
      }
    });
    this.frame = steps;
    this.deps = deps;
    this.frameErrors = 0;
  }

  // ------------------------------------------------------------- rendering
  continuous() {
    const mode = this.model.get("render_mode");
    if (!this.frame) return false;
    if (mode === "continuous") return true;
    if (mode === "on_demand") return false;
    for (const d of TIME_INPUTS) if (this.deps.has(d)) return true;
    return false;
  }

  invalidate() {
    this.dirty = true;
    this.schedule();
  }

  schedule() {
    if (this.raf || !this.ready || !this.frame) return;
    if (!this.dirty && !(this.model.get("playing") && this.continuous())) return;
    this.raf = requestAnimationFrame((now) => this.tick(now));
  }

  tick(now) {
    this.raf = null;
    if (!this.gl || !this.frame) return;
    const playing = this.model.get("playing");
    const continuous = this.continuous();
    let dt = this.lastNow === null ? 0 : (now - this.lastNow) / 1000;
    if (dt > 0.25) dt = 1 / 60; // tab was hidden
    this.lastNow = now;
    if (playing && continuous) {
      this.env.time += dt;
      this.env.dt = dt;
    } else {
      this.env.dt = 0;
      this.lastNow = null;
    }
    if (this.dirty || (playing && continuous)) this.runFrame();
    this.schedule();
  }

  runFrame() {
    this.dirty = false;
    const debug = this.model.get("debug");
    this.mode = "frame";
    try {
      for (const step of this.frame) {
        try {
          step.run();
          if (debug) this.checkError(`frame program, ${step.op}`);
        } catch (e) {
          if (this.frameErrors++ < 5) this.report(`frame program, ${step.op}: ${e.message || e}`);
        }
      }
    } finally {
      this.mode = "immediate";
      this.restoreState();
    }
    this.env.frame += 1;
    this.env.pmouse = this.env.mouse;
    this.fpsFrames++;
    const now = performance.now();
    if (now - this.fpsStart > 500) {
      this.fps.textContent = `${Math.round((this.fpsFrames * 1000) / (now - this.fpsStart))} fps`;
      this.fpsFrames = 0;
      this.fpsStart = now;
    }
  }

  // -------------------------------------------------------------- readback
  ensureDrawn() {
    if (this.frame && (this.dirty || !this.preserve)) this.runFrame();
  }

  screenshot(req) {
    this.ensureDrawn();
    const url = this.canvas.toDataURL("image/png");
    const bin = atob(url.split(",")[1]);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    this.model.send({ type: "response", req }, undefined, [bytes.buffer]);
  }

  readPixels(msg) {
    const gl = this.gl;
    this.ensureDrawn();
    const { x, y, width, height } = msg;
    const out = new Uint8Array(width * height * 4);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    gl.readPixels(x, y, width, height, gl.RGBA, gl.UNSIGNED_BYTE, out);
    const fb = this.shadow.get(`fb:${gl.READ_FRAMEBUFFER}`);
    if (fb) gl.bindFramebuffer(gl.READ_FRAMEBUFFER, fb);
    this.model.send({ type: "response", req: msg.req, width, height }, undefined, [out.buffer]);
  }

  dispose() {
    if (this.raf) cancelAnimationFrame(this.raf);
    if (this.cameraQueued) cancelAnimationFrame(this.cameraQueued);
    this.raf = null;
    for (const d of this.disposers) d();
    for (const c of this.linkCleanups) c();
    if (this.gl) {
      const ext = this.gl.getExtension("WEBGL_lose_context");
      if (ext) ext.loseContext();
    }
    this.gl = null;
  }
}

function render({ model, el }) {
  const view = new GLView(model, el);
  return () => view.dispose();
}

export default { render };
export { GLView, compileExpr, FUNCS };
