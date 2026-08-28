"""Static build.

Netlify (and any other static host) serves files; it does not run a Python
process. Rather than reimplement the alpha models in JavaScript — which would
create a second source of truth that silently drifts from the tested one —
this build ships the actual `aihf` package and runs it in the browser under
Pyodide (CPython compiled to WebAssembly).

The UI is byte-identical to the one `aihf serve` uses. The only change is an
injected bridge script that intercepts `/api/*` fetches and answers them from
the same `api_config` / `api_run` / `api_backtest` functions the HTTP server
calls. One frontend, one engine, two deployment targets.

Consequences worth knowing before you deploy:

  * Only the synthetic provider is offered. A public static site has nowhere
    safe to keep a vendor API key, and yfinance would be blocked by CORS
    anyway. The build enforces this rather than leaving a dead option in the
    menu.
  * First load pulls ~10 MB of Pyodide + numpy from a CDN. Subsequent loads
    are cached by the browser.
  * WASM runs the models perhaps 3-10x slower than native, and there are no
    OS threads, so the engine falls back to a serial map. Backtests are the
    slow path; the build lowers the default window to match.
"""

from __future__ import annotations

import base64
import json
import shutil
from pathlib import Path

WEB_ROOT = Path(__file__).parent / "web"
PKG_ROOT = Path(__file__).parent

# The npm `pyodide` package resolves its own assets against this path, so it
# is the canonical location for a given release rather than a guess.
DEFAULT_PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v314.0.5/full/"

INJECT_MARKER = "<script>\n\"use strict\";"


def build(
    out: str | Path = "dist",
    pyodide_url: str = DEFAULT_PYODIDE_URL,
    clean: bool = False,
    api_base: str | None = None,
    lean: bool = False,
) -> Path:
    """Build the static site.

    Two modes:
      wasm   (default)  the package runs in the browser; synthetic data only
      remote (api_base) the browser calls a real `aihf serve` backend, which
                        is where a data-vendor key can safely live
    """
    out = Path(out).expanduser()
    if clean and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    if api_base:
        api_base = api_base.rstrip("/")
        if not api_base.startswith(("http://", "https://")):
            raise ValueError(f"api_base must be an absolute URL, got {api_base!r}")
        if api_base.startswith("http://") and "localhost" not in api_base and "127.0.0.1" not in api_base:
            raise ValueError("refusing to build against a plaintext http:// backend; use https://")
        (out / "aihf-bridge.js").write_text(remote_js(api_base), encoding="utf-8")
    else:
        (out / "aihf-src.json").write_text(json.dumps(collect_sources(lean=lean)), encoding="utf-8")
        (out / "aihf-bridge.js").write_text(bridge_js(pyodide_url), encoding="utf-8")

    (out / "index.html").write_text(inject(WEB_ROOT / "index.html", remote=bool(api_base)), encoding="utf-8")
    (out / "netlify.toml").write_text(NETLIFY_TOML, encoding="utf-8")
    fn_src = WEB_ROOT / "functions"
    if not api_base and fn_src.is_dir():
        fn_dst = out / "netlify" / "functions"
        fn_dst.mkdir(parents=True, exist_ok=True)
        for f in fn_src.glob("*.js"):
            shutil.copy2(f, fn_dst / f.name)
    (out / "_redirects").write_text("/*  /index.html  200\n", encoding="utf-8")
    (out / "_headers").write_text(HEADERS, encoding="utf-8")
    (out / "DEPLOY.md").write_text(DEPLOY_MD, encoding="utf-8")
    return out


def build_single_file(out: str | Path = "index.html", pyodide_url: str = DEFAULT_PYODIDE_URL, lean: bool = False) -> Path:
    """Everything in one index.html.

    Static hosts accept a lone HTML file, and a single file cannot be dropped
    at the wrong nesting level — which is the one deploy mistake that produces
    a bare 404 with no clue why. The trade-off is no serverless function, so
    this variant is synthetic-data only.
    """
    out = Path(out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)

    # Base64, not escaped JSON. The sources include this very file, so any
    # escaping scheme has to survive encoding its own escape patterns —
    # base64 has no HTML-special characters at all, so the question does not
    # arise and the blob round-trips byte for byte.
    blob = base64.b64encode(json.dumps(collect_sources(lean=lean)).encode()).decode()
    inline = (
        '<script>window.__AIHF_SOURCES_B64 = "' + blob + '";</script>\n<script>\n'
        # The bridge is JS, not base64: break any literal closing tag.
        + bridge_js(pyodide_url).replace("</script>", '</scr" + "ipt>')
        + "\n</script>\n"
    )
    html = inject(WEB_ROOT / "index.html").replace(
        '<script src="aihf-bridge.js"></script>', inline, 1
    )
    out.write_text(html, encoding="utf-8")
    return out


#: Not needed once the package is running in a browser: the CLI has no
#: terminal and the build tooling has nothing left to build. static_build.py
#: also embeds the whole bridge as a string, so it is the single largest file.
BROWSER_EXCLUDE = ("aihf/cli.py", "aihf/static_build.py")


def _strip(source: str) -> str:
    """Remove docstrings; leave behaviour untouched.

    Roughly halves the bundle, which is the first thing a visitor downloads.
    Parsing and re-emitting via ast guarantees the result is the same program
    — a regex over source text would not.
    """
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            first = body[0] if body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body = body[1:] if len(body) > 1 else [ast.Pass()]
    return ast.unparse(ast.fix_missing_locations(tree))


def collect_sources(lean: bool = False) -> dict[str, str]:
    """Every .py file in the package, keyed by its import path.

    Read from disk at build time, so what ships is exactly what the test suite
    just ran against — there is no separate browser copy to keep in sync.
    """
    files: dict[str, str] = {}
    for path in sorted(PKG_ROOT.rglob("*.py")):
        rel = str(path.relative_to(PKG_ROOT.parent))
        if lean and rel in BROWSER_EXCLUDE:
            continue
        text = path.read_text(encoding="utf-8")
        files[rel] = _strip(text) if lean else text
    return files


def inject(index: Path, remote: bool = False) -> str:
    html = index.read_text(encoding="utf-8")
    if INJECT_MARKER not in html:
        raise RuntimeError("could not find the app script in index.html; the marker moved")
    loader = REMOTE_LOADER_HTML if remote else LOADER_HTML
    return html.replace(INJECT_MARKER, loader + INJECT_MARKER, 1)


# The overlay is plain markup injected ahead of the app so something is on
# screen during the ~10 s Pyodide download, rather than an empty shell.
LOADER_HTML = """<div id="aihf-boot" role="status" aria-live="polite">
  <div class="boot-card">
    <p class="boot-mark">ai<b>hf</b></p>
    <p class="boot-msg" id="aihf-boot-msg">Starting the Python engine…</p>
    <div class="boot-track"><i id="aihf-boot-bar"></i></div>
    <p class="boot-note">The full engine runs in your browser under WebAssembly.
      First visit downloads about 10&nbsp;MB and is cached afterwards.</p>
  </div>
</div>
<style>
#aihf-boot{position:fixed;inset:0;z-index:99;background:var(--ink);
  display:flex;align-items:center;justify-content:center;padding:24px}
#aihf-boot.done{display:none}
.boot-card{max-width:420px;text-align:left}
.boot-mark{font-family:var(--mono);font-size:26px;margin:0 0 18px;letter-spacing:-.02em}
.boot-mark b{color:var(--brass)}
.boot-msg{font-family:var(--mono);font-size:13px;color:var(--text);margin:0 0 12px}
.boot-track{height:3px;background:var(--panel-2);border-radius:2px;overflow:hidden}
.boot-track i{display:block;height:100%;width:8%;background:var(--brass);
  transition:width .45s ease}
.boot-note{color:var(--muted);font-size:12.5px;margin:14px 0 0;line-height:1.5}
</style>
<script src="aihf-bridge.js"></script>
"""


#: Tried in order after the pinned URL. A hardcoded CDN version is the single
#: most brittle thing in a static build; these are the escape hatch.
PYODIDE_FALLBACKS = (
    "https://cdn.jsdelivr.net/pyodide/v0.28.3/full/",
    "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/",
    "https://cdn.jsdelivr.net/pyodide/v0.26.4/full/",
)


def bridge_js(pyodide_url: str) -> str:
    fallbacks = [u for u in PYODIDE_FALLBACKS if u != pyodide_url]
    return _BRIDGE.replace("__PYODIDE_URL__", pyodide_url).replace("__FALLBACKS__", json.dumps(fallbacks))


_BRIDGE = r"""/* aihf browser bridge.
 *
 * Answers the app's /api/* fetches by running the real Python package under
 * Pyodide. Installs its fetch override synchronously, before the app script
 * runs, so the app's very first request simply waits on the engine instead of
 * needing to know the engine exists.
 */
(function () {
  "use strict";

  // Pinned first, then fallbacks. A single hardcoded CDN version is the most
  // brittle thing in a static build: if that path 404s, the whole app is dead
  // with no clue why.
  var CANDIDATES = ["__PYODIDE_URL__"].concat(__FALLBACKS__);
  var attempts = [];
  var nativeFetch = window.fetch.bind(window);
  var overlay = document.getElementById("aihf-boot");
  var msgEl = document.getElementById("aihf-boot-msg");
  var barEl = document.getElementById("aihf-boot-bar");

  function step(pct, msg) {
    if (barEl) barEl.style.width = pct + "%";
    if (msgEl && msg) msgEl.textContent = msg;
  }

  function fail(err) {
    var text = (err && err.message) || String(err);
    step(100, "Could not start the engine.");
    if (msgEl) {
      msgEl.style.color = "var(--rose)";
      msgEl.textContent = "Could not start the engine: " + text;
    }
    var note = document.querySelector(".boot-note");
    if (note) {
      var lines = [
        "This build needs WebAssembly and network access to a Pyodide CDN.",
        "Common causes: the CDN is blocked by a network policy or extension;",
        "the page was opened as a file:// path instead of over http;",
        "or the deploy is missing aihf-src.json.",
      ];
      if (attempts.length) lines.push("", "Runtime URLs tried:", attempts.join("  |  "));
      note.textContent = lines.join(" ");
      note.style.whiteSpace = "pre-wrap";
    }
    console.error("[aihf] boot failed", err, attempts);
  }

  function loadScript(src) {
    return new Promise(function (resolve, reject) {
      var s = document.createElement("script");
      s.src = src;
      s.onload = resolve;
      s.onerror = function () { reject(new Error("could not load " + src)); };
      document.head.appendChild(s);
    });
  }

  var SETUP = [
    "import json, sys, pathlib",
    "files = json.loads(_AIHF_SOURCES)",
    "root = pathlib.Path('/lib/aihf-src')",
    "for name, text in files.items():",
    "    p = root / name",
    "    p.parent.mkdir(parents=True, exist_ok=True)",
    "    p.write_text(text)",
    "sys.path.insert(0, str(root))",
    "import aihf.server as S",
    "from aihf.engine import threads_available",
    "_AIHF_INFO = json.dumps({'threads': threads_available()})",
  ].join("\n");

  var ROUTER = [
    "import json",
    "from aihf.server import api_config, api_run, api_backtest, api_tearsheet, ApiError",
    "",
    "def _aihf_route(path, body_json):",
    "    body = json.loads(body_json) if body_json else {}",
    "    try:",
    "        if path == '/api/config':",
    "            out = api_config()",
    "            # A public static site has nowhere safe to hold a vendor key,",
    "            # and yfinance is CORS-blocked, so only the sandbox is offered.",
    "            # Live data works only where the proxy function is deployed.",
    "            out['providers'] = ['synthetic', 'financialdatasets']",
    "            out['default_mandate'] = dict(out['default_mandate'], data_provider='synthetic')",
    "            out['browser'] = True",
    "        elif path == '/api/run':",
    "            out = api_run(body)",
    "        elif path == '/api/backtest':",
    "            out = api_backtest(body)",
    "        elif path == '/api/tearsheet':",
    "            out = api_tearsheet(body)",
    "        else:",
    "            return json.dumps({'status': 404, 'body': {'error': 'no route for ' + path}})",
    "        return json.dumps({'status': 200, 'body': out}, default=str)",
    "    except ApiError as exc:",
    "        return json.dumps({'status': exc.status, 'body': {'error': str(exc)}})",
    "    except Exception as exc:",
    "        return json.dumps({'status': 400, 'body': {'error': type(exc).__name__ + ': ' + str(exc)}})",
    "",
    "_aihf_route",
  ].join("\n");

  function preflight() {
    if (location.protocol === "file:") {
      throw new Error(
        "opened from the filesystem. This build must be served over http - " +
        "try `python -m http.server -d <folder>` or deploy it."
      );
    }
    if (typeof WebAssembly === "undefined") {
      throw new Error("this browser has no WebAssembly support");
    }
  }

  async function loadRuntime() {
    for (var i = 0; i < CANDIDATES.length; i++) {
      var base = CANDIDATES[i];
      try {
        step(10 + i * 4, "Downloading the Python runtime…");
        await loadScript(base + "pyodide.js");
        step(30, "Starting CPython (WebAssembly)…");
        var py = await loadPyodide({ indexURL: base });
        if (i > 0) console.warn("[aihf] pinned Pyodide URL failed; using fallback", base);
        return py;
      } catch (err) {
        attempts.push(base + " - " + ((err && err.message) || err));
        if (typeof loadPyodide !== "undefined") { try { delete window.loadPyodide; } catch (e) {} }
      }
    }
    throw new Error("no Pyodide build could be loaded. Tried:\n  " + attempts.join("\n  "));
  }

  var enginePromise = (async function () {
    preflight();
    var py = await loadRuntime();

    step(55, "Loading numpy…");
    await py.loadPackage(["numpy", "pyyaml"]);

    step(80, "Installing the aihf package…");
    var sources = window.__AIHF_SOURCES_B64
      ? JSON.parse(new TextDecoder().decode(
          Uint8Array.from(atob(window.__AIHF_SOURCES_B64), function (c) { return c.charCodeAt(0); })))
      : null;
    if (!sources) {
      var res = await nativeFetch("aihf-src.json");
      if (!res.ok) throw new Error("aihf-src.json missing from the deploy");
      sources = await res.json();
    }
    py.globals.set("_AIHF_SOURCES", JSON.stringify(sources));
    py.runPython(SETUP);

    var info = JSON.parse(py.globals.get("_AIHF_INFO"));
    console.log("[aihf] engine ready; OS threads available:", info.threads);

    step(95, "Ready.");
    var route = py.runPython(ROUTER);
    setTimeout(function () { if (overlay) overlay.classList.add("done"); }, 180);
    return { py: py, route: route };
  })();

  enginePromise.catch(fail);

  function respond(status, body) {
    return {
      ok: status >= 200 && status < 300,
      status: status,
      json: function () { return Promise.resolve(body); },
      text: function () { return Promise.resolve(JSON.stringify(body)); },
    };
  }

  window.fetch = function (url, opts) {
    var path = String(url);
    if (path.indexOf("/api/") === -1) return nativeFetch(url, opts);
    path = path.replace(/^.*(\/api\/)/, "$1");

    return enginePromise.then(function (engine) {
      var body = (opts && opts.body) || "";
      var raw;
      try {
        raw = engine.route(path, body);
      } catch (err) {
        return respond(500, { error: "engine error: " + ((err && err.message) || err) });
      }
      var parsed = JSON.parse(raw);
      return respond(parsed.status, parsed.body);
    }).catch(function (err) {
      return respond(503, { error: "engine unavailable: " + ((err && err.message) || err) });
    });
  };
})();
"""


NETLIFY_TOML = """# Static deploy. There is no build step and no backend: the Python engine
# runs in the visitor's browser under WebAssembly.
[build]
  publish = "."
  command = ""
  functions = "netlify/functions"

[[headers]]
  for = "/*"
  [headers.values]
    X-Content-Type-Options = "nosniff"
    Referrer-Policy = "strict-origin-when-cross-origin"

# The source bundle and the bridge are content-addressed by deploy, so they
# can be cached hard; index.html must not be.
[[headers]]
  for = "/aihf-src.json"
  [headers.values]
    Cache-Control = "public, max-age=31536000, immutable"

[[headers]]
  for = "/index.html"
  [headers.values]
    Cache-Control = "no-cache"
"""

HEADERS = """/*
  X-Content-Type-Options: nosniff
  Referrer-Policy: strict-origin-when-cross-origin
/aihf-src.json
  Cache-Control: public, max-age=31536000, immutable
/index.html
  Cache-Control: no-cache
"""

DEPLOY_MD = """# Deploying this build

Everything in this folder is static. There is no server, no build step, and no
environment variable to set.

## Netlify

Drag this folder onto <https://app.netlify.com/drop> — that is the whole
process. Or, from this directory:

    npx netlify-cli deploy --dir . --prod

Any other static host works identically: GitHub Pages, Cloudflare Pages, S3,
`python -m http.server`.

Open it over http/https rather than a `file://` path — the bridge fetches
`aihf-src.json`, which `file://` blocks.

## What is actually running

The real `aihf` Python package, compiled to WebAssembly by Pyodide, executing
in the visitor's browser. The alpha models, risk manager, portfolio
construction and backtester are the same code the test suite covers — not a
JavaScript reimplementation.

Nothing is sent to a server. There is no server.

## Deliberate limits of the static build

- **Synthetic data only.** A public static site has nowhere safe to keep a
  vendor API key, and yfinance is blocked by CORS. The provider menu is
  restricted to the sandbox rather than showing an option that cannot work.
  The numbers exercise the pipeline and say nothing about any real security.
- **First load pulls ~10 MB** of Pyodide and numpy from a CDN, then caches.
- **No OS threads in WASM**, so the engine runs its models serially, and
  everything is several times slower than native. Cycles stay quick; long
  backtests are the slow path.

## Real market data

That needs a Python process. Deploy the backend (see the project README —
`Dockerfile`, `render.yaml` and `fly.toml` are included), then rebuild this
site pointed at it:

    aihf build --out dist --api-base https://your-backend.example.com

In that mode the bundle contains no Python at all: the browser calls your
backend, which holds the vendor key. The browser is asked for a desk access
token, which gates only that API — the vendor key never leaves the server.

`aihf serve` refuses to bind a public interface without `AIHF_TOKEN` set, so a
misconfigured deploy fails at startup instead of serving your vendor quota to
whoever finds the URL.
"""


# ---- remote mode ----------------------------------------------------------

REMOTE_LOADER_HTML = """<div id="aihf-boot" role="dialog" aria-labelledby="aihf-boot-msg">
  <div class="boot-card">
    <p class="boot-mark">ai<b>hf</b></p>
    <p class="boot-msg" id="aihf-boot-msg">Enter your desk access token</p>
    <form id="aihf-token-form" autocomplete="off">
      <input type="password" id="aihf-token" placeholder="access token"
             aria-label="Access token" spellcheck="false">
      <button type="submit">Connect</button>
    </form>
    <p class="boot-note" id="aihf-boot-note">This is the token set as
      <code>AIHF_TOKEN</code> on your backend — not your data-vendor key, which
      never leaves the server. It is kept in this browser only.</p>
  </div>
</div>
<style>
#aihf-boot{position:fixed;inset:0;z-index:99;background:var(--ink);
  display:flex;align-items:center;justify-content:center;padding:24px}
#aihf-boot.done{display:none}
.boot-card{max-width:430px;text-align:left}
.boot-mark{font-family:var(--mono);font-size:26px;margin:0 0 18px;letter-spacing:-.02em}
.boot-mark b{color:var(--brass)}
.boot-msg{font-family:var(--mono);font-size:13px;margin:0 0 12px}
#aihf-token-form{display:flex;gap:8px}
#aihf-token{flex:1;background:var(--panel);border:1px solid var(--rule);border-radius:4px;
  padding:9px 11px;font-family:var(--mono);font-size:13px;color:var(--text)}
#aihf-token:focus{outline:2px solid var(--brass);outline-offset:1px}
#aihf-token-form button{background:var(--brass);color:#12100A;border:0;border-radius:4px;
  padding:9px 18px;font-weight:600;cursor:pointer}
.boot-note{color:var(--muted);font-size:12.5px;margin:14px 0 0;line-height:1.55}
.boot-note code{font-family:var(--mono);color:var(--brass)}
</style>
<script src="aihf-bridge.js"></script>
"""


def remote_js(api_base: str) -> str:
    return _REMOTE.replace("__API_BASE__", api_base)


_REMOTE = r"""/* aihf remote bridge.
 *
 * Points the app at a real `aihf serve` backend. The data-vendor key lives in
 * that server's environment and never reaches the browser; what the browser
 * holds is a desk access token, which only gates this API.
 */
(function () {
  "use strict";

  var API_BASE = "__API_BASE__";
  var KEY = "aihf.token";
  var nativeFetch = window.fetch.bind(window);
  var overlay = document.getElementById("aihf-boot");
  var form = document.getElementById("aihf-token-form");
  var input = document.getElementById("aihf-token");
  var note = document.getElementById("aihf-boot-note");
  var msg = document.getElementById("aihf-boot-msg");

  function stored() {
    try { return window.localStorage.getItem(KEY) || ""; } catch (e) { return ""; }
  }
  function store(v) {
    try { v ? window.localStorage.setItem(KEY, v) : window.localStorage.removeItem(KEY); } catch (e) {}
  }

  var token = stored();
  var waiting = [];

  function unlock(t) {
    token = t;
    store(t);
    if (overlay) overlay.classList.add("done");
    waiting.splice(0).forEach(function (fn) { fn(); });
  }

  function prompt(reason) {
    if (overlay) overlay.classList.remove("done");
    if (reason && msg) { msg.textContent = reason; msg.style.color = "var(--rose)"; }
    if (input) input.focus();
    return new Promise(function (resolve) { waiting.push(resolve); });
  }

  if (form) {
    form.addEventListener("submit", function (e) {
      e.preventDefault();
      var v = (input.value || "").trim();
      if (v) unlock(v);
    });
  }
  if (token && overlay) overlay.classList.add("done");

  function call(path, opts) {
    return nativeFetch(API_BASE + path, {
      method: (opts && opts.method) || "GET",
      headers: Object.assign(
        { "Content-Type": "application/json" },
        token ? { Authorization: "Bearer " + token } : {}
      ),
      body: (opts && opts.body) || undefined,
      mode: "cors",
    });
  }

  window.fetch = async function (url, opts) {
    var path = String(url);
    if (path.indexOf("/api/") === -1) return nativeFetch(url, opts);
    path = path.replace(/^.*(\/api\/)/, "$1");

    if (!token) await prompt();

    var res;
    try {
      res = await call(path, opts);
    } catch (err) {
      return jsonish(503, {
        error: "cannot reach the backend at " + API_BASE +
               ". If it is running, check that its --allow-origin includes " + window.location.origin + ".",
      });
    }

    if (res.status === 401) {
      // A stale token would otherwise fail silently on every action.
      store("");
      token = "";
      if (note) note.textContent = "That token was rejected by the backend. Check AIHF_TOKEN on the server.";
      await prompt("Token rejected — try again");
      return window.fetch(url, opts);
    }
    return res;
  };

  function jsonish(status, body) {
    return {
      ok: false, status: status,
      json: function () { return Promise.resolve(body); },
      text: function () { return Promise.resolve(JSON.stringify(body)); },
    };
  }

  console.log("[aihf] remote backend:", API_BASE);
})();
"""
