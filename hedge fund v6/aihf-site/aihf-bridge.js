/* aihf browser bridge.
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
  var CANDIDATES = ["https://cdn.jsdelivr.net/pyodide/v314.0.5/full/"].concat(["https://cdn.jsdelivr.net/pyodide/v0.28.3/full/", "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/", "https://cdn.jsdelivr.net/pyodide/v0.26.4/full/"]);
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
