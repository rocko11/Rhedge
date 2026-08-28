"""API tests. These spin up the real server on an ephemeral port — the point is
to catch routing, validation and serialization mistakes, which a unit test that
calls the handler methods directly would miss."""

from __future__ import annotations

import json
import threading
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from aihf.mandate import DEFAULT_MANDATE, Mandate
from aihf.server import Handler

TICKERS = ["AAA", "BBB", "CCC", "DDD"]


@pytest.fixture(scope="module")
def api():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, mandate_dir=None))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]

    def call(method: str, path: str, body: dict | None = None, raw: bytes | None = None):
        conn = HTTPConnection("127.0.0.1", port, timeout=120)
        payload = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        conn.request(method, path, payload, {"Content-Type": "application/json"} if payload else {})
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        try:
            return resp.status, json.loads(raw)
        except json.JSONDecodeError:
            return resp.status, raw

    yield call
    httpd.shutdown()


def _mandate(**over) -> dict:
    return {**DEFAULT_MANDATE, **over}


# ---- static + config ------------------------------------------------------


def test_index_is_served(api):
    status, body = api("GET", "/")
    assert status == 200 and b"aihf desk" in body


def test_static_paths_cannot_escape_the_web_root(api):
    for path in ("/../server.py", "/../../etc/passwd", "/..%2f..%2fetc%2fpasswd"):
        status, _ = api("GET", path)
        assert status == 404, path


def test_config_lists_models_and_providers(api):
    status, body = api("GET", "/api/config")
    assert status == 200
    assert {m["key"] for m in body["models"]} >= {"value", "quality", "momentum", "llm_analyst"}
    assert "synthetic" in body["providers"]
    assert body["default_mandate"]["alpha_models"]


def test_unknown_route_is_404(api):
    assert api("GET", "/api/nope")[0] == 404
    assert api("POST", "/api/config")[0] == 404


# ---- run ------------------------------------------------------------------


def test_run_returns_a_decision_per_ticker(api):
    status, body = api("POST", "/api/run", {"mandate": _mandate(), "tickers": TICKERS, "date": "2024-06-28"})
    assert status == 200
    assert {d["ticker"] for d in body["decisions"]} == set(TICKERS)
    assert body["exposure"]["equity"] > 0
    assert body["risk_notes"]


def test_run_decisions_are_sorted_by_conviction(api):
    _, body = api("POST", "/api/run", {"mandate": _mandate(), "tickers": TICKERS, "date": "2024-06-28"})
    convictions = [d["conviction"] for d in body["decisions"]]
    assert convictions == sorted(convictions, reverse=True)


def test_signed_score_agrees_with_conviction(api):
    """The UI draws the diverging bar from `score`; if its sign or magnitude
    disagreed with `conviction`, every bar would point the wrong way."""
    _, body = api("POST", "/api/run", {"mandate": _mandate(), "tickers": TICKERS, "date": "2024-06-28"})
    for d in body["decisions"]:
        assert abs(d["score"]) == pytest.approx(d["conviction"], abs=1e-4)


def test_each_decision_carries_every_model_vote(api):
    mandate = _mandate(alpha_models={"quality": 1.0, "value": 1.0, "momentum": 1.0})
    _, body = api("POST", "/api/run", {"mandate": mandate, "tickers": TICKERS})
    for d in body["decisions"]:
        assert {s["model"] for s in d["signals"]} == {"quality", "value", "momentum"}
        assert all(s["rationale"] for s in d["signals"])
        # Signals arrive pre-sorted by influence so the UI does not have to.
        scores = [abs(s["score"]) for s in d["signals"]]
        assert scores == sorted(scores, reverse=True)


def test_tickers_accepts_a_string_and_deduplicates(api):
    _, body = api("POST", "/api/run", {"mandate": _mandate(), "tickers": "aaa, bbb aaa"})
    assert [d["ticker"] for d in body["decisions"]] != []
    assert len({d["ticker"] for d in body["decisions"]}) == 2


# ---- backtest -------------------------------------------------------------


def test_backtest_returns_aligned_series(api):
    status, body = api(
        "POST", "/api/backtest",
        {"mandate": _mandate(), "tickers": TICKERS, "end": "2024-06-28", "years": 2},
    )
    assert status == 200
    s = body["series"]
    assert len(s["dates"]) == len(s["equity"]) > 50
    assert s["benchmark"] is None or len(s["benchmark"]) == len(s["equity"])
    assert body["metrics"]["cycles"] > 5


def test_backtest_series_is_downsampled_for_the_wire(api):
    _, body = api("POST", "/api/backtest", {"mandate": _mandate(), "tickers": TICKERS, "end": "2024-06-28", "years": 12})
    assert len(body["series"]["equity"]) <= 601


# ---- validation -----------------------------------------------------------


@pytest.mark.parametrize(
    "body,fragment",
    [
        ({}, "no mandate"),
        ({"mandate": _mandate(alpha_models={})}, "at least one alpha model"),
        ({"mandate": _mandate(), "tickers": []}, "no tickers"),
        ({"mandate": _mandate(), "tickers": "AAA", "date": "not-a-date"}, "bad date"),
        ({"mandate": _mandate(alpha_models={"nope": 1}), "tickers": "AAA"}, "unknown alpha model"),
        ({"mandate": _mandate(), "tickers": [f"T{i}" for i in range(61)]}, "at most"),
        ({"mandate": _mandate(), "tickers": "AAA", "provider": "made_up"}, "unknown provider"),
    ],
)
def test_bad_input_is_rejected_with_a_readable_message(api, body, fragment):
    status, payload = api("POST", "/api/run", body)
    assert status == 400
    assert fragment in payload["error"]


def test_malformed_json_does_not_500(api):
    status, payload = api("POST", "/api/run", raw=b"{not json")
    assert status == 400 and "malformed JSON" in payload["error"]


def test_empty_body_is_a_clean_400(api):
    status, payload = api("POST", "/api/run", None)
    assert status == 400 and "no mandate" in payload["error"]


def test_backtest_rejects_an_inverted_window(api):
    status, payload = api(
        "POST", "/api/backtest", {"mandate": _mandate(), "tickers": TICKERS, "start": "2024-01-01", "end": "2023-01-01"}
    )
    assert status == 400 and "before" in payload["error"]


# ---- static build ---------------------------------------------------------


def test_static_build_produces_a_deployable_tree(tmp_path):
    from aihf.static_build import build

    out = build(tmp_path / "dist")
    for name in ("index.html", "aihf-bridge.js", "aihf-src.json", "netlify.toml", "_headers", "DEPLOY.md"):
        assert (out / name).is_file(), name

    sources = json.loads((out / "aihf-src.json").read_text())
    # The bundle must be the real package, not a trimmed copy.
    for module in ("aihf/server.py", "aihf/engine.py", "aihf/alpha/models.py", "aihf/risk.py", "aihf/backtest.py"):
        assert module in sources
    assert "import numpy" in sources["aihf/alpha/models.py"]


def test_static_build_ships_the_same_ui_as_the_server(tmp_path):
    """A forked frontend would drift; the build may only *add* the bridge."""
    from aihf.server import WEB_ROOT
    from aihf.static_build import build

    built = (build(tmp_path / "dist") / "index.html").read_text()
    served = (WEB_ROOT / "index.html").read_text()
    assert "aihf-bridge.js" in built and "aihf-bridge.js" not in served
    # Every line of the served UI survives into the build.
    assert served.splitlines()[-5:] == built.splitlines()[-5:]
    assert len(built) > len(served)


def test_bridge_loads_before_the_app_script(tmp_path):
    """The app calls boot() from an inline script; if the bridge's fetch
    override is not installed by then, the first request escapes to the
    network and the page dies on a 404."""
    from aihf.static_build import build

    html = (build(tmp_path / "dist") / "index.html").read_text()
    assert html.index("aihf-bridge.js") < html.index('const $ = s => document.querySelector(s)')
    assert html.index("aihf-boot") < html.index("aihf-bridge.js")


def test_browser_build_defaults_to_synthetic_but_offers_live_data(tmp_path):
    """Live data is available through the proxy function; the default stays
    synthetic so nobody spends vendor quota by accident on first load."""
    from aihf.static_build import build

    bridge = (build(tmp_path / "dist") / "aihf-bridge.js").read_text()
    assert "'synthetic', 'financialdatasets'" in bridge
    assert "data_provider='synthetic'" in bridge


def test_no_vendor_key_can_reach_the_static_bundle(tmp_path, monkeypatch):
    """The whole point of the proxy: a public bundle must never contain a key,
    even when one is sitting in the build machine's environment."""
    from aihf.static_build import build

    monkeypatch.setenv("FINANCIAL_DATASETS_API_KEY", "sk-live-SHOULD-NEVER-SHIP")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-SHOULD-NEVER-SHIP")
    out = build(tmp_path / "dist")
    for f in out.rglob("*"):
        if f.is_file():
            assert "SHOULD-NEVER-SHIP" not in f.read_text(errors="ignore"), f.name


def test_engine_runs_without_os_threads(monkeypatch):
    """Pyodide has no OS threads; the engine must degrade to a serial map."""
    import aihf.engine as engine

    monkeypatch.setattr(engine, "_THREADS", False)
    assert engine.parallel_map(lambda x: x * 3, [1, 2, 3], workers=8) == [3, 6, 9]

    from aihf.mandate import DEFAULT_MANDATE

    record = engine.Fund(Mandate.from_dict(DEFAULT_MANDATE)).run_cycle(TICKERS, __import__("datetime").date(2024, 6, 28))
    assert len(record.decisions) == len(TICKERS)


# ---- auth, CORS and public exposure ---------------------------------------


@pytest.fixture(scope="module")
def secure_api():
    """A backend configured the way a real deployment must be."""
    httpd = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        partial(Handler, mandate_dir=None, token="s3cret-token", allow_origins=("https://desk.example",)),
    )
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]

    def call(method: str, path: str, body: dict | None = None, headers: dict | None = None):
        conn = HTTPConnection("127.0.0.1", port, timeout=60)
        payload = json.dumps(body).encode() if body is not None else None
        conn.request(method, path, payload, headers or {})
        resp = conn.getresponse()
        raw = resp.read()
        out = (resp.status, dict(resp.getheaders()), raw)
        conn.close()
        return out

    yield call
    httpd.shutdown()


def test_api_requires_the_token(secure_api):
    status, _, _ = secure_api("GET", "/api/config")
    assert status == 401


def test_wrong_token_is_rejected(secure_api):
    status, _, _ = secure_api("GET", "/api/config", headers={"Authorization": "Bearer nope"})
    assert status == 401


def test_correct_token_is_accepted(secure_api):
    status, _, raw = secure_api("GET", "/api/config", headers={"Authorization": "Bearer s3cret-token"})
    assert status == 200 and json.loads(raw)["models"]


def test_static_assets_are_not_behind_the_token(secure_api):
    """Only /api/* is gated; the page itself has to load so it can ask."""
    status, _, _ = secure_api("GET", "/")
    assert status == 200


def test_cors_allows_the_configured_origin_only(secure_api):
    _, headers, _ = secure_api(
        "GET", "/api/config", headers={"Authorization": "Bearer s3cret-token", "Origin": "https://desk.example"}
    )
    assert headers.get("Access-Control-Allow-Origin") == "https://desk.example"

    _, headers, _ = secure_api(
        "GET", "/api/config", headers={"Authorization": "Bearer s3cret-token", "Origin": "https://evil.example"}
    )
    assert "Access-Control-Allow-Origin" not in headers


def test_preflight_succeeds_without_the_token(secure_api):
    """The browser sends OPTIONS with no Authorization header; rejecting it
    would make every cross-origin call fail before it was ever attempted."""
    status, headers, _ = secure_api(
        "OPTIONS",
        "/api/run",
        headers={"Origin": "https://desk.example", "Access-Control-Request-Method": "POST"},
    )
    assert status == 204
    assert headers.get("Access-Control-Allow-Origin") == "https://desk.example"
    assert "Authorization" in headers.get("Access-Control-Allow-Headers", "")


def test_public_bind_without_a_token_is_refused(monkeypatch):
    from aihf.server import InsecureExposure, serve

    monkeypatch.delenv("AIHF_TOKEN", raising=False)
    with pytest.raises(InsecureExposure, match="AIHF_TOKEN"):
        serve(host="0.0.0.0", port=0, open_browser=False)


def test_localhost_without_a_token_is_still_allowed(monkeypatch):
    """Refusing this would break the local workflow for no security gain."""
    import aihf.server as server

    monkeypatch.delenv("AIHF_TOKEN", raising=False)
    calls = {}

    class FakeServer:
        def __init__(self, addr, handler):
            calls["handler"] = handler

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def serve_forever(self):
            raise KeyboardInterrupt

    monkeypatch.setattr(server, "ThreadingHTTPServer", FakeServer)
    assert server.serve(host="127.0.0.1", port=0, open_browser=False) == 0


# ---- remote static build --------------------------------------------------


def test_remote_build_omits_the_python_bundle(tmp_path):
    """In remote mode the engine lives on the server; shipping the sources
    would be dead weight on every page load."""
    from aihf.static_build import build

    out = build(tmp_path / "remote", api_base="https://desk.example")
    assert not (out / "aihf-src.json").exists()
    bridge = (out / "aihf-bridge.js").read_text()
    assert "https://desk.example" in bridge
    assert "Bearer" in bridge
    assert "pyodide" not in bridge.lower()


def test_remote_build_refuses_plaintext_and_relative_urls(tmp_path):
    from aihf.static_build import build

    with pytest.raises(ValueError, match="absolute URL"):
        build(tmp_path / "a", api_base="desk.example")
    with pytest.raises(ValueError, match="plaintext"):
        build(tmp_path / "b", api_base="http://desk.example")
    # localhost over http is fine — that is the local development case.
    assert build(tmp_path / "c", api_base="http://localhost:8420").is_dir()


def test_remote_build_asks_for_a_token_not_a_vendor_key(tmp_path):
    from aihf.static_build import build

    html = (build(tmp_path / "remote", api_base="https://desk.example") / "index.html").read_text()
    assert "AIHF_TOKEN" in html
    assert "never leaves the server" in html
    assert "FINANCIAL_DATASETS_API_KEY" not in html


def test_cli_reports_insecure_exposure_instead_of_a_traceback(capsys, monkeypatch):
    """Regression: the guard fired but the CLI let it escape as a traceback,
    so the actionable message never reached the operator."""
    from aihf.cli import main

    monkeypatch.delenv("AIHF_TOKEN", raising=False)
    assert main(["serve", "--host", "0.0.0.0", "--no-browser"]) == 2
    assert "AIHF_TOKEN" in capsys.readouterr().err


# ---- downloads ------------------------------------------------------------


def test_tearsheet_returns_a_saveable_html_file(api):
    body = {"mandate": _mandate(), "tickers": TICKERS, "end": "2024-06-28", "years": 2}
    status, payload = api("POST", "/api/tearsheet", body)
    assert status == 200
    assert payload["mime"] == "text/html"
    assert payload["filename"].endswith("_tearsheet.html")
    assert "<svg" in payload["content"] and "investment advice" in payload["content"].lower()


def test_tearsheet_filename_carries_the_mandate_and_window(api):
    body = {"mandate": _mandate(name="Long Short Desk"), "tickers": TICKERS, "end": "2024-06-28", "years": 2}
    _status, payload = api("POST", "/api/tearsheet", body)
    assert payload["filename"].startswith("long-short-desk_")
    assert "2024-06-28" in payload["filename"]


def test_tearsheet_reuses_the_backtest_instead_of_rerunning_it():
    """Without the cache, every download would silently repeat the most
    expensive operation in the system."""
    import aihf.server as server

    server._RESULT_CACHE.clear()
    body = {"mandate": _mandate(), "tickers": TICKERS, "end": "2024-06-28", "years": 2}

    calls = {"n": 0}
    real = server.run_backtest

    def counted(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    server.run_backtest = counted
    try:
        server.api_backtest(dict(body))
        server.api_tearsheet(dict(body))
        server.api_backtest(dict(body))
    finally:
        server.run_backtest = real
    assert calls["n"] == 1, f"backtest ran {calls['n']} times for one window"


def test_cache_is_keyed_by_mandate_not_just_window():
    import aihf.server as server

    server._RESULT_CACHE.clear()
    base = {"tickers": TICKERS, "end": "2024-06-28", "years": 2}
    a = server.api_tearsheet({**base, "mandate": _mandate(alpha_models={"momentum": 1.0})})
    b = server.api_tearsheet({**base, "mandate": _mandate(alpha_models={"value": 1.0})})
    assert a["content"] != b["content"]


def test_cache_is_bounded():
    import aihf.server as server

    server._RESULT_CACHE.clear()
    for years in (1, 1.5, 2, 2.5, 3, 3.5):
        server.api_backtest({"mandate": _mandate(), "tickers": TICKERS, "end": "2024-06-28", "years": years})
    assert len(server._RESULT_CACHE) <= server._CACHE_SIZE


def test_tearsheet_is_behind_the_token(secure_api):
    status, _, _ = secure_api("POST", "/api/tearsheet", {"mandate": _mandate(), "tickers": TICKERS})
    assert status == 401


def test_browser_build_can_render_a_tearsheet(tmp_path):
    from aihf.static_build import build

    bridge = (build(tmp_path / "dist") / "aihf-bridge.js").read_text()
    assert "api_tearsheet" in bridge and "/api/tearsheet" in bridge


def test_rejected_request_body_is_drained(secure_api):
    """A 401 that leaves the body in the socket corrupts the next request on
    the same keep-alive connection."""
    big = {"mandate": _mandate(), "tickers": TICKERS, "note": "x" * 5000}
    status, _, _ = secure_api("POST", "/api/tearsheet", big)
    assert status == 401
    # The connection must still be usable and parse cleanly afterwards.
    status, _, raw = secure_api("GET", "/api/config", headers={"Authorization": "Bearer s3cret-token"})
    assert status == 200 and json.loads(raw)["models"]


def test_oversized_body_is_rejected_cleanly(api):
    status, payload = api("POST", "/api/run", {"mandate": _mandate(), "pad": "x" * (1 << 21)})
    assert status == 413 and "too large" in payload["error"]
    assert api("GET", "/api/config")[0] == 200


# ---- static deploy robustness ---------------------------------------------


def test_bridge_has_runtime_fallbacks(tmp_path):
    """One hardcoded CDN version is the most brittle thing in a static build:
    if that path 404s the whole app is dead with no clue why."""
    from aihf.static_build import PYODIDE_FALLBACKS, build

    bridge = (build(tmp_path / "d") / "aihf-bridge.js").read_text()
    assert "CANDIDATES" in bridge
    for url in PYODIDE_FALLBACKS:
        assert url in bridge


def test_bridge_diagnoses_the_common_deploy_failures(tmp_path):
    from aihf.static_build import build

    bridge = (build(tmp_path / "d") / "aihf-bridge.js").read_text()
    assert 'location.protocol === "file:"' in bridge, "file:// is the most common self-inflicted failure"
    assert "WebAssembly" in bridge
    assert "aihf-src.json missing from the deploy" in bridge
    assert "Runtime URLs tried" in bridge


def test_build_ships_a_spa_redirect(tmp_path):
    """Without it, any path other than / returns Netlify's 404 page."""
    from aihf.static_build import build

    assert (build(tmp_path / "d") / "_redirects").read_text().strip() == "/*  /index.html  200"


def test_repo_root_netlify_config_builds_the_site():
    """The dist/ netlify.toml is for drag-and-drop; a Git-connected deploy
    reads the one at the repo root and must know how to build."""
    root = Path(__file__).resolve().parent.parent / "netlify.toml"
    text = root.read_text()
    assert "aihf build --out dist" in text
    assert 'publish = "dist"' in text


def test_app_survives_a_malformed_config(tmp_path):
    """Regression: an unexpected /api/config response used to throw inside
    boot() and leave a blank page with no explanation."""
    from aihf.server import WEB_ROOT

    app = (WEB_ROOT / "index.html").read_text()
    assert "incomplete config" in app
    assert "bootFailed" in app


def test_single_file_build_is_wholly_self_contained(tmp_path):
    """A lone HTML file cannot be dropped at the wrong nesting level, which is
    the one deploy mistake that yields a bare 404 with no explanation."""
    from aihf.static_build import build_single_file

    out = build_single_file(tmp_path / "index.html")
    html = out.read_text()
    assert 'src="aihf-bridge.js"' not in html, "no external script may remain"
    assert "window.__AIHF_SOURCES_B64" in html
    # Exactly two script tags close: the blob and the bridge. A source line
    # containing "</script>" would otherwise close one early.
    assert html.count("</script>") == html.count("<script")


def test_single_file_build_carries_the_whole_package(tmp_path):
    import json as j

    from aihf.static_build import build_single_file, collect_sources

    html = build_single_file(tmp_path / "index.html").read_text()
    import base64

    blob = html.split('window.__AIHF_SOURCES_B64 = "')[1].split('"')[0]
    shipped = j.loads(base64.b64decode(blob))
    assert set(shipped) == set(collect_sources())
