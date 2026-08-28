"""Local web server for the desk.

Deliberately built on the standard library: no FastAPI, no uvicorn, no build
step. The package's install footprint stays at numpy + pyyaml, and the app runs
on a laptop with no network.

It binds to 127.0.0.1 by default and has no authentication, because it is a
single-user research tool. Do not expose it to a network you do not control —
`--host 0.0.0.0` hands anyone who can reach the port the ability to spend your
data-vendor and LLM quota.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import mimetypes
import os
import threading
import traceback
import webbrowser
from collections import OrderedDict
from datetime import date, timedelta
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .alpha import describe_models
from .backtest import BacktestResult, run_backtest
from .data import PROVIDERS, ProviderUnavailable, get_provider
from .engine import Fund
from .mandate import DEFAULT_MANDATE, Mandate, MandateError

WEB_ROOT = Path(__file__).parent / "web"
MAX_BODY = 1 << 20  # 1 MB is far more than any mandate needs
MAX_TICKERS = 60
MAX_BACKTEST_YEARS = 25
_RESULT_CACHE: OrderedDict[str, BacktestResult] = OrderedDict()
_CACHE_SIZE = 4


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


# ---- request handling -----------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    server_version = "aihf"
    protocol_version = "HTTP/1.1"

    def __init__(
        self,
        *args,
        mandate_dir: Path | None = None,
        token: str | None = None,
        allow_origins: tuple[str, ...] = (),
        **kwargs,
    ) -> None:
        self.mandate_dir = mandate_dir
        self.token = token
        self.allow_origins = allow_origins
        super().__init__(*args, **kwargs)

    # -- auth & CORS --

    def _cors(self) -> dict[str, str]:
        origin = self.headers.get("Origin")
        if not origin or not self.allow_origins:
            return {}
        if "*" not in self.allow_origins and origin not in self.allow_origins:
            return {}
        return {
            "Access-Control-Allow-Origin": origin,
            "Access-Control-Allow-Headers": "Content-Type, Authorization",
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Max-Age": "600",
            "Vary": "Origin",
        }

    def _authorized(self) -> bool:
        """Constant-time bearer check. No token configured means open, which is
        correct for localhost and wrong for anywhere else — `serve` refuses to
        bind a public interface without one."""
        if not self.token:
            return True
        header = self.headers.get("Authorization", "")
        presented = header[7:] if header.lower().startswith("bearer ") else ""
        return hmac.compare_digest(presented, self.token)

    # -- plumbing --

    def log_message(self, fmt: str, *args) -> None:
        if self.path.startswith("/api/"):
            print(f"  {self.command} {self.path} {args[1] if len(args) > 1 else ''}")

    def _drain(self) -> None:
        """Discard an unread request body before replying.

        A rejected request (401, 404, oversized) never reads its body. On a
        keep-alive connection those bytes stay in the socket and the next parse
        treats them as a request line — the client sees a mangled error instead
        of the clean 401 the server sent.
        """
        if getattr(self, "_body_consumed", False):
            return
        self._body_consumed = True
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        remaining = min(length, MAX_BODY * 4)
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 65536))
            if not chunk:
                break
            remaining -= len(chunk)

    def _send(self, status: int, body: bytes, content_type: str, extra: dict | None = None) -> None:
        self._drain()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        # This server should never be embedded or framed by anything.
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, payload: dict, status: int = 200) -> None:
        self._send(
            status,
            json.dumps(payload, default=str).encode(),
            "application/json; charset=utf-8",
            self._cors(),
        )

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise ApiError("request body too large", 413)
        if not length:
            self._body_consumed = True
            return {}
        raw = self.rfile.read(length)
        self._body_consumed = True
        try:
            return json.loads(raw or b"{}")
        except json.JSONDecodeError as exc:
            raise ApiError(f"malformed JSON: {exc}") from exc

    # -- routing --

    def do_GET(self) -> None:  # noqa: N802
        self._route()

    def do_HEAD(self) -> None:  # noqa: N802
        self._route()

    def do_POST(self) -> None:  # noqa: N802
        self._route()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send(204, b"", "text/plain", self._cors())

    def _route(self) -> None:
        self._body_consumed = False
        path = urlparse(self.path).path
        try:
            if path.startswith("/api/"):
                if not self._authorized():
                    self._json({"error": "unauthorized"}, 401)
                    return
                self._json(self._api(path))
            else:
                self._static(path)
        except ApiError as exc:
            self._json({"error": str(exc)}, exc.status)
        except (MandateError, ProviderUnavailable, ValueError, KeyError) as exc:
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 400)
        except BrokenPipeError:
            pass  # the browser navigated away mid-request
        except Exception as exc:
            traceback.print_exc()
            self._json({"error": f"internal error: {type(exc).__name__}: {exc}"}, 500)

    def _api(self, path: str) -> dict:
        if path == "/api/config" and self.command in ("GET", "HEAD"):
            return api_config(self.mandate_dir)
        if path == "/api/run" and self.command == "POST":
            return api_run(self._read_json())
        if path == "/api/backtest" and self.command == "POST":
            return api_backtest(self._read_json())
        if path == "/api/tearsheet" and self.command == "POST":
            return api_tearsheet(self._read_json())
        raise ApiError(f"no route for {self.command} {path}", 404)

    def _static(self, path: str) -> None:
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        root = WEB_ROOT.resolve()
        target = (root / rel).resolve()
        # A crafted URL must not escape the web root.
        if not target.is_relative_to(root) or not target.is_file():
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype == "application/javascript":
            ctype += "; charset=utf-8"
        self._send(200, target.read_bytes(), ctype)

# ---- endpoints (pure functions: shared by the HTTP server and the WASM build) ----


def api_config(mandate_dir: Path | None = None) -> dict:
    return {
        "models": [{"key": k, "label": lb, "description": d} for k, lb, d in describe_models()],
        "providers": list(PROVIDERS),
        "cadences": ["daily", "weekly", "monthly", "quarterly"],
        "default_mandate": DEFAULT_MANDATE,
        "mandates": _saved_mandates(mandate_dir),
        "today": date.today().isoformat(),
    }

def _saved_mandates(mandate_dir: Path | None) -> list[dict]:
    out = []
    if mandate_dir and mandate_dir.is_dir():
        for p in sorted(mandate_dir.glob("*.y*ml")):
            try:
                out.append({"file": p.name, "mandate": Mandate.load(p).to_dict()})
            except MandateError as exc:
                out.append({"file": p.name, "error": str(exc)})
    return out

def api_run(body: dict) -> dict:
    mandate = _mandate_from(body)
    tickers = _tickers_from(body)
    as_of = _date_from(body.get("date")) or date.today()

    fund = Fund(mandate, provider=get_provider(mandate.data_provider, seed=mandate.seed))
    record = fund.run_cycle(tickers, as_of)

    return {
        "as_of": record.day.isoformat(),
        "mandate": mandate.to_dict(),
        "model_weights": mandate.normalized_weights(),
        "equity": record.equity_after,
        "exposure": fund.exposure(tickers, as_of),
        "risk_notes": record.risk_notes,
        "prices": record.prices,
        "decisions": [
            {
                "ticker": d.ticker,
                "action": d.action,
                "current_weight": d.current_weight,
                "target_weight": d.target_weight,
                "conviction": d.conviction,
                "score": d.score,
                "rationale": d.rationale,
                "signals": [
                    {
                        "model": s.model,
                        "direction": s.direction,
                        "conviction": s.conviction,
                        "score": round(s.score, 4),
                        "contribution": round(mandate.normalized_weights().get(s.model, 0.0) * s.score, 4),
                        "rationale": s.rationale,
                        "metrics": {k: v for k, v in s.metrics.items() if isinstance(v, (int, float, str))},
                    }
                    for s in sorted(d.signals, key=lambda s: -abs(s.score))
                ],
            }
            for d in sorted(record.decisions, key=lambda d: -d.conviction)
        ],
        "orders": [{"ticker": o.ticker, "side": o.side, "shares": o.shares, "reason": o.reason} for o in record.orders],
    }

def api_backtest(body: dict) -> dict:
    mandate = _mandate_from(body)
    tickers = _tickers_from(body)
    start, end = _window(body)
    result = _cached_backtest(mandate, tickers, start, end)

    # Charts do not need 1,500 points; the browser does not need to
    # download them. Downsample by stride, always keeping the endpoints.
    stride = max(1, -(-len(result.equity) // 600))
    idx = list(range(0, len(result.equity), stride))
    if idx[-1] != len(result.equity) - 1:
        idx.append(len(result.equity) - 1)

    return {
        "mandate": mandate.to_dict(),
        "tickers": tickers,
        "metrics": result.metrics,
        "series": {
            "dates": [result.dates[i].isoformat() for i in idx],
            "equity": [round(result.equity[i], 2) for i in idx],
            "benchmark": [round(result.benchmark[i], 2) for i in idx] if result.benchmark else None,
        },
        "positions": result.final_positions,
        "cycles": [
            {
                "day": c.day.isoformat(),
                "equity": c.equity_after,
                "buys": sum(1 for o in c.orders if o.side == "buy"),
                "sells": sum(1 for o in c.orders if o.side == "sell"),
                "risk_notes": c.risk_notes,
            }
            for c in result.cycles[-40:]
        ],
    }


# ---- input parsing --------------------------------------------------------


def _mandate_from(body: dict) -> Mandate:
    raw = body.get("mandate")
    if not raw:
        raise ApiError("no mandate supplied")
    if isinstance(raw, str):
        return Mandate.load(raw)
    mandate = Mandate.from_dict(raw)
    if (override := body.get("provider")):
        if override not in PROVIDERS:
            raise ApiError(f"unknown provider {override!r}")
        mandate.data_provider = override
    return mandate


def _tickers_from(body: dict) -> list[str]:
    raw = body.get("tickers") or []
    if isinstance(raw, str):
        raw = raw.replace(" ", ",").split(",")
    out, seen = [], set()
    for t in raw:
        sym = str(t).strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            out.append(sym)
    if not out:
        raise ApiError("no tickers supplied")
    if len(out) > MAX_TICKERS:
        raise ApiError(f"at most {MAX_TICKERS} tickers per run (got {len(out)})")
    return out


def _date_from(value) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError as exc:
        raise ApiError(f"bad date {value!r}, expected YYYY-MM-DD") from exc


# ---- entry point ----------------------------------------------------------


class InsecureExposure(RuntimeError):
    """Raised rather than quietly serving a keyed backend to the whole internet."""


def serve(
    host: str = "127.0.0.1",
    port: int = 8420,
    mandate_dir: Path | None = None,
    open_browser: bool = True,
    token: str | None = None,
    allow_origins: tuple[str, ...] = (),
) -> int:
    if not (WEB_ROOT / "index.html").is_file():
        raise FileNotFoundError(f"web assets missing at {WEB_ROOT}; reinstall the package")

    token = token or os.environ.get("AIHF_TOKEN") or None
    public = host not in ("127.0.0.1", "localhost", "::1")

    # A public bind with a vendor key in the environment and no token is an
    # open tab on someone else's account. Refuse rather than warn.
    if public and not token:
        raise InsecureExposure(
            f"refusing to bind {host} without an access token.\n"
            "  Set AIHF_TOKEN (or pass --token). Generate one with:\n"
            "      python -c \"import secrets; print(secrets.token_urlsafe(32))\"\n"
            "  Use --host 127.0.0.1 for local, unauthenticated use."
        )

    handler = partial(Handler, mandate_dir=mandate_dir, token=token, allow_origins=tuple(allow_origins))
    with ThreadingHTTPServer((host, port), handler) as httpd:
        url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}"
        print(f"\n  aihf desk running at {url}")
        print(f"  auth: {'bearer token required' if token else 'none (localhost only)'}")
        if allow_origins:
            print(f"  CORS: {', '.join(allow_origins)}")
        keyed = [k for k in ("FINANCIAL_DATASETS_API_KEY", "ANTHROPIC_API_KEY") if os.environ.get(k)]
        if keyed:
            print(f"  keys present: {', '.join(keyed)}")
        print("  research software — no orders are placed. ctrl-c to stop.\n")
        if open_browser:
            threading.Timer(0.5, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n  stopped.\n")
    return 0


# ---- downloads ------------------------------------------------------------


def _cache_key(mandate: Mandate, tickers: list[str], start: date, end: date) -> str:
    blob = json.dumps([mandate.to_dict(), tickers, start.isoformat(), end.isoformat()], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _cached_backtest(mandate: Mandate, tickers: list[str], start: date, end: date) -> BacktestResult:
    """Memoize the last few results.

    The tearsheet needs the full BacktestResult, not the downsampled series the
    API returns, so without this every download would silently re-run the whole
    walk-forward — the most expensive thing the system does.
    """
    key = _cache_key(mandate, tickers, start, end)
    hit = _RESULT_CACHE.get(key)
    if hit is not None:
        _RESULT_CACHE.move_to_end(key)
        return hit
    result = run_backtest(mandate, tickers, start, end)
    _RESULT_CACHE[key] = result
    while len(_RESULT_CACHE) > _CACHE_SIZE:
        _RESULT_CACHE.popitem(last=False)
    return result


def _window(body: dict) -> tuple[date, date]:
    end = _date_from(body.get("end")) or date.today()
    start = _date_from(body.get("start"))
    if start is None:
        years = float(body.get("years") or 5)
        if not 0.25 <= years <= MAX_BACKTEST_YEARS:
            raise ApiError(f"years must be between 0.25 and {MAX_BACKTEST_YEARS}")
        start = end - timedelta(days=int(365.25 * years))
    if start >= end:
        raise ApiError("start must be before end")
    return start, end


def api_tearsheet(body: dict) -> dict:
    """The full HTML tearsheet for a backtest, ready to save or print."""
    from .report import build_html

    mandate = _mandate_from(body)
    tickers = _tickers_from(body)
    start, end = _window(body)
    result = _cached_backtest(mandate, tickers, start, end)
    stamp = f"{result.dates[0]}_{result.dates[-1]}"
    return {
        "filename": f"{mandate.slug()}_{stamp}_tearsheet.html",
        "mime": "text/html",
        "content": build_html(result),
    }
