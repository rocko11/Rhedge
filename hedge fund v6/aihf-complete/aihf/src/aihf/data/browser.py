"""Live data from inside the browser.

Pyodide has no sockets, so `requests` cannot work there. And a static site has
nowhere safe to keep a vendor key — putting one in the bundle publishes it.

Both problems have the same answer: a same-origin proxy. A tiny serverless
function holds the key and forwards the request; the browser calls the proxy,
so there is no CORS problem and no key in the bundle. This provider is the
client half of that arrangement, and it reuses the parsing of the normal
Financial Datasets adapter — only the transport differs.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlencode

from .remote import FinancialDatasetsProvider, ProviderUnavailable

#: Same-origin path served by the deployed function.
DEFAULT_PROXY = "/.netlify/functions/vendor"


def in_browser() -> bool:
    try:
        import js  # noqa: F401  (only importable under Pyodide)

        return True
    except ImportError:
        return False


class ProxiedFinancialDatasets(FinancialDatasetsProvider):
    """Financial Datasets over a same-origin proxy, using synchronous XHR.

    Synchronous XHR on the main thread is deprecated, and for good reason — it
    blocks the tab. It is used here deliberately: the alpha models are ordinary
    synchronous Python, and rewriting the whole engine to be async purely to
    satisfy the browser would fork it from the code the tests cover. The engine
    already runs single-threaded under WASM, so the tab is blocked during a
    cycle either way.
    """

    name = "financialdatasets-proxy"

    def __init__(self, proxy: str = DEFAULT_PROXY, timeout: int = 30) -> None:
        if not in_browser():
            raise ProviderUnavailable(
                "the proxied provider only runs inside the browser build. "
                "Outside it, use --provider financialdatasets with FINANCIAL_DATASETS_API_KEY set."
            )
        # Intentionally skips the parent's constructor: there is no key on this
        # side, which is the entire point.
        self.proxy = proxy
        self.timeout = timeout
        self.api_key = None

    def _get(self, path: str, **params: Any) -> dict:
        from js import XMLHttpRequest

        query = {k: v for k, v in params.items() if v is not None}
        query["__path"] = path
        url = f"{self.proxy}?{urlencode(query)}"

        xhr = XMLHttpRequest.new()
        xhr.open("GET", url, False)
        try:
            xhr.send()
        except Exception as exc:  # network-level failure
            raise ProviderUnavailable(f"could not reach the data proxy: {exc}") from exc

        if xhr.status == 503:
            raise ProviderUnavailable(
                "the site's data proxy has no API key configured. Set "
                "FINANCIAL_DATASETS_API_KEY in the site's environment variables and redeploy."
            )
        if xhr.status == 404:
            raise ProviderUnavailable(
                f"no data proxy at {self.proxy} — this deploy was built without one, "
                "or the host does not run functions."
            )
        if xhr.status == 401:
            raise ProviderUnavailable("the data vendor rejected the proxy's API key (401).")
        if xhr.status == 429:
            raise ProviderUnavailable("data vendor rate limit reached (429). Wait and retry.")
        if xhr.status >= 400:
            raise ProviderUnavailable(f"data proxy returned HTTP {xhr.status}: {str(xhr.responseText)[:200]}")

        try:
            return json.loads(xhr.responseText) or {}
        except json.JSONDecodeError as exc:
            raise ProviderUnavailable(f"data proxy returned invalid JSON: {str(xhr.responseText)[:200]}") from exc
