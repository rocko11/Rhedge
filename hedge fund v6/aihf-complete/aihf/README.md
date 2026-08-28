# aihf — a multi-model systematic equity desk

A working implementation of the "AI hedge fund" idea: a set of pluggable alpha
models vote on a universe, a risk manager enforces a mandate, a portfolio
manager sizes and executes, and a walk-forward backtester tells you whether any
of it survived contact with costs.

Architecturally it follows [virattt/ai-hedge-fund](https://github.com/virattt/ai-hedge-fund)
— mandate as a first-class object, investor logic as backtestable alpha models —
but the code here is its own, and it differs in three ways that mattered while
building it:

- **It runs with zero API keys.** A deterministic synthetic market ships with
  the package, so the whole pipeline is exercisable and testable offline. Live
  providers are drop-in.
- **The models are strategies, not personas.** Each one is an explicit,
  auditable scorecard for a school of investing — deep value, quality, growth,
  momentum, intrinsic valuation, sentiment. None of them impersonates a real
  investor or puts invented reasoning in anyone's mouth.
- **The LLM is a minority voice, not the strategy.** It sees the same
  point-in-time fact sheet as everything else and gets a configurable slice of
  the vote. If the key is missing or the call fails, it abstains and the desk
  carries on.

## Disclaimer

Research software. It places no orders, connects to no broker, and is not
investment advice. Backtested results are hypothetical, benefit from hindsight
in universe selection, and are not evidence of future performance.

---

## Install

```bash
pip install -e ".[dev]"           # core: numpy + pyyaml
pip install -e ".[all]"           # + live data providers and the Anthropic SDK
```

## The app

```bash
aihf serve                 # http://localhost:8420, opens your browser
```

A single-page desk over the same engine — no build step, no CDN, no
JavaScript framework, and no extra dependency. Edit the mandate in the left
rail, run a cycle, and read the **conviction ledger**: one row per name showing
the blended score as a diverging bar, expandable into every model's individual
vote and its reasoning. That is the thing the CLI cannot show you — not *what*
the desk decided, but *which model talked it into that*.

The backtest tab walks the same mandate through history and draws the equity
curve with the underwater band beneath it on a shared axis.

**Getting data out.** Both views have a download panel. The cycle view exports
decisions, *every model's individual vote*, orders, the full cycle record, and
the mandate. The backtest view exports the rendered tearsheet, the equity curve
(with benchmark), the ending book, the cycle log, and metrics. CSV files are
properly quoted, so a rationale containing a comma stays in one column.

The tearsheet is rendered server-side from the cached backtest, so pressing the
button reuses the walk-forward rather than silently re-running it.

The server binds to `127.0.0.1` and has no authentication, because it is a
single-user research tool. `--host 0.0.0.0` hands anyone who can reach the port
the ability to spend your data-vendor and LLM quota.

```bash
aihf serve --port 9000 --mandates ./mandates --no-browser
```

| endpoint | does |
|---|---|
| `GET /api/config` | models, providers, cadences, saved mandates |
| `POST /api/run` | one cycle → decisions, per-model signals, orders, risk notes |
| `POST /api/backtest` | walk-forward → metrics, downsampled series, ending book |
| `POST /api/tearsheet` | the rendered HTML tearsheet for a backtest (cached) |

## Deploying it

Netlify, GitHub Pages, Cloudflare Pages and friends serve files — they do not
run a Python process. So `aihf build` produces a static site that runs the
**real package** in the browser under Pyodide (CPython compiled to
WebAssembly), rather than a JavaScript reimplementation that would drift from
the tested one.

```bash
aihf build --out dist          # ~200 KB, no build step, no backend
npx netlify-cli deploy --dir dist --prod
```

Or drag `dist/` onto <https://app.netlify.com/drop>. `netlify.toml` and
`_headers` are written for you. Serve it over http, not `file://` — the bridge
fetches `aihf-src.json`, which `file://` blocks.

The UI is byte-identical to the one `aihf serve` uses; the build only injects a
bridge script that answers `/api/*` from the same `api_config` / `api_run` /
`api_backtest` functions the HTTP server calls. One frontend, one engine, two
targets — a test asserts the build may only *add* to the served UI, never fork
it.

**If the deployed site does not load**

The page tells you which failure it hit rather than showing a blank screen:

| what you see | cause |
|---|---|
| "must be served over http" | opened as a `file://` path — deploy it or `python -m http.server -d dist` |
| "no Pyodide build could be loaded", with the URLs listed | the CDN is blocked by a network policy, an extension, or a dead pin. Rebuild with `--pyodide-url <base>/` |
| "aihf-src.json missing from the deploy" | only `index.html` was uploaded — deploy the whole folder |
| "incomplete config" | the engine started but answered wrong; check the browser console |
| Netlify 404 on a sub-path | `_redirects` did not ship; redeploy the full folder |

The bridge tries the pinned Pyodide version first, then three fallbacks, and
names every URL it attempted. Open the browser console for the full trace.

**Live data on the static build (no second host)**

A Netlify Function proxies the vendor, so the key lives in Netlify's own
environment and never reaches the browser:

1. Deploy the site (the build ships `netlify/functions/vendor.js`).
2. Site configuration → Environment variables → add
   `FINANCIAL_DATASETS_API_KEY`.
3. Redeploy, then pick **financialdatasets** in the Data dropdown.

The proxy forwards only the four endpoints the provider uses — an open
forwarder would let anyone route arbitrary requests through your key. The
default stays synthetic so nobody spends quota by accident on first load.

**Known limits of the static build**

- **Synthetic data only**, enforced rather than merely documented: a public
  static site has nowhere safe to keep a vendor key, and yfinance is
  CORS-blocked. The numbers exercise the pipeline and say nothing about any
  real security.
- **First load pulls ~10 MB** of Pyodide and numpy from a CDN, then caches.
- **No OS threads in WASM.** The engine probes for them and falls back to a
  serial map, so it is several times slower than native. Cycles stay quick;
  long backtests are the slow path.

## Real market data

Real data means a Python process, and a public endpoint holding a vendor key
is someone else's free quota unless you gate it. `aihf serve` **refuses to bind
a public interface** without `AIHF_TOKEN` set, so a misconfigured deploy fails
at startup rather than quietly working.

**1. Check the vendor before trusting a backtest to it**

```bash
export FINANCIAL_DATASETS_API_KEY=...
aihf check --provider financialdatasets --ticker AAPL
```

Reports key presence, reachability, how many bars came back, and how many core
fundamental fields actually mapped. That last one matters: a mis-keyed vendor
field arrives as `None`, which the scorecards treat as "no data" and quietly
downgrade to low conviction — it does not raise.

**2. Deploy the backend.** `Dockerfile`, `render.yaml`, `fly.toml` and a
`Procfile` are included.

```bash
export AIHF_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
fly secrets set AIHF_TOKEN=$AIHF_TOKEN FINANCIAL_DATASETS_API_KEY=... \
                AIHF_ALLOW_ORIGIN=https://your-site.netlify.app
fly deploy
```

**3. Point the static frontend at it**

```bash
aihf build --out dist --api-base https://your-backend.fly.dev
npx netlify-cli deploy --dir dist --prod
```

The remote build ships no Python — the browser calls your backend. It asks for
the desk token (`AIHF_TOKEN`), which gates only this API; the **vendor key never
leaves the server**. A rejected token clears itself and re-prompts instead of
failing silently on every click.

**4. Use the data.** Set `data_provider: financialdatasets` in the mandate, or
override per run with `--provider`.

| provider | key | point-in-time | use for |
|---|---|---|---|
| `financialdatasets` | yes | yes | backtests and live cycles |
| `yfinance` | no | **no** | live cycles only — fundamentals are as-of-today, so backtests look ahead |
| `synthetic` | no | yes | development, and the only option in a static build |

## Sixty seconds on the command line

```bash
aihf models                                   # what's available to vote
aihf init mandates/balanced.yaml              # write a starter desk

# one rebalance cycle, printed as decisions
aihf run mandates/balanced.yaml --tickers AAPL,MSFT,NVDA,JPM,XOM,PG,KO,UNH

# walk it through history and write a tearsheet
aihf backtest mandates/balanced.yaml \
  --tickers AAPL,MSFT,NVDA,JPM,XOM,PG,KO,UNH,HD,CAT,LIN,MRK \
  --years 6 --report tearsheet.html
```

Everything above runs on synthetic data out of the box. Add
`--provider financialdatasets` (with a key) for real history.

```
  TICKER  ACTION       NOW   TARGET   CONV   RATIONALE
  AAPL    BUY         0.0%    15.0%   0.54   blended +0.54; drivers: quality +0.23, valuation +0.15
  XOM     BUY         0.0%    15.0%   0.37   blended +0.37; drivers: quality +0.19, growth +0.11
  JPM     HOLD        0.0%     0.0%   0.11   blended -0.11; drivers: value -0.07, valuation -0.04

risk ───────────────────────────────────────────────────────────────────
  · capped 3 name(s) at 15% (AAPL, HD, XOM); budget redistributed
  · vol target 12% vs est 14% -> scale 0.84
  · turnover 52% throttled to 25%
```

## As a library

```python
from datetime import date
from aihf import Fund, Mandate, run_backtest

mandate = Mandate.load("mandates/balanced.yaml")

record = Fund(mandate).run_cycle(["AAPL", "MSFT", "NVDA"], date(2024, 6, 28))
for d in record.decisions:
    print(d.ticker, d.action, d.target_weight, d.rationale)

result = run_backtest(mandate, ["AAPL", "MSFT", "NVDA"], date(2020, 1, 1), date(2024, 12, 31))
print("\n".join(result.summary_lines()))
```

---

## How a cycle works

```
universe ──> point-in-time context ──> alpha models ──> blended score
                (bars, fundamentals,     (parallel,        (weighted by
                 news, insiders)          independent)      the mandate)
                                                                │
     fills <── executor <── risk manager <── target weights <────┘
   (costs,      (whole      (caps, exposure,   (conviction-
    slippage)    shares)     vol target,        proportional)
                             drawdown stop,
                             turnover budget)
```

Every cycle returns a `CycleRecord` holding each model's signal and rationale,
the blended decision, the risk manager's edits, and the resulting orders. If you
cannot reconstruct why a position exists from that record alone, that is a bug.

### The alpha models

| key | what it scores |
|---|---|
| `value` | Statistical cheapness with a balance-sheet safety check (Graham-and-Dodd style) |
| `quality` | Durable high returns on capital, conservatively funded |
| `growth` | Revenue expansion backed by improving margins and self-funded cash |
| `momentum` | 12-1 and 3m trend, moving-average state, drawdown, risk-adjusted trend |
| `valuation` | Two-stage FCF discount plus an owner-earnings cross-check → margin of safety |
| `sentiment` | News tone and net insider buying (low weight on purpose — it is noisy) |
| `llm_analyst` | Language-model judgement over the same fact sheet, in strict JSON |

Models score a `Scorecard` of weighted checks. A check whose input is missing is
**dropped, not failed** — thin fundamental coverage produces a low-confidence
signal rather than a spuriously bearish one, and coverage caps how much
conviction the model is allowed to express.

### Adding one

```python
from aihf.alpha import register
from aihf.alpha.base import AlphaModel

@register
class ShortInterestModel(AlphaModel):
    key = "short_interest"
    label = "Short Interest"
    description = "Fades crowded shorts."

    def evaluate(self, ctx):
        card = self.new_card(ctx)
        card.graded("days to cover", ctx.fundamentals and ..., 1.0, 8.0, weight=2.0)
        return card.to_signal(headline="Crowding:")
```

Then name it in a mandate's `alpha_models` block. Nothing else changes. An
exception inside `evaluate` is caught and returned as a neutral, zero-conviction
signal — one broken model must not take down the desk.

### The mandate

A mandate describes the desk — models, weights, risk, capital, cadence — and
**never names tickers**. The universe is supplied per run. That separation is
what lets the same desk be pointed at different universes and compared honestly.

```yaml
name: Balanced Multi-Strategy
rebalance: monthly          # daily | weekly | monthly | quarterly
starting_capital: 1000000
benchmark: SPY
data_provider: synthetic    # synthetic | financialdatasets | yfinance

alpha_models:               # relative weights, normalized at load
  quality: 1.5
  value: 1.2
  momentum: 1.0

risk:
  max_position_weight: 0.15     # hard per-name cap
  max_gross_exposure: 1.0       # Σ|w|
  max_net_exposure: 1.0         # Σw
  max_names: 12
  allow_shorts: false
  cash_floor: 0.03
  max_drawdown_stop: 0.25       # halve gross when breached; null disables
  vol_target: 0.12              # annualized; scales gross. null disables
  max_turnover_per_cycle: 0.25  # throttles toward target, not to it

costs:
  commission_bps: 1.0           # per side
  slippage_bps: 5.0             # per side
  borrow_bps_annual: 50.0
  cash_yield_annual: 0.04

llm:
  enabled: false
  model: claude-sonnet-4-6
  weight: 0.2
```

Limits are applied in a deliberate order — prohibitions, then concentration,
then portfolio-level exposure, then turnover — because later steps assume
earlier ones already hold. Two details worth knowing:

- **The position cap redistributes.** Capping alone would leak the excess to
  cash, turning a concentration limit into an unintended de-risking event.
  Excess is refilled in proportion to conviction, so the models' ranking
  survives the cap.
- **Vol targeting can scale up**, so the per-name cap is re-applied afterward.
  The cap always wins.

### Data providers

| provider | key needed | point-in-time? | notes |
|---|---|---|---|
| `synthetic` | no | yes | Deterministic sandbox. Shared market factor, vol regimes, gap events, coherent fundamentals. |
| `financialdatasets` | `FINANCIAL_DATASETS_API_KEY` | yes | Prices, fundamentals, news, insider trades. |
| `yfinance` | no | **no** | Free prices; fundamentals are stated as-of-today. Fine live, look-ahead in a backtest — the CLI warns. |

Providers are wrapped in a cache, so a 75-cycle backtest costs one fetch per
ticker rather than 75.

---

## What this does not do

Worth reading before you draw conclusions from any number it prints.

- **No live trading.** No broker, no order routing, no reconciliation. It is a
  research loop.
- **The universe is handed to it.** Backtesting today's index members over five
  years is survivorship bias, and this tool cannot detect that you have done it.
- **Costs are modelled, not measured.** Fixed bps for commission and slippage.
  Real market impact scales with size and thins out in a crisis, exactly when
  you need to trade.
- **Correlation is assumed.** The vol targeter uses a uniform 0.4 pairwise
  correlation rather than an estimated covariance matrix — deliberately crude,
  because covariance estimated on short samples is the part of a risk model most
  likely to be confidently wrong.
- **Every knob is an overfitting opportunity.** Six models, a dozen limits, and
  a scorecard threshold each is enough to fit anything in hindsight. Hold out a
  window you do not look at.
- **Synthetic results mean nothing.** The sandbox exercises the pipeline. It is
  not a model of any real security.

## Development

```bash
pytest -q          # 110 tests
ruff check .
```

The suite covers the things that are easy to get quietly wrong: that execution
conserves value net of costs, that the executor never overdraws cash, that
orders are whole shares, that a cap redistributes instead of leaking to cash,
that the drawdown stop actually fires, that a broken model degrades to neutral,
and that two identical backtests produce identical equity curves.

`tests/test_server.py` spins up the real HTTP server on an ephemeral port rather
than calling handler methods directly, so routing, validation and JSON
serialization are actually exercised — including that a signed `score` always
agrees with its `conviction`, since the UI draws every diverging bar from it and
a sign error there would point all of them the wrong way.

## License

MIT.
