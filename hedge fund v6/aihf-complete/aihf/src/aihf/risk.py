"""Risk management.

The risk manager takes the portfolio manager's *wishes* and turns them into
something the mandate actually permits. It is the last word: no target weight
reaches the execution layer without passing through here.

Limits are applied in a deliberate order — hard prohibitions first, then
concentration, then portfolio-level exposure, then turnover — because later
steps assume earlier ones already hold.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mandate import Mandate
from .types import Portfolio


@dataclass
class RiskReport:
    targets: dict[str, float]
    notes: list[str] = field(default_factory=list)
    scaled_by: float = 1.0
    breached: list[str] = field(default_factory=list)


class RiskManager:
    def __init__(self, mandate: Mandate) -> None:
        self.m = mandate
        self.limits = mandate.risk

    def apply(
        self,
        proposed: dict[str, float],
        portfolio: Portfolio,
        prices: dict[str, float],
        *,
        equity_curve: list[float] | None = None,
        vol_estimates: dict[str, float] | None = None,
    ) -> RiskReport:
        lim = self.limits
        targets = dict(proposed)
        notes: list[str] = []
        breached: list[str] = []

        # 1. Shorting prohibition.
        if not lim.allow_shorts:
            shorted = [t for t, w in targets.items() if w < 0]
            if shorted:
                notes.append(f"shorts disallowed; zeroed {len(shorted)} name(s)")
            targets = {t: max(w, 0.0) for t, w in targets.items()}

        # 2. Per-name concentration cap, with the freed budget redistributed.
        #    Capping alone would silently leak the excess to cash, which turns
        #    a concentration limit into an unintended de-risking event.
        targets, capped = self._cap_and_refill(targets, sum(abs(w) for w in targets.values()))
        if capped:
            notes.append(
                f"capped {len(capped)} name(s) at {lim.max_position_weight:.0%} "
                f"({', '.join(sorted(capped)[:5])}); budget redistributed"
            )
            breached.append("max_position_weight")

        # 3. Name-count cap — keep the highest-conviction sleeves.
        live = {t: w for t, w in targets.items() if abs(w) > 1e-6}
        if len(live) > lim.max_names:
            keep = sorted(live, key=lambda t: abs(live[t]), reverse=True)[: lim.max_names]
            dropped = len(live) - len(keep)
            targets = {t: (w if t in keep else 0.0) for t, w in targets.items()}
            notes.append(f"trimmed to {lim.max_names} names ({dropped} dropped)")
            breached.append("max_names")

        scale = 1.0

        # 4. Volatility targeting.
        if lim.vol_target and vol_estimates:
            port_vol = self._portfolio_vol(targets, vol_estimates)
            if port_vol and port_vol > 0:
                v_scale = float(np.clip(lim.vol_target / port_vol, 0.15, 1.5))
                if abs(v_scale - 1) > 0.02:
                    scale *= v_scale
                    notes.append(f"vol target {lim.vol_target:.0%} vs est {port_vol:.0%} -> scale {v_scale:.2f}")

        # 5. Drawdown circuit breaker.
        if lim.max_drawdown_stop and equity_curve and len(equity_curve) > 1:
            arr = np.array(equity_curve, dtype=float)
            dd = float(arr[-1] / np.maximum.accumulate(arr)[-1] - 1)
            if dd <= -lim.max_drawdown_stop:
                scale *= 0.5
                notes.append(f"DRAWDOWN STOP: {dd:.1%} breached {-lim.max_drawdown_stop:.0%}; gross halved")
                breached.append("max_drawdown_stop")

        if scale != 1.0:
            targets = {t: w * scale for t, w in targets.items()}
            # Vol targeting can scale *up*, which would push names back through
            # the concentration cap. The cap is a hard limit, so it wins.
            if scale > 1.0:
                targets, recapped = self._cap_and_refill(targets, sum(abs(w) for w in targets.values()))
                if recapped:
                    notes.append(f"re-capped {len(recapped)} name(s) after vol scaling")

        # 6. Cash floor and gross/net exposure caps.
        gross_cap = min(lim.max_gross_exposure, 1.0 - lim.cash_floor)
        gross = sum(abs(w) for w in targets.values())
        if gross > gross_cap + 1e-9:
            f = gross_cap / gross
            targets = {t: w * f for t, w in targets.items()}
            scale *= f
            notes.append(f"gross {gross:.0%} -> {gross_cap:.0%}")
            breached.append("max_gross_exposure")

        net = sum(targets.values())
        if net > lim.max_net_exposure + 1e-9 and net > 0:
            f = lim.max_net_exposure / net
            targets = {t: w * f if w > 0 else w for t, w in targets.items()}
            notes.append(f"net long {net:.0%} -> {lim.max_net_exposure:.0%}")
            breached.append("max_net_exposure")
        elif net < lim.min_net_exposure - 1e-9 and net < 0:
            f = lim.min_net_exposure / net
            targets = {t: w * f if w < 0 else w for t, w in targets.items()}
            notes.append(f"net short {net:.0%} -> {lim.min_net_exposure:.0%}")
            breached.append("min_net_exposure")

        # 7. Turnover budget — throttle toward current weights rather than
        #    abandoning the trade entirely.
        if lim.max_turnover_per_cycle < 1.0:
            current = {t: portfolio.weight(t, prices) for t in set(targets) | set(portfolio.positions)}
            turnover = sum(abs(targets.get(t, 0.0) - current.get(t, 0.0)) for t in current)
            if turnover > lim.max_turnover_per_cycle + 1e-9:
                f = lim.max_turnover_per_cycle / turnover
                targets = {
                    t: current.get(t, 0.0) + f * (targets.get(t, 0.0) - current.get(t, 0.0)) for t in set(targets) | set(current)
                }
                notes.append(f"turnover {turnover:.0%} throttled to {lim.max_turnover_per_cycle:.0%}")
                breached.append("max_turnover_per_cycle")

        targets = {t: round(w, 6) for t, w in targets.items() if abs(w) > 1e-5}
        if not notes:
            notes.append("all limits satisfied")
        return RiskReport(targets=targets, notes=notes, scaled_by=scale, breached=breached)

    def _cap_and_refill(self, targets: dict[str, float], budget: float) -> tuple[dict[str, float], list[str]]:
        """Water-filling: cap the overweights, push the excess into the names
        with room left, repeat until nothing is over the cap or nothing has room."""
        cap = self.limits.max_position_weight
        out = dict(targets)
        capped: set[str] = set()
        for _ in range(12):
            over = {t: w for t, w in out.items() if abs(w) > cap + 1e-9}
            if not over:
                break
            capped |= set(over)
            excess = sum(abs(w) - cap for w in over.values())
            for t in over:
                out[t] = float(np.sign(out[t]) * cap)
            # Redistribute in proportion to conviction, not to headroom:
            # headroom-proportional refill equalizes everything at the cap and
            # throws away the ranking the alpha models just produced.
            free = {t: abs(w) for t, w in out.items() if t not in capped and abs(w) > 1e-9}
            room = sum(cap - w for w in free.values())
            total_free = sum(free.values())
            if total_free <= 1e-9 or room <= 1e-9 or excess <= 1e-9:
                break
            spread = min(excess, room)
            for t, w in free.items():
                out[t] += float(np.sign(out[t]) * spread * w / total_free)
        return out, sorted(capped)

    @staticmethod
    def _portfolio_vol(targets: dict[str, float], vols: dict[str, float]) -> float | None:
        """Crude portfolio vol assuming a uniform 0.4 pairwise correlation.

        A full covariance estimate is better, but it is also the part of a risk
        model most likely to be confidently wrong on short samples. This keeps
        the diversification benefit without pretending to precision.
        """
        names = [t for t in targets if t in vols and abs(targets[t]) > 1e-6]
        if not names:
            return None
        w = np.array([targets[t] for t in names])
        v = np.array([vols[t] for t in names])
        rho = 0.4
        var = float((w**2 * v**2).sum() + rho * ((w * v).sum() ** 2 - (w**2 * v**2).sum()))
        return float(np.sqrt(max(var, 0.0)))
