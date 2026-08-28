"""aihf — a multi-model systematic equity research desk.

Research software. It places no orders, connects to no broker, and is not
investment advice.

Quick start::

    from aihf import Fund, Mandate
    from aihf.mandate import DEFAULT_MANDATE

    fund = Fund(Mandate.from_dict(DEFAULT_MANDATE))
    record = fund.run_cycle(["AAPL", "MSFT", "NVDA"], date.today())
"""

__version__ = "0.1.0"

from .backtest import BacktestResult, run_backtest
from .engine import Fund, FundState
from .mandate import Costs, LLMConfig, Mandate, RiskLimits
from .portfolio import Executor, PortfolioManager
from .risk import RiskManager
from .types import CycleRecord, Decision, Order, Portfolio, Position, Signal

__all__ = [
    "BacktestResult",
    "Costs",
    "CycleRecord",
    "Decision",
    "Executor",
    "Fund",
    "FundState",
    "LLMConfig",
    "Mandate",
    "Order",
    "Portfolio",
    "PortfolioManager",
    "Position",
    "RiskLimits",
    "RiskManager",
    "Signal",
    "__version__",
    "run_backtest",
]
