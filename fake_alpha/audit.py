"""Core checks for fake-alpha.

Everything here is plain standard-library Python on purpose. An audit tool
that needs a 400 MB install before it will tell you your Sharpe ratio is
suspicious is not much of an audit tool.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev

EULER_GAMMA = 0.5772156649015329


@dataclass
class Check:
    name: str
    status: str  # "pass", "warn", or "fail"
    detail: str


@dataclass
class AuditResult:
    n_periods: int
    total_return: float
    sharpe: float
    deflated_sharpe_probability: float | None
    max_drawdown: float
    win_rate: float
    profit_factor: float | None
    skew: float
    excess_kurtosis: float
    lag1_autocorrelation: float
    top5_concentration: float
    checks: list[Check] = field(default_factory=list)

    @property
    def score(self) -> int:
        """0-100. Starts at 100, loses points for every red flag."""
        points = 100
        for check in self.checks:
            if check.status == "fail":
                points -= 18
            elif check.status == "warn":
                points -= 7
        return max(0, points)

    @property
    def verdict(self) -> str:
        if self.score >= 85:
            return "looks plausible (which is not the same as good)"
        if self.score >= 65:
            return "some questions worth answering before you believe it"
        if self.score >= 40:
            return "probably flattering itself"
        return "fake alpha until proven otherwise"

    def to_dict(self) -> dict:
        return {
            "n_periods": self.n_periods,
            "total_return": round(self.total_return, 6),
            "sharpe": round(self.sharpe, 4),
            "deflated_sharpe_probability": (
                None
                if self.deflated_sharpe_probability is None
                else round(self.deflated_sharpe_probability, 4)
            ),
            "max_drawdown": round(self.max_drawdown, 6),
            "win_rate": round(self.win_rate, 4),
            "profit_factor": (
                None if self.profit_factor is None else round(self.profit_factor, 4)
            ),
            "skew": round(self.skew, 4),
            "excess_kurtosis": round(self.excess_kurtosis, 4),
            "lag1_autocorrelation": round(self.lag1_autocorrelation, 4),
            "top5_concentration": round(self.top5_concentration, 4),
            "score": self.score,
            "verdict": self.verdict,
            "checks": [vars(c) for c in self.checks],
        }


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def sharpe_ratio(returns: list[float], periods_per_year: float = 365) -> float:
    if len(returns) < 2:
        return 0.0
    sd = pstdev(returns)
    if sd == 0:
        return 0.0
    return mean(returns) / sd * math.sqrt(periods_per_year)


def max_drawdown(returns: list[float]) -> float:
    equity = 1.0
    peak = 1.0
    worst = 0.0
    for r in returns:
        equity *= 1.0 + r
        peak = max(peak, equity)
        if peak > 0:
            worst = min(worst, equity / peak - 1.0)
    return worst


def _moments(returns: list[float]) -> tuple[float, float]:
    sd = pstdev(returns)
    if sd == 0 or len(returns) < 3:
        return 0.0, 0.0
    mu = mean(returns)
    skew = mean([((r - mu) / sd) ** 3 for r in returns])
    kurt = mean([((r - mu) / sd) ** 4 for r in returns]) - 3.0
    return skew, kurt


def _autocorrelation(returns: list[float]) -> float:
    if len(returns) < 3:
        return 0.0
    mu = mean(returns)
    denom = sum((r - mu) ** 2 for r in returns)
    if denom == 0:
        return 0.0
    numer = sum(
        (returns[i] - mu) * (returns[i - 1] - mu) for i in range(1, len(returns))
    )
    return numer / denom


def deflated_sharpe_probability(
    returns: list[float],
    trials: int,
    periods_per_year: float = 365,
) -> float | None:
    """Probability the true Sharpe beats what luck alone would produce.

    Simplified Bailey & Lopez de Prado deflated Sharpe. ``trials`` is how
    many strategy variants you (honestly) tried before picking this one.
    If you tried 500 parameter combos and report the best, the bar is not
    zero anymore, and this is the part people quietly skip.
    """
    n = len(returns)
    if n < 3 or trials < 1:
        return None
    sd = pstdev(returns)
    if sd == 0:
        return None
    # Per-period Sharpe, not annualized: the formula wants it that way.
    sr = mean(returns) / sd
    skew, kurt = _moments(returns)

    if trials == 1:
        expected_max_sr = 0.0
    else:
        # Expected maximum Sharpe across `trials` independent tries,
        # assuming the cross-trial Sharpe dispersion is ~1/sqrt(n).
        z1 = _normal_ppf(1.0 - 1.0 / trials)
        z2 = _normal_ppf(1.0 - 1.0 / (trials * math.e))
        expected_max_sr = ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2) / math.sqrt(n)

    variance_term = 1.0 - skew * sr + ((kurt + 2.0) / 4.0) * sr * sr
    if variance_term <= 0:
        return None
    z = (sr - expected_max_sr) * math.sqrt(n - 1) / math.sqrt(variance_term)
    return _normal_cdf(z)


def _normal_ppf(p: float) -> float:
    """Inverse normal CDF (Acklam's approximation, plenty accurate here)."""
    if p <= 0:
        return -8.0
    if p >= 1:
        return 8.0
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    p_low, p_high = 0.02425, 1 - 0.02425
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > p_high:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def audit_returns(
    returns: list[float],
    *,
    periods_per_year: float = 365,
    trials: int = 1,
    fees: list[float] | None = None,
    funding: list[float] | None = None,
    lookahead_rows: int = 0,
    has_cost_columns: bool = False,
) -> AuditResult:
    if len(returns) < 5:
        raise ValueError("need at least 5 return periods to audit anything")

    sharpe = sharpe_ratio(returns, periods_per_year)
    skew, kurt = _moments(returns)
    wins = [r for r in returns if r > 0]
    losses = [r for r in returns if r < 0]
    profit_factor = (
        sum(wins) / abs(sum(losses)) if losses and sum(losses) != 0 else None
    )
    total = math.prod(1.0 + r for r in returns) - 1.0
    positive_total = sum(wins)
    top5 = sum(sorted(wins, reverse=True)[:5])
    concentration = top5 / positive_total if positive_total > 0 else 0.0
    dsr = deflated_sharpe_probability(returns, trials, periods_per_year)

    result = AuditResult(
        n_periods=len(returns),
        total_return=total,
        sharpe=sharpe,
        deflated_sharpe_probability=dsr,
        max_drawdown=max_drawdown(returns),
        win_rate=len(wins) / len(returns),
        profit_factor=profit_factor,
        skew=skew,
        excess_kurtosis=kurt,
        lag1_autocorrelation=_autocorrelation(returns),
        top5_concentration=concentration,
    )
    checks = result.checks

    # Sample size. A Sharpe ratio from six weeks of daily data is a rumor.
    years = len(returns) / periods_per_year
    if years < 0.25:
        checks.append(Check("sample size", "fail",
                            f"only {len(returns)} periods (~{years:.2f} years); "
                            "almost any Sharpe is achievable by luck over a window this short"))
    elif years < 1:
        checks.append(Check("sample size", "warn",
                            f"{len(returns)} periods (~{years:.2f} years) is thin; "
                            "treat the Sharpe as a rough guess"))
    else:
        checks.append(Check("sample size", "pass",
                            f"{len(returns)} periods (~{years:.1f} years)"))

    # Headline Sharpe sanity.
    if sharpe > 4:
        checks.append(Check("sharpe sanity", "fail",
                            f"annualized Sharpe {sharpe:.2f}. Real strategies almost never "
                            "live up here; check for look-ahead, missing costs, or a "
                            "survivorship-filtered universe first"))
    elif sharpe > 2.5:
        checks.append(Check("sharpe sanity", "warn",
                            f"annualized Sharpe {sharpe:.2f} is top-decile territory; "
                            "possible, but it has to earn the benefit of the doubt"))
    else:
        checks.append(Check("sharpe sanity", "pass",
                            f"annualized Sharpe {sharpe:.2f} is within the range real "
                            "strategies actually produce"))

    # Multiple testing.
    if trials > 1 and dsr is not None:
        if dsr < 0.5:
            checks.append(Check("deflated sharpe", "fail",
                                f"after {trials} trials, probability the edge beats luck "
                                f"is only {dsr:.0%}. The winner's curse is doing the work"))
        elif dsr < 0.9:
            checks.append(Check("deflated sharpe", "warn",
                                f"after {trials} trials, deflated-Sharpe probability is "
                                f"{dsr:.0%}; not the slam dunk the headline number suggests"))
        else:
            checks.append(Check("deflated sharpe", "pass",
                                f"survives {trials} trials with {dsr:.0%} probability"))
    elif trials <= 1:
        checks.append(Check("deflated sharpe", "warn",
                            "trials=1 assumed. If you tuned parameters and picked the "
                            "best run, pass --trials with the honest count"))

    # Costs. The classic: gross returns presented as net.
    if not has_cost_columns:
        checks.append(Check("trading costs", "warn",
                            "no fee/funding columns in the file, so I can't tell whether "
                            "costs were deducted at all. Gross-as-net is the oldest trick "
                            "in the book, usually by accident"))
    else:
        total_fees = sum(fees or [])
        total_funding = sum(funding or [])
        if total_fees == 0 and total_funding == 0:
            checks.append(Check("trading costs", "fail",
                                "fee and funding columns exist but are all zero. "
                                "Either the strategy never trades, or costs were never modeled"))
        else:
            checks.append(Check("trading costs", "pass",
                                f"fees total {total_fees:.4f}, funding total {total_funding:.4f} "
                                "(in return units)"))

    # Look-ahead from timestamps, when the file provides them.
    if lookahead_rows:
        checks.append(Check("look-ahead", "fail",
                            f"{lookahead_rows} row(s) where the signal timestamp is at or "
                            "after the trade timestamp. Same-bar fills on a signal computed "
                            "from that bar's close are future information, full stop"))
    else:
        checks.append(Check("look-ahead", "pass",
                            "no signal/trade timestamp violations found "
                            "(only checked when both columns exist)"))

    # Concentration: five lucky days carrying two years of "alpha".
    if concentration > 0.6 and len(returns) >= 60:
        checks.append(Check("return concentration", "fail",
                            f"top 5 periods are {concentration:.0%} of all gains. "
                            "Remove one good week and the strategy is a different story"))
    elif concentration > 0.4 and len(returns) >= 60:
        checks.append(Check("return concentration", "warn",
                            f"top 5 periods are {concentration:.0%} of all gains; "
                            "a lot rides on a handful of days"))
    else:
        checks.append(Check("return concentration", "pass",
                            f"top 5 periods are {concentration:.0%} of gains"))

    # Smoothing: suspiciously positive autocorrelation often means stale
    # marks, overlapping windows, or returns computed off a moving average.
    if result.lag1_autocorrelation > 0.35:
        checks.append(Check("return smoothing", "warn",
                            f"lag-1 autocorrelation {result.lag1_autocorrelation:.2f}. "
                            "Daily strategy returns this smooth usually mean stale prices "
                            "or overlapping holding windows, and both flatter the Sharpe"))
    else:
        checks.append(Check("return smoothing", "pass",
                            f"lag-1 autocorrelation {result.lag1_autocorrelation:.2f}"))

    # Win rate / payoff shape.
    if result.win_rate > 0.85 and len(returns) >= 60:
        checks.append(Check("win rate", "warn",
                            f"win rate {result.win_rate:.0%}. Strategies that almost never "
                            "lose are usually short volatility in a trench coat; check what "
                            "the worst day looks like, not the average day"))
    else:
        checks.append(Check("win rate", "pass", f"win rate {result.win_rate:.0%}"))

    # Fat tails hiding behind a nice Sharpe.
    if kurt > 10:
        checks.append(Check("tail risk", "warn",
                            f"excess kurtosis {kurt:.1f}. The Sharpe assumes a bell curve; "
                            "this return stream did not get the memo"))
    else:
        checks.append(Check("tail risk", "pass", f"excess kurtosis {kurt:.1f}"))

    return result


_RETURN_COLUMNS = ("return", "returns", "strategy_return", "net_return", "pnl_pct", "ret")
_FEE_COLUMNS = ("fee", "fees", "commission", "trading_cost", "cost")
_FUNDING_COLUMNS = ("funding", "funding_fee", "funding_fees", "borrow_cost", "interest")


def _pick(row: dict, names: tuple[str, ...]) -> str | None:
    lowered = {k.strip().lower(): v for k, v in row.items() if k}
    for name in names:
        if name in lowered and lowered[name] not in (None, ""):
            return lowered[name]
    return None


def _parse_time(value: str) -> datetime | None:
    value = value.strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def audit_csv(
    path: str | Path,
    *,
    periods_per_year: float = 365,
    trials: int = 1,
    percent: bool = False,
) -> AuditResult:
    returns: list[float] = []
    fees: list[float] = []
    funding: list[float] = []
    has_cost_columns = False
    lookahead_rows = 0

    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError("empty CSV or missing header row")
        headers = {h.strip().lower() for h in reader.fieldnames if h}
        has_cost_columns = bool(
            headers & set(_FEE_COLUMNS) or headers & set(_FUNDING_COLUMNS)
        )
        for row in reader:
            raw = _pick(row, _RETURN_COLUMNS)
            if raw is None:
                continue
            value = float(raw)
            returns.append(value / 100.0 if percent else value)
            fee_raw = _pick(row, _FEE_COLUMNS)
            fees.append(float(fee_raw) if fee_raw is not None else 0.0)
            funding_raw = _pick(row, _FUNDING_COLUMNS)
            funding.append(float(funding_raw) if funding_raw is not None else 0.0)

            signal_raw = _pick(row, ("signal_time", "signal_timestamp", "signal_date"))
            trade_raw = _pick(row, ("trade_time", "trade_timestamp", "execution_time", "fill_time"))
            if signal_raw and trade_raw:
                signal_t, trade_t = _parse_time(signal_raw), _parse_time(trade_raw)
                if signal_t and trade_t and signal_t >= trade_t:
                    lookahead_rows += 1

    if not returns:
        raise ValueError(
            "no return column found; expected one of: " + ", ".join(_RETURN_COLUMNS)
        )
    return audit_returns(
        returns,
        periods_per_year=periods_per_year,
        trials=trials,
        fees=fees,
        funding=funding,
        lookahead_rows=lookahead_rows,
        has_cost_columns=has_cost_columns,
    )


def render_markdown(result: AuditResult) -> str:
    dsr = (
        "n/a"
        if result.deflated_sharpe_probability is None
        else f"{result.deflated_sharpe_probability:.0%}"
    )
    pf = "n/a" if result.profit_factor is None else f"{result.profit_factor:.2f}"
    lines = [
        "# Fake Alpha audit",
        "",
        f"**Score: {result.score}/100 — {result.verdict}.**",
        "",
        "| metric | value |",
        "|---|---|",
        f"| periods | {result.n_periods} |",
        f"| total return | {result.total_return:.2%} |",
        f"| annualized Sharpe | {result.sharpe:.2f} |",
        f"| deflated Sharpe probability | {dsr} |",
        f"| max drawdown | {result.max_drawdown:.2%} |",
        f"| win rate | {result.win_rate:.1%} |",
        f"| profit factor | {pf} |",
        f"| skew / excess kurtosis | {result.skew:.2f} / {result.excess_kurtosis:.1f} |",
        f"| lag-1 autocorrelation | {result.lag1_autocorrelation:.2f} |",
        f"| top-5 concentration | {result.top5_concentration:.0%} of gains |",
        "",
        "## Checks",
        "",
    ]
    icon = {"pass": "OK", "warn": "WARN", "fail": "FAIL"}
    for check in result.checks:
        lines.append(f"- **[{icon[check.status]}] {check.name}** — {check.detail}")
    lines += [
        "",
        "A clean report here does not mean the strategy works. It means the "
        "obvious ways backtests lie to you did not show up in this file.",
        "",
    ]
    return "\n".join(lines)
