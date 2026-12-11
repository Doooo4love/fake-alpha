import csv
import math
import tempfile
import unittest
from pathlib import Path

from fake_alpha.audit import (
    audit_csv,
    audit_returns,
    deflated_sharpe_probability,
    max_drawdown,
    sharpe_ratio,
)


def alternating(n=400, up=0.01, down=-0.008):
    return [up if i % 2 == 0 else down for i in range(n)]


class TestMetrics(unittest.TestCase):
    def test_sharpe_of_flat_series_is_zero(self):
        self.assertEqual(sharpe_ratio([0.01] * 50), 0.0)

    def test_sharpe_sign_follows_mean(self):
        self.assertGreater(sharpe_ratio(alternating()), 0)
        self.assertLess(sharpe_ratio(alternating(up=0.005, down=-0.01)), 0)

    def test_max_drawdown(self):
        # +100% then -50% brings you back to start: drawdown -50%.
        self.assertAlmostEqual(max_drawdown([1.0, -0.5]), -0.5)
        self.assertEqual(max_drawdown([0.01, 0.02, 0.03]), 0.0)

    def test_deflated_sharpe_punishes_many_trials(self):
        returns = alternating()
        one = deflated_sharpe_probability(returns, trials=1)
        many = deflated_sharpe_probability(returns, trials=5000)
        self.assertIsNotNone(one)
        self.assertIsNotNone(many)
        self.assertLess(many, one)

    def test_too_few_periods_rejected(self):
        with self.assertRaises(ValueError):
            audit_returns([0.01, -0.02, 0.03])


class TestChecks(unittest.TestCase):
    def statuses(self, result):
        return {c.name: c.status for c in result.checks}

    def test_zero_fee_columns_fail_cost_check(self):
        result = audit_returns(
            alternating(), fees=[0.0] * 400, funding=[0.0] * 400,
            has_cost_columns=True,
        )
        self.assertEqual(self.statuses(result)["trading costs"], "fail")

    def test_missing_cost_columns_warn(self):
        result = audit_returns(alternating())
        self.assertEqual(self.statuses(result)["trading costs"], "warn")

    def test_lookahead_rows_fail(self):
        result = audit_returns(alternating(), lookahead_rows=3)
        self.assertEqual(self.statuses(result)["look-ahead"], "fail")

    def test_short_sample_and_huge_sharpe_score_badly(self):
        # 30 days of near-monotonic gains: the classic screenshot backtest.
        returns = [0.02, 0.015, 0.025, -0.002] * 8
        result = audit_returns(returns, trials=200)
        self.assertLess(result.score, 65)
        self.assertEqual(self.statuses(result)["sample size"], "fail")

    def test_concentration_flagged(self):
        returns = [0.0001] * 300 + [0.30, 0.25, 0.20, 0.15, 0.10]
        result = audit_returns(returns)
        self.assertEqual(
            self.statuses(result)["return concentration"], "fail"
        )


class TestCsv(unittest.TestCase):
    def write_csv(self, rows, header):
        fh = tempfile.NamedTemporaryFile(
            "w", suffix=".csv", delete=False, newline=""
        )
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
        fh.close()
        return Path(fh.name)

    def test_audit_csv_with_costs_and_timestamps(self):
        rows = []
        for i in range(400):
            ret = 0.01 if i % 2 == 0 else -0.008
            rows.append([
                f"2025-01-{(i % 28) + 1:02d}", ret, 0.0004, 0.0001,
                "2025-01-01 00:00", "2025-01-01 01:00",
            ])
        path = self.write_csv(
            rows,
            ["date", "return", "fee", "funding", "signal_time", "trade_time"],
        )
        result = audit_csv(path, trials=10)
        self.assertEqual(result.n_periods, 400)
        statuses = {c.name: c.status for c in result.checks}
        self.assertEqual(statuses["trading costs"], "pass")
        self.assertEqual(statuses["look-ahead"], "pass")

    def test_audit_csv_detects_same_bar_signal(self):
        rows = [
            ["2025-01-01", 0.01, "2025-01-01 16:00", "2025-01-01 16:00"]
        ] * 50
        path = self.write_csv(
            rows, ["date", "return", "signal_time", "trade_time"]
        )
        result = audit_csv(path)
        statuses = {c.name: c.status for c in result.checks}
        self.assertEqual(statuses["look-ahead"], "fail")

    def test_percent_flag(self):
        rows = [["2025-01-01", 1.0], ["2025-01-02", -0.8]] * 100
        path = self.write_csv(rows, ["date", "return"])
        decimal = audit_csv(path, percent=True)
        self.assertAlmostEqual(
            decimal.total_return, math.prod([1.01, 0.992] * 100) - 1, places=6
        )

    def test_missing_return_column_raises(self):
        path = self.write_csv([["2025-01-01", 1.0]], ["date", "price"])
        with self.assertRaises(ValueError):
            audit_csv(path)


if __name__ == "__main__":
    unittest.main()
