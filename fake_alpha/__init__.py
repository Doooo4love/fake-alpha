"""fake-alpha: a backtest auditor for people who have been burned before."""

from .audit import AuditResult, audit_csv, audit_returns, render_markdown

__all__ = ["AuditResult", "audit_csv", "audit_returns", "render_markdown"]
__version__ = "0.1.0"
