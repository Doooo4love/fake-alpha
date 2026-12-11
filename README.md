# fake-alpha

Your backtest says Sharpe 3.2. Cool. Now prove it isn't lying.

I built this after one too many strategies that looked great in a notebook
and fell apart the moment real fees, funding, and next-bar fills showed up.
fake-alpha takes the return series your backtest already produces and runs
the checks I wish someone had forced me to run before I believed my own
numbers.

It is deliberately boring: standard-library Python, no dependencies, one
CSV in, one report out.

## Quick start

```bash
git clone https://github.com/Doooo4love/fake-alpha
cd fake-alpha
pip install .
fake-alpha returns.csv --trials 200
```

Or without installing anything:

```bash
git clone https://github.com/Doooo4love/fake-alpha
cd fake-alpha
python3 -m fake_alpha examples/suspicious.csv --trials 200
```

That example is rigged to fail, by the way. Smooth gains, zero fees,
signals timestamped at the exact moment of the fill. It scores accordingly.

## What it checks

- **Sample size.** Six weeks of daily data can produce almost any Sharpe
  ratio. The report says so out loud.
- **Sharpe sanity.** Above 4 annualized, something is almost certainly
  wrong, and it usually isn't that you're a genius.
- **Deflated Sharpe.** Tell it how many variants you actually tried with
  `--trials`. If you grid-searched 500 parameter combos and kept the best,
  the bar for "real edge" moves, and this is the check people skip because
  the answer is depressing.
- **Costs.** If your CSV has `fee` / `funding` columns, it verifies they
  aren't all zeros. If it has no cost columns at all, it flags that too,
  because gross returns presented as net is how most fake alpha happens,
  usually by accident rather than fraud.
- **Look-ahead.** If you include `signal_time` and `trade_time`, any row
  where the signal arrives at or after the fill gets flagged. Same-bar
  fills on a signal computed from that bar's close are future information.
- **Concentration.** If five lucky days are most of your gains, you don't
  have a strategy, you have a story about one good week.
- **Smoothing, win rate, tail risk.** Returns that are too smooth, win
  rates above 85%, and kurtosis that makes the Sharpe's bell-curve
  assumption a joke.

Each check is pass / warn / fail, rolled into a 0-100 score. The exit code
is non-zero below 65, so you can wire it into CI and make a failing audit
fail the build. That one feature has saved me from myself more than once.

## Input format

A CSV with a header row and a return column (`return`, `returns`,
`net_return`, `strategy_return`, `pnl_pct`, or `ret`). Returns are decimals
by default: `0.012` means +1.2%. Pass `--percent` if yours are percents.

Optional columns it knows how to use: `fee`, `funding`, `signal_time`,
`trade_time`. Everything else is ignored.

```bash
# daily equities instead of crypto
fake-alpha returns.csv --periods-per-year 252 --trials 50

# machine-readable output
fake-alpha returns.csv --format json --out report.json
```

## Honest limitations

This audits the return series you hand it. It cannot see your universe
selection, so survivorship bias in the symbols you chose is invisible here.
It cannot tell whether your fills were realistic, only whether the
timestamps you recorded make sense. And the deflated Sharpe is the
simplified Bailey & Lopez de Prado version, good enough to catch
self-deception, not a substitute for a proper out-of-sample test.

A clean report does not mean the strategy works. It means the obvious
ways backtests lie didn't show up in this file. The rest is still on you.

## Development

```bash
python3 -m unittest discover -s tests -v
```

No dependencies, Python 3.10+. Issues and PRs welcome, especially real
examples of backtests that fooled you. Those are the best test cases.
