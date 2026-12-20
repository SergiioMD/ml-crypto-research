# Does a trading edge survive realistic costs?

## The question

Is there an operable edge in crypto markets (crypto markets are chosen as the data beacuase they are easy to get information from) once realistic costs are accounted for? I
tested this on three kinds of data, from tick-level order books to on-chain swaps, and
tried to make it as hard as possible to fool myself: costs in every simulation, temporal
validation with purging, test periods held back until the model was frozen, and one study
pre-registered before any result was computed.

## What I did

**1. Tick-level microstructure on BTCUSDT** ([experiment](experiments/01_tcn_microstructure)).
I recorded a week of Binance order-book and trade data, built 44 book and flow features
and trained a temporal convolutional network with three heads. It reached a Pearson IC of
0.25 on its validation day. I then wrote a backtester that executes at the next tick with
fees and slippage, and a ridge baseline that only trades when its forecast clears the
round-trip cost.

**2. Event-based research on exchange data** ([experiment](experiments/02_afml_events)).
Following López de Prado, I sampled events with a CUSUM filter, labelled them with net
triple barriers, filtered a primary rule with a meta-labelling model weighted by sample
uniqueness, and validated with purged walk-forward folds. I applied this to order-book
events, to 45 months of BTC and ETH candles with January–September 2026 held out, to an
expected-value variant with ETH context, and to four memecoins on exchanges, for 114
registered variants in total.

**3. A pre-registered on-chain study on Solana** ([experiment](experiments/03_solana_preregistered)).
For memecoins that graduate from pump.fun, I wrote down the hypotheses, sample, simulator
and decision rules before downloading the data, registered the trials in a hash-chained
registry, and ran the analysis as locked stages that refuse to continue if code or data
change. The sample was 2,300 pools over 23 weeks, with exact swap-by-swap pool states
for the first two hours of 576 of them (the credit budget allowed fewer than the 1,380
planned).

## Results

| Line | Evaluation | Trades | Net result | Interval | Verdict |
| --- | --- | ---: | ---: | --- | --- |
| TCN, BTC ticks | selection day | 2,116 | −85.4% of capital | — | Costs 12× the gross edge |
| Ridge with cost hurdle | inspected day | 0 | 0 (cash) | — | No forecast cleared costs |
| Order-book events | one day | 5 | −0.21 USD | — | Not qualified |
| BTC candles | Jan–Sep 2026, frozen | 16 | +26.05 USDT | daily [−0.18, +0.41] bp | Failed pre-set filter |
| Expected value + ETH | Jan–Sep 2026, diagnostic | 36 | +54.85 USDT | daily [−0.29, +0.76] bp | Failed pre-set filter |
| Memecoins on exchanges | Jan–Sep 2026 | 6 | −1.52 USDT (of 200) | daily [−1.61, +1.37] bp | No edge |
| Gate A, H1 survivors | 9 weeks, pre-registered | 54 | −1.00% per trade | 90% [−5.12, +2.53]% | Reduced scope, closed |
| Gate A, H2a quiet floor | 23 weeks | 1,191 | −2.86% per ticket | 95% [−6.04, +2.67]% | Abandoned |
| Gate A, H2b early revival | 23 weeks | 112 | −22.42% per ticket | 95% [−27.01, −15.16]% | Abandoned |

Exchange results are on 10,000 USDT of capital unless noted. Each experiment's README has
the details and caveats.

![TCN gross P&L against costs](figures/01_tcn_gross_vs_costs.png)
![All research lines](figures/02_research_lines.png)
![Gate A against its decision rules](figures/03_gate_a_decisions.png)

## What I learned

- I should have written the cost model before tuning anything. An IC of 0.25 sounded good
  until it turned out to be 0.9 bp per trade against about 10 bp of round-trip cost.
- A test set only works once. I picked the TCN on the same day I evaluated it, and I
  reused January–September 2026 after its first evaluation, so later results on those
  data are only diagnostics.
- Plain walk-forward leaks when labels overlap the next fold. Training labels that cross
  the boundary have to be removed, and there are tests for that.
- Fixing the rules in advance changed what I did, not just how I reported it. Gate A was
  decided by bands written before I saw the data, including its single extension.

## Repository map

```
src/cryptolab/
  microstructure/   tick recording, features, TCN, training, backtester, ridge baseline
  afml/             CUSUM, triple barrier, meta-labelling, candle experiments, wallet audit
  solana/           RPC and decoding, AMM and order simulation, Gate A study and analysis
  config.py, trials.py, frozen.py, logging_setup.py
experiments/        one README per experiment: method, results, problems, commands
reports/            saved outputs of every experiment (JSON, CSV) and the pre-registration
figures/            the figures above
scripts/            sample download, figure generation, test fixtures
tests/              580 unit tests
```

## How to run

Python 3.12. On Linux or macOS:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
```

On Windows (PowerShell):

```powershell
py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-deps -e .
```

For a CUDA build of PyTorch, install the matching wheel from pytorch.org first.

```bash
python -m unittest discover -s tests      # about 30 seconds, no network or data needed
python scripts/download_sample.py         # 3 months of BTCUSDT candles, then CUSUM + triple barrier
python scripts/make_figures.py            # redraw the figures from reports/
```

Each experiment README lists the commands to reproduce it. The tick data was recorded
live and the Solana data is several gigabytes, so neither is included.

## Limitations

- The TCN result is a diagnostic on its selection day, and the historical tick features
  are not certified causal (see
  [experiment 01](experiments/01_tcn_microstructure)).
- Bootstrap intervals are not adjusted for the search over variants, and the Deflated
  Sharpe Ratio is not computed because the total number of trials is unknown.
- All fills are simulated. There is no queue position, partial fill or market impact on
  exchanges, and candle prices on Solana carry fee distortion that is only bounded.
- The memecoin universe on exchanges has survivorship bias, and the Gate A rules are
  deliberately simple: a negative result shows that no edge is obvious, not that none
  exists.
- Reformatting changed the code's bytes; the exact code behind each saved report is at
  the git tag `registered-code`, and the tests check the recorded hashes against it.

---

Parts of the implementation were written with the help of AI coding tools. The research design, methodology and analysis are my own.
