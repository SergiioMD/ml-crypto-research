# 03. Pre-registered study of Solana memecoin pools

Before building a live collector and training models, I wanted to know if any simple entry
rule makes money in tokens that graduate from pump.fun to PumpSwap. I tested two ideas:
buying pools that survive the first minutes (H1), and buying small tickets once a pool has
fallen to its mechanical floor of −95.7%, where the loss is bounded (H2). Neither worked.
The code calls this study Gate A.

## Pre-registration

I wrote the hypotheses, sample, simulator settings and decision rules before computing any
result. The full text, with the eleven deviations and their dates, is in
[`preregistration.txt`](../../reports/03_solana_preregistered/preregistration.txt). It is
a translation: the hash in the trial registry is that of the Spanish original.

The analysis runs in stages. `freeze` saves the hashes of the code, the pre-registration
and the data, and the later stages refuse to run if any of them changes. The three trials
were registered beforehand in `reports/trials_registry.jsonl`, where each entry includes
the hash of the previous one.

## Data

2,300 pools that graduated between 25 May and 1 November 2026, 100 random ones per week
for 23 weeks. All of them have candles for up to 14 days. For 576 I also have every swap
of the first 130 minutes, with the exact pool state after each one; I had planned 1,380,
but each pool cost more API credits than I expected. The extension of H1 added 92
more. The swaps come from Helius and the
candles from CoinGecko, both on free plans.

## Rules

H1 buys 0.25 SOL. The grid has 4 decision ages (2, 5, 15 and 60 min), 3 holding times (5,
30 and 60 min) and 7 rules, 84 combinations in total. The first 14 weeks choose one, by
the 5th percentile of a week-block bootstrap. Only that one is computed on the last 9.

H2 buys 0.066 SOL. H2a enters when a pool has been quiet at the floor for 30 minutes, H2b
when it starts to move up from there. Both exit at 2× or after 3 days.

The simulator applies the exact AMM formula and fee schedule, 1.6 s of latency, 10% of
transactions lost and a pessimistic sale price.

## Results

| Hypothesis | n | Mean net return | Interval | Decision rule | Decision |
| --- | ---: | ---: | --- | --- | --- |
| H1, confirmation | 36 | −1.89% | 90% [−9.15, +3.48]% | Under 40 trades: one extension allowed | Inconclusive |
| H1, with the extension | 54 | −1.00% | 90% [−5.12, +2.53]% | Between −2.5% and 0: reduced scope | Closed |
| H2a, quiet floor | 1,191 | −2.86% | 95% [−6.04, +2.67]% | Mean > 0, p2.5 > −1%, mean > 0 without the top 1% | Abandoned |
| H2b, early revival | 112 | −22.42% | 95% [−27.01, −15.16]% | Same as H2a | Abandoned |

![Results against the decision rules](../../figures/03_gate_a_decisions.png)

The combination chosen for H1 was to enter at 60 minutes if the price is still above the
graduation price and sell 5 minutes later. "Reduced scope" would have allowed going
on with a small trial budget; I closed the study there.

In H2a only 1.3% of tickets reached 2×, and the median ticket lost 6%. One week, W38,
averaged +48.7%; without the best 1% of tickets the overall mean drops to −6.19%.

Other things I measured:

- 23% of pools are at the floor within an hour and 52% within 14 days.
- The close of a 15-second candle differs from the real pool price by a median of 1.4%,
  and by 13.3% at the 90th percentile. That is why H1 uses swaps and not candles.

All 84 combinations, losers included, are in
`reports/03_solana_preregistered/gate_a_v1/h1_discovery_table.csv`.

## Problems

- The rules are simple on purpose. This shows there is no obvious edge, not that a model
  could never find one.
- 54 trades is a small sample, and activity grew about fourfold between June and October,
  so the confirmation weeks only describe the recent market.
- H2 uses one-minute candles, whose prices include the pool fee. I corrected for that in
  the unfavourable direction.
- Pools with extreme activity hit the credit cap and are cut off early.
- Returns are in SOL, without the exchange rate or taxes.

## Running it

The code is in `src/cryptolab/solana`. The saved study cannot be repeated from this
repository, because its 2 GB of swaps are not included and the recorded hash belongs to
the Spanish text. These commands run the same pipeline as a new study, after registering
new trials. `CRYPTOLAB_DATA_ROOT` must be outside OneDrive or similar folders, and
CoinGecko stops serving these candles after about 180 days.

```bash
export CRYPTOLAB_DATA_ROOT=/absolute/path/outside/synced/folders
export HELIUS_API_KEY=...       # free plan
export COINGECKO_API_KEY=...    # demo key

python -m cryptolab.solana.study.cohort            # sample the weekly cohorts
python -m cryptolab.solana.study.swaps --dry-run   # show the download plan
python -m cryptolab.solana.study.swaps             # exact swaps (part A)
python -m cryptolab.solana.study.candles           # 15 s and 1 min candles (part B)

OUT=reports/03_solana_preregistered/gate_a_new
for stage in validate freeze descriptive h1-discovery h1-confirmation h2 report; do
  python -m cryptolab.solana.study.analysis "$stage" --out "$OUT"
done
```

`freeze` refuses to run on a git tree with uncommitted changes, and every later stage
refuses to run if the code, the pre-registration or any data file changed since then.
