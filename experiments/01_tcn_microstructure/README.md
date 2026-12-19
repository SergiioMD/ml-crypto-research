# 01. Tick-level BTC microstructure

Can order-book and trade-flow features predict BTCUSDT returns over a few seconds well
enough to trade after costs? With this data and these models, no. The network does
predict something, but the moves it finds are about a tenth of what a round trip costs.

## Data

One week of BTCUSDT recorded live from the Binance WebSocket streams: top 30 book levels
and trades, 4 to 10 December 2025 (days 4 and 5 are partial), about 16 million rows. I
can't redistribute it, so reproducing this experiment means recording new data.

## Models

The TCN takes windows of 160 ticks with 44 features and has three heads: normalised
multi-horizon return, a volatility-scaled −1/0/+1 class and aggressor flow. It trained on
days 4 to 9, and day 10 was used for validation and for picking the checkpoint. There is
no separate test day, so the backtest on day 10 is a diagnostic.

The backtester decides at tick `t` and executes at the raw mid of `t+1`, with 0.04% fee
and 0.01% slippage per side. The signal is an EMA compared with a trailing z-score, and
the classification and flow heads have to agree on the direction.

The ridge baseline uses 13 features rebuilt from the raw snapshots. It trained on days 4
to 7, was selected on 8 and 9, and evaluated on 10. It trades at the bid or ask after one
second of latency, and only if the forecast exceeds round-trip costs, the spread and a
5 bp margin. To be selected, a model needed a profit on both validation days and at least
20 trades; otherwise the choice was cash.

## Results

| TCN, 10 December 2025, threshold 2.0 | |
| --- | ---: |
| Validation correlation | 0.251 |
| Closed trades | 2,116 |
| Gross P&L | +758.23 USD |
| Costs | 9,300.83 USD |
| Net P&L on 10,000 USD | −8,542.60 USD (−85.43%) |
| Mean gross move per trade | 0.90 bp |
| Median holding time | 1.06 s |
| Winning trades after costs | 0 |

A round trip costs about 10 bp, so at this frequency the strategy cannot work whatever
the threshold.

| Ridge horizon | Largest forecast in validation | Minimum hurdle | Trades |
| --- | ---: | ---: | ---: |
| 60 s | 3.40 bp | 15.01 bp | 0 |
| 300 s | 8.03 bp | 15.01 bp | 0 |

Both ridge models made 86,100 valid forecasts per validation day and none cleared the
hurdle, so the selection was cash.

![TCN gross P&L against costs](../../figures/01_tcn_gross_vs_costs.png)

## Problems

- Day 10 chose the checkpoint and was then backtested. The ridge models were evaluated on
  that same day after I had already looked at it.
- The historical features are not certified causal. The clipping warm-up uses `bfill`,
  the first window of the volatility estimate looks ahead, and some quality thresholds
  use whole-day quantiles. The backtester's own signals are checked with prefix tests:
  adding future data must not change past signals.
- My first backtester was wrong. It ordered the features differently from the training
  code, z-scored with the mean of the whole session and filtered with a column built from
  future returns. The numbers above come from the rewritten version, which loads the
  feature list and architecture from the checkpoint.
- Queue position, depth, partial fills and funding are not modelled.

## Running it

The code is in `src/cryptolab/microstructure`, the saved outputs in
`reports/01_tcn_microstructure`.

```bash
# 1. Record order-book and trade snapshots (runs until TARGET_SNAPSHOTS)
python -m cryptolab.microstructure.ws_collector
```

The collector writes snapshot files to `data/raw`. The script that joined them into one
parquet per day ran on the recording server and is not included; the next step expects
`data/raw_merged/BTCUSDT/<day>/BTCUSDT_<day>_full.parquet`.

```bash
# 2. Features and indexed datasets
python -m cryptolab.microstructure.runner --raw_input data/raw_merged/BTCUSDT

# 3. Train (all days but the last for training, the last for validation)
python -m cryptolab.microstructure.train_tcn --dataset_root datasets_tcn --num_workers 0

# 4. Backtest one day with a checkpoint that carries its feature contract
python -m cryptolab.microstructure.backtester \
  --model results_recovered/best_by_corr.pt \
  --data_glob "data/features/BTCUSDT/BTCUSDT_2025-12-10_full_full_features_compact_v7.parquet" \
  --execution_data data/raw_merged/BTCUSDT/2025-12-10/BTCUSDT_2025-12-10_full.parquet \
  --report_dir reports/01_tcn_microstructure/new_run

# 5. Ridge baseline with a cost hurdle (writes to a new folder)
python -m cryptolab.microstructure.backtester --cost_aware \
  --report_dir reports/01_tcn_microstructure/cost_aware_new
```

Checkpoints trained before the feature contract existed must first be converted with
`python -m cryptolab.microstructure.recover_checkpoint`, which compares every feature
value with the dataset memmap before writing a new file.
