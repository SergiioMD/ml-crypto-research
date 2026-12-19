# 02. Event-based research on exchange data

If I only trade at sampled events, label them by their net outcome and filter them with a
second model, does any rule survive costs on data that was not used to choose it? I tried
114 variants in four lines and none passed the filters I had set beforehand.

## Method

Most of it follows López de Prado, *Advances in Financial Machine Learning* (2018):

- Events are sampled with a CUSUM filter whose threshold depends on past volatility.
- Each event is labelled by the first barrier it touches: profit at twice the risk, loss
  at once the risk, or a time limit. Barriers are net of costs.
- A primary rule picks the side and a gradient boosting model decides whether to take the
  trade. In the later lines the classifier is replaced by a regressor of net return
  divided by risk, so the size of wins and losses counts too.
- Overlapping labels get less weight, according to their uniqueness.
- Validation is walk-forward. Training labels that end inside the next fold, or within a
  gap before it (60 s for ticks, one hour for candles), are removed.

Orders never fill at the barrier price. Barriers are observed at the candle close and the
order goes in after a full bar, so a stop can fill worse than planned. Labels and
portfolio share the same cost object, and every result is repeated with fees and slippage
×1.5.

| Line | Data | Variants | Selection | Evaluation |
| --- | --- | ---: | --- | --- |
| Order-book events | BTCUSDT ticks | 24 | 6–9 Dec 2025 | 10 Dec 2025 |
| Candles | BTCUSDT 5 min, from 2023 | 24 | 12 monthly folds in 2025 | Jan–Sep 2026 |
| Expected value | BTC and ETH 5 min, from 2023 | 48 | same | Jan–Sep 2026 |
| Memecoins | DOGE, SHIB, PEPE, FLOKI and funding, from June 2023 | 18 | same | Jan–Sep 2026 |

The candles are [Binance public data](https://github.com/binance/binance-public-data),
checked against the published SHA256. One partial candle in March 2023 is dropped and
treated as a gap; nothing is interpolated.

## Results

Capital is 10,000 USDT with 10% per entry, except the memecoins: 200 USDT with up to 50%.

| Line | Selected variant | Trades | Net | Costs ×1.5 | Why it failed |
| --- | --- | ---: | ---: | ---: | --- |
| Order-book events | `breakout_3600_meta_050` | 5 | −0.21 | −2.70 | Lost money in validation with higher costs |
| Candles | `absorption_48_meta_060` | 16 | +26.05 | +18.03 | 5 positive months in 2025, needed 6 |
| Expected value | `dip_288_value_context_15` | 36 | +54.85 | +15.08 | 47 trades in 2025, needed 60; 5 positive months |
| Memecoins | `negative_funding_rebound_48_value_market` | 6 | −1.52 | −2.41 | Every filter |

| Line | Mean daily return | 95% bootstrap interval |
| --- | ---: | --- |
| Candles | +0.10 bp | [−0.18, +0.41] bp |
| Expected value | +0.20 bp | [−0.29, +0.76] bp |
| Memecoins | −0.27 bp | [−1.61, +1.37] bp |

![All research lines](../../figures/02_research_lines.png)

Order-book events (0.04% fee per side). The meta-model helped: the unfiltered breakout
lost 139.83 USD in validation and the filtered one made 3.34. With higher costs that
became −8.65.

Candles (0.04% fee). The selected variant buys after selling is absorbed, with a 4-hour
limit. It made 73.82 USDT in 2025. In 2026 its unfiltered signal lost 515.47 and holding
BTC at 10% lost 46.68, but the profit is only 16 trades and most of it comes from March.

Expected value (0.10% fee). It buys BTC pullbacks in a positive weekly trend, with ETH
features as context, and made 71.69 USDT in 2025. It is fragile: lowering the entry margin
from 15 to 5 bp turns that into −66.15, and removing ETH into −211.43. With a 200 USDT
account, real lot sizes and 50% per entry it made +6.62 USDT in 2025 and +5.19 in
January–September 2026, with drawdowns of 11.72 and 7.09.

Memecoins (0.10% fee). All 14 active variants lost in 2025. The other four never had
enough events to train. The selected one had a gross gain of 7.41 USDT in 2025 and paid
12.32 in costs.

## Problems

- January–September 2026 was a clean test only for the candle line. The other two reused
  the period after I had seen it, so I treat them as diagnostics.
- The intervals are not corrected for having tried 114 variants. I don't report a Deflated
  Sharpe Ratio because I don't know the total number of trials, counting earlier work.
- The four memecoins are still listed today, so there is survivorship bias.
- Candles have no spread or depth, so both are assumed. One order-book snapshot suggested
  my assumption was too kind for SHIB and PEPE.
- The lot sizes used for the 200 USDT account are from October 2026, applied to older
  prices.

## Running it

The code is in `src/cryptolab/afml`, the saved outputs in `reports/02_afml_events`.

```bash
# Public candles (checksums verified), 2023-01 to 2026-09
python -m cryptolab.afml.download_klines --symbol BTCUSDT --start 2023-01 --end 2026-09
python -m cryptolab.afml.download_klines --symbol ETHUSDT --start 2023-01 --end 2026-09

# Candle experiment and expected-value experiment (each refuses a non-empty folder)
python -m cryptolab.microstructure.backtester --afml_spot --report_dir reports/02_afml_events/spot_new
python -m cryptolab.microstructure.backtester --retail_value --report_dir reports/02_afml_events/retail_new

# Frozen-model diagnostic and small-account audit need a market snapshot
python -m cryptolab.afml.probe_markets --output reports/02_afml_events/market_access_new.json
python -m cryptolab.afml.check_frozen --research reports/02_afml_events/retail_new \
  --snapshot reports/02_afml_events/market_access_new.json
python -m cryptolab.afml.audit_small_account --research reports/02_afml_events/retail_new \
  --snapshot reports/02_afml_events/market_access_new.json

# Memecoins: the hypotheses are written before the data is downloaded
python -m cryptolab.afml.download_meme_data --output reports/02_afml_events/memes_new
python -m cryptolab.microstructure.backtester --meme_research --report_dir reports/02_afml_events/memes_new

# Order-book events need the tick data of experiment 01
python -m cryptolab.microstructure.backtester --afml_events \
  --raw_root data/raw_merged/BTCUSDT --report_dir reports/02_afml_events/events_new
```

The market snapshot used for the saved run (`market_access_2026_10_25.json`, 4 MB) is not
included; a new snapshot reflects current exchange filters, not those of 2025.

`python scripts/download_sample.py` runs the candle pipeline on three months of data in a
few seconds, as a check that everything is installed.
