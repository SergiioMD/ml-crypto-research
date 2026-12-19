"""Causal, aligned cross-asset features. Missing reference bars stay missing."""

import numpy as np
import pandas as pd


def context_features(btc, eth):
    reference = eth.reindex(btc.index)
    a = np.log(btc.close)
    b = np.log(reference.close)
    x = pd.DataFrame(index=btc.index)
    for n in (12, 48, 288, 2016):
        x[f"eth_return_{n}"] = b.diff(n) * 10000
        x[f"relative_return_{n}"] = (a.diff(n) - b.diff(n)) * 10000
    ar = a.diff()
    br = b.diff()
    x["cross_correlation"] = ar.rolling(2016, min_periods=2016).corr(br)
    beta = ar.rolling(2016, min_periods=2016).cov(br) / br.rolling(
        2016, min_periods=2016
    ).var().replace(0, np.nan)
    x["cross_beta"] = beta
    x["relative_residual_48"] = (a.diff(48) - beta * b.diff(48)) * 10000
    buys = reference.taker_buy_quote_volume.rolling(12, min_periods=12).sum()
    total = reference.quote_volume.rolling(12, min_periods=12).sum()
    x["eth_flow_12"] = 2 * buys / total.replace(0, np.nan) - 1
    x["flow_difference_12"] = (
        2
        * btc.taker_buy_quote_volume.rolling(12, min_periods=12).sum()
        / btc.quote_volume.rolling(12, min_periods=12).sum().replace(0, np.nan)
        - 1
    ) - x.eth_flow_12
    valid = (
        (btc.close.notna() & reference.close.notna()).rolling(2017, min_periods=2017).min().eq(1)
    )
    x = x.replace([np.inf, -np.inf], np.nan)
    x.loc[~valid] = np.nan
    return x
