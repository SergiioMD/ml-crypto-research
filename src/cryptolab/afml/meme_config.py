"""Bounded hypotheses fixed before downloading the meme-universe history."""

from dataclasses import asdict

from cryptolab.afml.candle_engine import CandleCosts

SYMBOLS = ("DOGEUSDT", "SHIBUSDT", "PEPEUSDT", "FLOKIUSDT")
FUTURES = {
    "DOGEUSDT": "DOGEUSDT",
    "SHIBUSDT": "1000SHIBUSDT",
    "PEPEUSDT": "1000PEPEUSDT",
    "FLOKIUSDT": "1000FLOKIUSDT",
}
FAMILIES = ("sector_rotation", "panic_rebound", "negative_funding_rebound")
HORIZONS = (48, 288)
VARIANTS = ("primary", "value_market", "value_funding")
COSTS = CandleCosts(fee=0.001, slippage=0.0005, half_spread=0.00025)
PARAMS = dict(
    learning_rate=0.05,
    max_iter=100,
    max_leaf_nodes=7,
    min_samples_leaf=50,
    l2_regularization=10.0,
    early_stopping=False,
    random_state=42,
)


def specification():
    return dict(
        universe=SYMBOLS,
        futures_mapping=FUTURES,
        period="2023-06 through 2026-09",
        train="2023-06 through 2024-12, then expanding monthly",
        selection="2025 monthly forward folds",
        evaluation="2026 Jan-Sep: new meme asset outcomes; BTC/ETH market period already inspected in prior research",
        selection_bias="Fixed named surviving, listed tokens selected today; not a survivorship-free historical meme universe or DEX study",
        families=FAMILIES,
        horizons_bars=HORIZONS,
        variants=VARIANTS,
        trials=18,
        earlier_trials="96 AFML variants plus unknown older searches; new experiments do not erase prior search",
        costs=asdict(COSTS),
        models=PARAMS,
        model_target="net return / ex-ante risk; pooled symbols, no price level or symbol identity",
        value_margin_net_bps=15,
        capital=200.0,
        fraction=0.5,
        one_position_across_universe=True,
        liquidity="trailing day quote volume >= 1M USDT and last closed 5m volume >=10k; order <=0.1% of that 5m quote volume",
        primary_signals=dict(
            sector_rotation="positive 24h return, outperforms BTC, sector return rank >=.75, >=half sector positive",
            panic_rebound="1h return < -1.5 trailing 1h volatility, volume ratio>2, close location>.6, current taker buy flow>0",
            negative_funding_rebound="last settled 8h-equivalent funding < -1bp, 1h price return>0, current taker flow>0",
        ),
        sampling="CUSUM on closed 5m candles, at least 30m apart per symbol; 30m global cooldown after exit",
        funding="Settled rate observable only after settlement+5m, no projected/future funding; signal input only, traded position is spot",
        triple_barrier="net take profit 2*risk, stop risk, risk=max(50bps, scaled trailing daily volatility); close observation, delayed open fill",
        selection_rule=">=60 trades, >=6 positive months, both halves positive, positive cost stress, drawdown <=45 USDT; maximize worst half then net",
        failure_rule="Audit best active by same ranking; label unqualified, never substitute cash as a winning model",
        validation_gap_seconds=3600,
        missing_data="no execution backfill; no future funding joins; missing funding invalidates funding hypotheses",
        social_data="Not fabricated from current popularity; historical publication and ingestion timestamps would be required",
        live_orders=False,
    )
