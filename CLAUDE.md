# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Research project investigating **insider trading on Polymarket** prediction markets, following the methodology of Ravagnani et al. (2024). The pipeline collects trade data from Polymarket's public API and builds position matrices that feed an autoencoder to detect anomalous trading patterns.

## Commands

Install dependencies:
```bash
pip install pandas numpy requests
```

Fetch trades for a market by slug:
```bash
python scripts/polymarket_fetch_trades.py <slug> --out data/raw/<slug>/trades
# Example:
python scripts/polymarket_fetch_trades.py trump-wins-2024
python scripts/polymarket_fetch_trades.py trump-wins-2024 --filter-type CASH --filter-amount 100
```

Build the position matrix from a trades CSV:
```bash
python scripts/build_position_matrix.py data/raw/<slug>/trades.csv --out data/matrices/<slug>_X.csv
# Options: --freq (h/D/15min), --start, --end, --outcome (Yes/No for binary markets)
python scripts/build_position_matrix.py trades.csv --freq D --outcome Yes --start 2024-10-01
```

Fetch per-wallet cross-market histories (parallel, resumable — rerun to resume):
```bash
python -u scripts/polymarket_fetch_wallet_history.py --workers 5
```

Build the wallet feature matrices (17 features per wallet, all markets):
```bash
python scripts/build_wallet_features.py            # all markets
python scripts/build_wallet_features.py --slug <slug>
```

Execute the exploratory analysis notebook:
```bash
jupyter nbconvert --to notebook --execute --inplace analise_exploratoria_features.ipynb
```

Train the anomaly detectors (autoencoder grid + baselines) and score all wallets:
```bash
python scripts/train_autoencoder.py                # defaults: 5 seeds, top 1%, clip 5 IQRs
python scripts/train_autoencoder.py --seeds 10
```

## Data Flow

```
events.csv  ->  polymarket_fetch_trades.py  ->  data/raw/<slug>/trades.{csv,json}
                                                     |                |
                                    polymarket_fetch_wallet_history.py|
                                                     |                |
                                   data/wallets/wallet_histories.csv  |
                                                     |                |
                                             build_wallet_features.py
                                                          |
                                          data/features/<slug>_features.csv
                                                          |
                                    analise_exploratoria_features.ipynb (EDA)
                                                          |
                                              train_autoencoder.py
                                                          |
                             data/model/anomaly_scores.csv (ranking per wallet)
```

`events.csv` is the catalog of investigated markets with metadata (slug, category, suspicion reason, source URL, collection status, trade count, wallet count).

The feature-vector path above is the main pipeline. `build_position_matrix.py` (wallet × time position matrix, the paper's original representation) is an alternative input kept for comparison.

## Architecture

**`scripts/polymarket_fetch_trades.py`** — Data collection. Uses two public Polymarket APIs:
- Gamma API (`gamma-api.polymarket.com`) — resolves market slug → `condition_id`
- Data API (`data-api.polymarket.com/trades`) — paginated trade download (max offset 3000, so ~3500 most recent trades per market)

**`scripts/polymarket_fetch_wallet_history.py`** — Cross-market enrichment. Fetches each wallet's full trade history via `data-api.polymarket.com/trades?user=`. Parallel (ThreadPoolExecutor), incremental/resumable (appends to `data/wallets/wallet_histories.csv`, skips wallets already present). Wallets exceeding the offset cap get `capped=1` — their history is censored (these are heavy traders/market makers, the opposite of burner accounts, so the censoring is itself informative).

**`scripts/build_wallet_features.py`** — Builds 17 features per wallet per market: 13 within-market (timing, entry economics, conviction, activity, plus `pnl_proxy_log` mark-to-market result at the tape's last price) + 4 cross-market (`account_age_days`, `prior_trades_log`, `lifetime_share`, `n_markets_log`). See the module docstring for the full list. Key gotcha: for capped wallets, `account_age_days` and `n_markets_log` are lower bounds.

**`analise_exploratoria_features.ipynb`** — EDA over the feature matrices. Key findings feeding the autoencoder design: drop `max_trade_share`, `active_span`, `exit_rel`, `outcome_conc` (redundant/near-constant); use robust scaling; a rank-based heuristic score already recovers the documented OpenAI insider cluster.

**`scripts/train_autoencoder.py`** — Modelling. Trains an autoencoder grid (sklearn `MLPRegressor` X→X; encoders (8,) and (9,6), bottleneck 2–5, multi-seed rank ensembles) plus PCA and IsolationForest baselines on 12 input features (the 17 minus the EDA drops minus `pnl_proxy_log`, deliberately excluded from the input and used only for post-hoc validation). Model selection: recall of the documented OpenAI insider cluster (12 wallets defined by a behavioral rule in `known_insider_mask`, independent of any model) in the top 1% of the ranking, plus cross-seed stability. **Empirical result: IsolationForest beats the best AE (recall 0.75 vs 0.42, stability 0.70 vs ~0.3)**, so the primary `anomaly_score` is the validation winner; AE and combo scores stay in the output for comparison. Preprocessing gotcha: robust scaling must be clipped (±5 IQRs) or tiny-IQR features (`net_to_gross`, `n_trades_log`) dominate the MSE and the ranking degenerates into a univariate outlier detector.

**`scripts/build_position_matrix.py`** — Feature engineering (alternative representation). Implements eq. 2 from the paper:
1. Assigns signed volume (`+size` for BUY, `-size` for SELL)
2. Resamples to a regular time grid (default: hourly)
3. Computes cumulative position per wallet over time
4. Normalizes each wallet by its max absolute position
5. Drops wallets with constant position (zero-variance rows)
Output is matrix **X** with shape `(wallets × time_steps)` — one row per wallet, ready for the autoencoder.

## Column Mapping

The Polymarket CSV schema may vary. Default column names assumed by `build_position_matrix.py`:
- `proxyWallet` — wallet address (override: `--col-wallet`)
- `side` — BUY or SELL (override: `--col-side`)
- `size` — trade size in shares (override: `--col-size`)
- `timestamp` — unix epoch or ISO (override: `--col-time`)
- `outcome` — Yes/No for binary markets (override: `--col-outcome`)

## Data Notes

- Raw data files (`*.csv`, `*.json`) are gitignored — only the position matrix for `khamenei-out-as-supreme-leader-of-iran-by-march-31` is committed.
- Markets where `offset_cap_atingido=sim` in `events.csv` were capped at the API's hard limit of 3500 trades.
- All data is public; no API keys are required.
