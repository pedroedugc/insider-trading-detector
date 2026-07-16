"""
Constroi a matriz de features por carteira para o autoencoder, combinando:
  - trades do mercado (data/raw/<slug>/trades.csv)      -> features intra-mercado
  - historico por carteira (data/wallets/wallet_histories.csv) -> features cross-market

Features (17) por carteira, por mercado:

Timing (janela observada do mercado normalizada em [0,1]):
   1. entry_rel        - momento do primeiro trade (1 = entrou no fim, tipico de insider)
   2. exit_rel         - momento do ultimo trade
   3. active_span      - fracao da janela em que a carteira esteve ativa
   4. burst_24h        - max fracao do volume USDC da carteira em uma janela de 24h

Economia de entrada:
   5. vwap_buy_price   - preco medio ponderado das compras (baixo = comprou barato)
   6. total_usdc_log   - log10(1 + volume USDC total no mercado)
   7. max_trade_share  - maior trade / volume total (1 = uma tacada so)

Convicao / direcionalidade:
   8. buy_frac         - fracao do volume USDC em compras
   9. net_to_gross     - |posicao liquida| / volume bruto em shares (1 = nunca hedgeou)
  10. outcome_conc     - fracao do volume no outcome dominante

Atividade intra-mercado:
  11. n_trades_log     - log10(1 + numero de trades)
  12. mean_trade_usdc_log - log10(1 + trade medio em USDC)

Sequenciamento (separam insider de wash trader — ambos zeram posicao, mas o
insider faz UM ciclo compra->evento->venda e o wash intercala pares em minutos):
  18. hold_time_log    - log10(1 + horas) entre o centro (ponderado por USDC)
                         das compras e o das vendas; sem vendas: ate o fim do
                         tape (segurou ate a resolucao). Wash ~ 0.
  19. phase_sep        - fracao do volume vendido DEPOIS da ultima compra
                         (1 = vendas so apos encerrar acumulacao; wash ~ 0;
                         sem vendas: 1 por vacuidade)

Resultado:
  13. pnl_proxy_log    - PnL mark-to-market no ultimo preco observado do tape,
                         em log assinado: sign(pnl) * log10(1 + |pnl|).
                         PnL = soma por outcome de (shares liquidos x ultimo preco)
                         + fluxo USDC liquido (vendas - compras). Como os mercados
                         estao resolvidos, o ultimo preco ~ payout da resolucao.

Cross-market (do historico da carteira; NaN se historico ausente):
  14. account_age_days - dias entre o primeiro trade da conta e a entrada neste mercado
  15. prior_trades_log - log10(1 + trades antes de entrar neste mercado)
  16. lifetime_share   - volume neste mercado / volume total da conta
  17. n_markets_log    - log10(1 + mercados distintos ja negociados pela conta)
                         (limite inferior para contas censuradas no teto da API)

Colunas extras (metadados, nao-features): wallet, slug, n_trades, total_usdc,
history_capped (1 = historico censurado no teto da API, conta NAO-burner).

Uso:
  python build_wallet_features.py                       # todos os mercados
  python build_wallet_features.py --slug <slug>         # um mercado
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "entry_rel", "exit_rel", "active_span", "burst_24h",
    "vwap_buy_price", "total_usdc_log", "max_trade_share",
    "buy_frac", "net_to_gross", "outcome_conc",
    "n_trades_log", "mean_trade_usdc_log", "pnl_proxy_log",
    "hold_time_log", "phase_sep",
    "account_age_days", "prior_trades_log", "lifetime_share", "n_markets_log",
]


def burst_24h(ts: np.ndarray, usdc: np.ndarray) -> float:
    """Max fracao do volume USDC da carteira dentro de qualquer janela de 24h."""
    total = usdc.sum()
    if total <= 0 or len(ts) == 1:
        return 1.0 if total > 0 else 0.0
    order = np.argsort(ts)
    ts, usdc = ts[order], usdc[order]
    best, j, acc = 0.0, 0, 0.0
    for i in range(len(ts)):
        acc += usdc[i]
        while ts[i] - ts[j] > 86400:
            acc -= usdc[j]
            j += 1
        best = max(best, acc)
    return float(best / total)


def market_features(trades: pd.DataFrame) -> pd.DataFrame:
    """Features intra-mercado por carteira, a partir do trades.csv do mercado."""
    df = trades.copy()
    df["ts"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df["size"] = pd.to_numeric(df["size"], errors="coerce").fillna(0.0)
    df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0.0)
    df["usdc"] = df["size"] * df["price"]
    df["is_buy"] = df["side"].astype(str).str.upper().str.startswith("B")
    df = df.dropna(subset=["ts"])

    t0, t1 = df["ts"].min(), df["ts"].max()
    dur = max(t1 - t0, 1.0)

    # Ultimo preco negociado por outcome (mercados resolvidos: ~ payout final).
    last_price = df.sort_values("ts").groupby("outcome")["price"].last()

    rows = []
    for wallet, g in df.groupby("proxyWallet"):
        ts = g["ts"].to_numpy(float)
        usdc = g["usdc"].to_numpy(float)
        total_usdc = usdc.sum()

        buys = g[g["is_buy"]]
        buy_usdc = buys["usdc"].sum()
        # VWAP das compras; carteira so-venda usa o VWAP geral como fallback.
        ref = buys if len(buys) else g
        vwap = (ref["price"] * ref["size"]).sum() / max(ref["size"].sum(), 1e-12)

        # Posicao liquida vs volume bruto, por outcome (Yes e No sao exposicoes opostas).
        signed = np.where(g["is_buy"], g["size"], -g["size"])
        net = abs(pd.Series(signed).groupby(g["outcome"].values).sum()).sum()
        gross = g["size"].sum()

        out_usdc = g.groupby("outcome")["usdc"].sum()

        # PnL mark-to-market: posicao liquida avaliada no ultimo preco do tape
        # + fluxo USDC liquido (vendas recebem, compras pagam).
        mtm = float((signed * g["outcome"].map(last_price).to_numpy(float)).sum())
        flow = float(np.where(g["is_buy"], -usdc, usdc).sum())
        pnl = mtm + flow

        # Sequenciamento compra->venda (ver docstring: insider vs wash trader).
        sells = g[~g["is_buy"]]
        buy_t = float(np.average(ref["ts"], weights=np.maximum(ref["usdc"], 1e-12)))
        if len(sells):
            sell_t = float(np.average(sells["ts"], weights=np.maximum(sells["usdc"], 1e-12)))
            hold_s = max(sell_t - buy_t, 0.0)
            last_buy = buys["ts"].max() if len(buys) else ts.min()
            sell_usdc = sells["usdc"].sum()
            phase_sep = float(sells.loc[sells["ts"] > last_buy, "usdc"].sum() / sell_usdc) \
                if sell_usdc > 0 else 1.0
        else:
            hold_s = float(t1 - buy_t)   # nunca vendeu: segurou ate o fim do tape
            phase_sep = 1.0

        rows.append({
            "wallet": wallet,
            "entry_rel": (ts.min() - t0) / dur,
            "exit_rel": (ts.max() - t0) / dur,
            "active_span": (ts.max() - ts.min()) / dur,
            "burst_24h": burst_24h(ts, usdc),
            "vwap_buy_price": float(vwap),
            "total_usdc_log": np.log10(1 + total_usdc),
            "max_trade_share": float(usdc.max() / total_usdc) if total_usdc > 0 else 0.0,
            "buy_frac": float(buy_usdc / total_usdc) if total_usdc > 0 else 0.0,
            "net_to_gross": float(net / gross) if gross > 0 else 0.0,
            "outcome_conc": float(out_usdc.max() / total_usdc) if total_usdc > 0 else 0.0,
            "n_trades_log": np.log10(1 + len(g)),
            "mean_trade_usdc_log": np.log10(1 + total_usdc / len(g)),
            "pnl_proxy_log": float(np.sign(pnl) * np.log10(1 + abs(pnl))),
            "hold_time_log": float(np.log10(1 + hold_s / 3600)),
            "phase_sep": phase_sep,
            "n_trades": len(g),
            "total_usdc": round(float(total_usdc), 2),
            "first_ts_market": int(ts.min()),
        })
    return pd.DataFrame(rows)


def cross_market_features(feat: pd.DataFrame, hist: pd.DataFrame, condition_id: str) -> pd.DataFrame:
    """Junta as features cross-market do historico da carteira."""
    hist = hist.set_index("wallet")
    ages, priors, shares, n_mkts, capped = [], [], [], [], []
    for _, row in feat.iterrows():
        w = row["wallet"]
        if w not in hist.index:
            ages.append(np.nan); priors.append(np.nan); shares.append(np.nan)
            n_mkts.append(np.nan); capped.append(np.nan)
            continue
        h = hist.loc[w]
        pm = json.loads(h["per_market_json"]).get(condition_id, {})
        # Primeiro trade no mercado: historico e mais completo que o trades.csv
        # (que e censurado nos 3500 mais recentes); usa o menor dos dois.
        first_ts = min(pm.get("first_ts", np.inf), row["first_ts_market"])
        earliest = h["earliest_ts"]
        # Clip em 0: para carteiras censuradas no teto da API, o trade mais
        # antigo visivel pode ser posterior a entrada no mercado (idade e um
        # limite inferior; negativa seria artefato da censura).
        ages.append(max(0.0, (first_ts - earliest) / 86400) if pd.notna(earliest) else np.nan)
        priors.append(np.log10(1 + pm.get("prior_trades", 0)))
        lifetime = h["lifetime_usdc"]
        usdc_mkt = pm.get("usdc", row["total_usdc"])
        shares.append(min(usdc_mkt / lifetime, 1.0) if lifetime and lifetime > 0 else np.nan)
        # Limite inferior para contas censuradas no teto da API (como account_age_days).
        n_mkts.append(np.log10(1 + h["n_markets"]))
        capped.append(int(h["capped"]))
    feat = feat.copy()
    feat["account_age_days"] = ages
    feat["prior_trades_log"] = priors
    feat["lifetime_share"] = shares
    feat["n_markets_log"] = n_mkts
    feat["history_capped"] = capped
    return feat


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Constroi features por carteira.")
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--history", default="data/wallets/wallet_histories.csv")
    p.add_argument("--out-dir", default="data/features")
    p.add_argument("--slug", default=None, help="Processa apenas este mercado.")
    args = p.parse_args(argv)

    hist = pd.read_csv(args.history)
    print(f"Historico: {len(hist)} carteiras ({int(hist['capped'].sum())} censuradas no teto da API).")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for csv_path in sorted(Path(args.raw_dir).glob("*/trades.csv")):
        slug = csv_path.parent.name
        if args.slug and slug != args.slug:
            continue
        trades = pd.read_csv(csv_path)
        condition_id = trades["conditionId"].mode().iloc[0]

        feat = market_features(trades)
        feat = cross_market_features(feat, hist, condition_id)
        feat.insert(1, "slug", slug)
        feat = feat.drop(columns=["first_ts_market"])

        out = out_dir / f"{slug}_features.csv"
        feat.to_csv(out, index=False)
        n_hist = feat["account_age_days"].notna().sum()
        print(f"{slug}: {len(feat)} carteiras ({n_hist} com historico) -> {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
