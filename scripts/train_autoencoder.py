"""
Treina o autoencoder de deteccao de anomalias sobre as features por carteira
(data/features/*_features.csv) e seleciona a arquitetura por grade.

Metodologia (adaptada de Ravagnani et al. 2024):
  - O AE aprende a reconstruir a carteira "tipica"; o score de anomalia e o erro
    de reconstrucao (MSE por linha). Carteiras atipicas -> erro alto.
  - Ranking e validacao sao POR MERCADO (rank-percentil dentro do slug): com
    mercados heterogeneos (controles incluidos), o ranking global mede "a
    carteira mais estranha da Polymarket" — rings de wash trading e baleias
    afogam os insiders (verificado empiricamente no pool de 34 mercados).
  - O score de anomalia e complementado por `insider_likeness` (direcao da
    anomalia: media de percentis da assinatura documentada — compra e segura,
    entra tarde, conta nova e dedicada) e `suspect_score` (media dos dois) —
    anomalo E com cara de insider; separa insiders de wash traders.
  - Sem rotulos por carteira, a selecao de arquitetura usa tres criterios:
      1. recall do cluster de insiders documentado da OpenAI no top 1% DO SEU
         MERCADO (validacao fraca: o cluster e definido por REGRA comportamental,
         nao pelo modelo — ver known_insider_mask);
      2. estabilidade do ranking entre seeds (Jaccard medio do top-N);
      3. desempate para o modelo menor.
  - Baselines obrigatorios: erro de reconstrucao do PCA e IsolationForest — o AE
    precisa supera-los para se justificar. RESULTADO EMPIRICO (jul/2026, 8
    mercados, 7536 carteiras): o IsolationForest vence o melhor AE com folga
    (recall 0.75 vs 0.42 no top 1%, estabilidade 0.70 vs ~0.3) e a combinacao
    dos dois dilui o ranking. O script por isso avalia AE, PCA e IsolationForest
    e elege como score primario o vencedor na validacao; o AE segue treinado e
    reportado por ser a metodologia do paper de referencia.

Vetor de entrada (12 features): as 17 do build_wallet_features.py MENOS
  - exit_rel, active_span, max_trade_share, outcome_conc (redundantes/quase
    constantes — conclusoes da EDA, secao 8 do notebook);
  - pnl_proxy_log (decisao metodologica: fica FORA do input para a deteccao nao
    ser circular "ganhou -> anomalo"; usada so na validacao post-hoc: os anomalos
    tambem ganharam?).

Preprocessamento: account_age_days em log10(1+x); NaN imputado com mediana;
RobustScaler (mediana/IQR — as caudas sao o objeto de estudo) com clip em
+-5 IQRs: sem o clip, features de IQR minusculo (net_to_gross chega a -10.7,
n_trades_log a +10.3) dominam o MSE sozinhas e o ranking vira um detector de
outlier univariado; com o clip, so a CONJUNCAO de varias features atipicas
leva ao topo — que e a assinatura de insider.

Saidas (data/model/):
  - grid_results.csv     resultado de cada configuracao da grade
  - anomaly_scores.csv   scores por carteira: score_ae (melhor AE), score_iforest,
                         score_combo (media dos ranks) e anomaly_score = detector
                         vencedor na validacao; todos ensembles de --seeds seeds
  - model_summary.json   detector primario, arquitetura do AE e metricas

Uso:
  python scripts/train_autoencoder.py
  python scripts/train_autoencoder.py --seeds 10 --top-frac 0.01
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler

INPUT_FEATURES = [
    "entry_rel", "burst_24h",
    "vwap_buy_price", "total_usdc_log",
    "buy_frac", "net_to_gross",
    "n_trades_log", "mean_trade_usdc_log",
    "account_age_days",
    "prior_trades_log", "lifetime_share", "n_markets_log",
]

# Encoder de cada arquitetura candidata; o decoder e o espelho.
ARCHS = {
    "raso": (8,),
    "fundo": (9, 6),
}
BOTTLENECKS = (2, 3, 4, 5)


def known_insider_mask(df: pd.DataFrame) -> pd.Series:
    """Cluster de insiders documentado da OpenAI (events.csv: ~13 carteiras
    zeradas apostando ~$309k coletivamente 40h antes do lancamento do produto).

    Definido por regra comportamental — independente de qualquer modelo — para
    servir de conjunto de validacao: conta criada no dia, entrada nas ultimas
    ~40h da janela, dedicacao quase total da conta e aposta relevante.
    Recupera 12 carteiras / ~$521k de volume bruto (inclui uma perdedora:
    o conjunto e comportamental, nao "quem ganhou").
    """
    return (
        (df["slug"] == "openai-browser-by-october-31")
        & (df["account_age_days"] == 0)
        & (df["entry_rel"] >= 0.98)
        & (df["lifetime_share"] >= 0.8)
        & (df["total_usdc"] >= 5000)
    )


def wash_mask(df: pd.DataFrame) -> pd.Series:
    """Carteiras de churn economicamente nulo (wash trading / market making):
    muitos trades, sem posicao liquida E sem resultado (|PnL| < 1% do volume).
    Removidas do pool: dominam o volume (~$100M em 34 mercados) e o topo do
    ranking de anomalias sem serem candidatas a insider. NAO usar buy_frac ou
    net_to_gross sozinhos como filtro: no tape completo os insiders documentados
    tambem zeram a posicao (compram antes do evento e VENDEM depois) — o que os
    distingue e o lucro do ciclo e o baixo numero de trades (max 27 no cluster
    da OpenAI; o ring de wash do Atletico opera com 200+). O tempo de carrego
    e o indicador central: pares de wash fecham em minutos (hold ~ 0), o ciclo
    do insider atravessa o evento (mediana ~9h no cluster da OpenAI) e o
    apostador comum segura ~35h."""
    pnl_abs = 10 ** df["pnl_proxy_log"].abs() - 1
    return (
        (df["n_trades"] >= 30)
        & (df["net_to_gross"] < 0.10)
        & (pnl_abs < 0.01 * df["total_usdc"])
        & (df["hold_time_log"] < 1.0)   # carrego < ~9h
    )


def load_matrix(features_dir: str, clip: float):
    df = pd.concat(
        [pd.read_csv(p) for p in sorted(Path(features_dir).glob("*_features.csv"))],
        ignore_index=True,
    )
    wash = wash_mask(df)
    print(f"Filtro wash/MM: {wash.sum()} linhas removidas "
          f"(${df.loc[wash, 'total_usdc'].sum()/1e6:.0f}M de volume de churn).")
    df = df[~wash].reset_index(drop=True)
    X = df[INPUT_FEATURES].copy()
    X["account_age_days"] = np.log10(1 + X["account_age_days"])
    n_nan = int(X.isna().any(axis=1).sum())
    X = X.fillna(X.median(numeric_only=True))
    Xs = np.clip(RobustScaler().fit_transform(X.values), -clip, clip)
    return df, Xs, n_nan


def recon_error(model: MLPRegressor, X: np.ndarray) -> np.ndarray:
    return ((model.predict(X) - X) ** 2).mean(axis=1)


def fit_ae(X: np.ndarray, encoder: tuple, k: int, seed: int) -> MLPRegressor:
    layers = encoder + (k,) + encoder[::-1]
    model = MLPRegressor(
        hidden_layer_sizes=layers,
        activation="relu",
        solver="adam",
        alpha=1e-4,
        max_iter=2000,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=seed,
    )
    model.fit(X, X)
    return model


def market_pct(scores: np.ndarray, slugs: pd.Series) -> np.ndarray:
    """Percentil de rank DENTRO de cada mercado. Com mercados heterogeneos
    (controles incluidos), o ranking global mede "a carteira mais estranha da
    Polymarket" — rings de wash trading e baleias afogam os insiders. O rank
    por mercado replica a pergunta investigativa real: quem destoa NESTE evento."""
    return pd.Series(scores).groupby(slugs.to_numpy()).rank(pct=True).to_numpy()


def eval_ranking(scores: np.ndarray, insiders: np.ndarray, slugs: pd.Series,
                 top_frac: float) -> dict:
    """Recall dos insiders no top top_frac DO SEU MERCADO e percentil mediano
    deles dentro do mercado."""
    s = pd.Series(scores)
    grp = slugs.to_numpy()
    pct = s.groupby(grp).rank(pct=True)
    rank_desc = s.groupby(grp).rank(ascending=False)
    n_mkt = slugs.map(slugs.value_counts()).to_numpy()
    top = rank_desc.to_numpy() <= np.ceil(n_mkt * top_frac)
    return {
        "recall_top": float(top[insiders].mean()),
        "insider_pct_mediano": float(pct[insiders].median()),
    }


def jaccard_stability(score_runs: list, top_n: int) -> float:
    """Jaccard medio par-a-par dos conjuntos top-N entre seeds."""
    if len(score_runs) < 2:
        return float("nan")
    tops = [set(np.argsort(-s)[:top_n]) for s in score_runs]
    pairs = list(itertools.combinations(range(len(tops)), 2))
    return float(np.mean([len(tops[a] & tops[b]) / len(tops[a] | tops[b]) for a, b in pairs]))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Treina o autoencoder e escolhe a arquitetura.")
    p.add_argument("--features-dir", default="data/features")
    p.add_argument("--out-dir", default="data/model")
    p.add_argument("--seeds", type=int, default=5, help="Seeds por configuracao.")
    p.add_argument("--top-frac", type=float, default=0.01, help="Fracao do topo do ranking usada no recall.")
    p.add_argument("--clip", type=float, default=5.0, help="Clip do X escalado, em IQRs.")
    args = p.parse_args(argv)

    df, X, n_nan = load_matrix(args.features_dir, args.clip)
    insiders = known_insider_mask(df).to_numpy()
    slugs = df["slug"]
    top_n = max(1, int(round(len(df) * args.top_frac)))
    print(f"{len(df)} carteiras x {X.shape[1]} features de entrada "
          f"({n_nan} linhas com NaN imputado); {insiders.sum()} insiders documentados; "
          f"recall no top {args.top_frac:.1%} DE CADA MERCADO ({df['slug'].nunique()} mercados).")

    # --- Ancora: variancia explicada do PCA orienta o tamanho do bottleneck ---
    pca_full = PCA().fit(X)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    print("\nPCA — variancia explicada acumulada:")
    print("  " + "  ".join(f"k={i + 1}: {c:.0%}" for i, c in enumerate(cum[:8])))

    # --- Baselines ---
    results = []
    for k in BOTTLENECKS:
        pca = PCA(n_components=k).fit(X)
        err = ((pca.inverse_transform(pca.transform(X)) - X) ** 2).mean(axis=1)
        results.append({"modelo": "pca", "arch": "-", "k": k, "seeds": 1,
                        "estabilidade": 1.0, **eval_ranking(err, insiders, slugs, args.top_frac)})

    if_runs = [-IsolationForest(n_estimators=300, random_state=s).fit(X).score_samples(X)
               for s in range(args.seeds)]
    results.append({"modelo": "iforest", "arch": "-", "k": "-", "seeds": args.seeds,
                    "estabilidade": jaccard_stability(if_runs, top_n),
                    **eval_ranking(np.mean(if_runs, axis=0), insiders, slugs, args.top_frac)})

    # --- Grade do autoencoder ---
    all_runs = {}
    for arch_name, k in itertools.product(ARCHS, BOTTLENECKS):
        runs = [recon_error(fit_ae(X, ARCHS[arch_name], k, seed), X)
                for seed in range(args.seeds)]
        all_runs[(arch_name, k)] = runs
        # Score do ensemble: media dos percentis de rank por seed (livre de escala).
        ens = np.mean([pd.Series(r).rank(pct=True).to_numpy() for r in runs], axis=0)
        row = {"modelo": "autoencoder", "arch": arch_name, "k": k, "seeds": args.seeds,
               "estabilidade": jaccard_stability(runs, top_n),
               **eval_ranking(ens, insiders, slugs, args.top_frac)}
        results.append(row)
        print(f"AE {arch_name} k={k}: recall@top1%mkt={row['recall_top']:.2f}  "
              f"pct_mediano={row['insider_pct_mediano']:.3f}  "
              f"estabilidade={row['estabilidade']:.2f}")

    res = pd.DataFrame(results)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "grid_results.csv", index=False)

    # --- Melhor AE: recall, depois percentil mediano, depois estabilidade, depois k menor ---
    aes = res[res["modelo"] == "autoencoder"].copy()
    aes = aes.sort_values(
        by=["recall_top", "insider_pct_mediano", "estabilidade", "k"],
        ascending=[False, False, False, True],
    )
    best_ae = aes.iloc[0]
    print(f"\nMelhor AE: {best_ae['arch']} k={best_ae['k']} "
          f"(recall={best_ae['recall_top']:.2f}, estabilidade={best_ae['estabilidade']:.2f})")
    print("\nGrade completa:")
    print(res.sort_values("recall_top", ascending=False)
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # --- Scores finais: ensembles normalizados POR MERCADO ---
    rank_ens = lambda runs: market_pct(
        np.mean([pd.Series(r).rank(pct=True).to_numpy() for r in runs], axis=0), slugs)
    df["score_ae"] = rank_ens(all_runs[(best_ae["arch"], best_ae["k"])])
    df["score_iforest"] = rank_ens(if_runs)
    df["score_combo"] = (df["score_ae"] + df["score_iforest"]) / 2

    # Detector primario: o melhor dos tres na validacao (recall, depois percentil).
    finals = {name: eval_ranking(df[col].to_numpy(), insiders, slugs, args.top_frac)
              for name, col in [("autoencoder", "score_ae"),
                                ("iforest", "score_iforest"),
                                ("combo", "score_combo")]}
    print("\nEnsembles finais (rank por mercado):")
    for name, e in finals.items():
        print(f"  {name}: recall@top1%mkt={e['recall_top']:.2f}  "
              f"pct_mediano={e['insider_pct_mediano']:.3f}")
    primary = max(finals, key=lambda n: (finals[n]["recall_top"],
                                         finals[n]["insider_pct_mediano"]))
    print(f"Detector primario: {primary}")

    col_primary = {"autoencoder": "score_ae", "iforest": "score_iforest",
                   "combo": "score_combo"}[primary]
    df["anomaly_score"] = df[col_primary]
    df["anomaly_rank"] = df["anomaly_score"].rank(ascending=False).astype(int)
    df["known_insider"] = insiders.astype(int)

    # --- insider_likeness: direcao da anomalia (assinatura documentada) ---
    # O score de anomalia diz O QUANTO a carteira destoa; este diz SE destoa na
    # direcao de insider (compra e segura, entra tarde, conta nova e dedicada) —
    # separa insiders de rings de wash trading (buy_frac~0.5, net_to_gross~0),
    # que tambem sao anomalos. Sem PnL (validacao post-hoc) e sem modelo:
    # media de percentis de rank, como o score heuristico da EDA.
    # v2 da assinatura: buy_frac e net_to_gross sairam (no tape completo os
    # insiders documentados tambem zeram posicao — fase 7 da evolucao); entram
    # as features de sequenciamento, que separam o ciclo unico do insider do
    # churn intercalado do wash trader.
    sinais = pd.DataFrame({
        "hold_time_log": df["hold_time_log"],
        "phase_sep": df["phase_sep"],
        "entry_rel": df["entry_rel"],
        "conta_nova": -np.log10(1 + df["account_age_days"]),
        "lifetime_share": df["lifetime_share"],
    })
    df["insider_likeness"] = sinais.rank(pct=True).mean(axis=1)
    # Triagem final: anomalo E com cara de insider.
    df["suspect_score"] = (df["anomaly_score"] + df["insider_likeness"]) / 2
    df["suspect_rank"] = df["suspect_score"].rank(ascending=False).astype(int)
    e_susp = eval_ranking(df["suspect_score"].to_numpy(), insiders, slugs, args.top_frac)
    print(f"  suspect (anomalia x likeness): recall@top1%mkt={e_susp['recall_top']:.2f}  "
          f"pct_mediano={e_susp['insider_pct_mediano']:.3f}")

    cols = ["wallet", "slug", "suspect_score", "suspect_rank", "anomaly_score",
            "anomaly_rank", "insider_likeness", "score_ae", "score_iforest",
            "score_combo", "known_insider", "pnl_proxy_log", "total_usdc",
            "n_trades", "entry_rel", "vwap_buy_price", "account_age_days",
            "history_capped"]
    df[cols].sort_values("suspect_rank").to_csv(out_dir / "anomaly_scores.csv", index=False)

    with open(out_dir / "model_summary.json", "w") as f:
        json.dump({
            "detector_primario": primary,
            "melhor_ae": {"encoder": list(ARCHS[best_ae["arch"]]), "bottleneck": int(best_ae["k"])},
            "features_entrada": INPUT_FEATURES,
            "seeds": args.seeds,
            "clip_iqr": args.clip,
            "validacao": {n: {k: round(v, 4) for k, v in e.items()}
                          for n, e in {**finals, "suspect": e_susp}.items()},
            "n_carteiras": len(df),
            "n_insiders_documentados": int(insiders.sum()),
        }, f, indent=2)

    # --- Validacao post-hoc com o PnL (fora do input do modelo) ---
    rho = df["suspect_score"].corr(df["pnl_proxy_log"], method="spearman")
    top = df.nsmallest(20, "suspect_rank")
    print(f"\nPost-hoc: Spearman(suspect_score, pnl_proxy_log) = {rho:.3f}")
    print(f"Top 20 suspeitas: {top['known_insider'].sum()} insiders documentados, "
          f"PnL mediano (log assinado) = {top['pnl_proxy_log'].median():.2f}")
    print(top[["wallet", "slug", "suspect_score", "insider_likeness", "pnl_proxy_log",
               "total_usdc", "entry_rel", "account_age_days"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaidas em {out_dir}/: grid_results.csv, anomaly_scores.csv, model_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
