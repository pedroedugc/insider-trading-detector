"""
Constroi a matriz de posicoes (carteiras x tempo) a partir do CSV de trades
do Polymarket, seguindo a metodologia de Ravagnani et al. (2024).

A saida e a matriz X que alimenta o autoencoder:
  - cada LINHA e uma carteira (investidor)
  - cada COLUNA e um instante da grade temporal
  - cada celula e a posicao liquida normalizada da carteira naquele instante

Pipeline (espelha o paper):
  1. Para cada trade, calcula volume com sinal: +size se BUY, -size se SELL.
  2. Reamostra para uma grade temporal regular (horaria por padrao).
  3. Acumula a posicao ao longo do tempo (soma cumulativa) por carteira.
  4. Normaliza cada carteira pelo seu maximo valor absoluto (eq. 2 do paper).
  5. Descarta carteiras com posicao constante (nao informativas).

Uso:
  python build_position_matrix.py trump-wins-2024.csv
  python build_position_matrix.py trades.csv --freq D --outcome Yes
  python build_position_matrix.py trades.csv --start 2024-10-01 --end 2024-11-05

Requer: pandas, numpy (pip install pandas numpy).

IMPORTANTE: os nomes das colunas do CSV do Polymarket podem variar. Os
padroes abaixo sao um chute informado; se o script reclamar de coluna
ausente, inspecione o cabecalho do CSV e ajuste via --col-*.
"""

import argparse
import sys

import numpy as np
import pandas as pd


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Constroi a matriz de posicoes por carteira para o autoencoder."
    )
    p.add_argument("csv", help="CSV de trades (saida do primeiro script).")
    p.add_argument(
        "--out",
        default=None,
        help="Arquivo de saida da matriz (padrao: <csv sem extensao>_X.csv).",
    )
    p.add_argument(
        "--freq",
        default="h",
        help="Frequencia da grade temporal: 'h' (horaria), 'D' (diaria), "
        "'15min', etc. Padrao: h.",
    )
    p.add_argument(
        "--start",
        default=None,
        help="Inicio da janela (ISO, ex: 2024-10-01). Padrao: primeiro trade.",
    )
    p.add_argument(
        "--end",
        default=None,
        help="Fim da janela (ISO). Padrao: ultimo trade.",
    )
    p.add_argument(
        "--outcome",
        default=None,
        help="Filtra trades de um unico outcome (ex: 'Yes'). Recomendado em "
        "mercados binarios. Requer --col-outcome valido.",
    )
    # Mapeamento de colunas -- ajustavel conforme o CSV real.
    p.add_argument("--col-wallet", default="proxyWallet",
                   help="Coluna do endereco da carteira. Padrao: proxyWallet.")
    p.add_argument("--col-side", default="side",
                   help="Coluna do lado (BUY/SELL). Padrao: side.")
    p.add_argument("--col-size", default="size",
                   help="Coluna do tamanho em shares. Padrao: size.")
    p.add_argument("--col-time", default="timestamp",
                   help="Coluna do timestamp. Padrao: timestamp.")
    p.add_argument("--col-outcome", default="outcome",
                   help="Coluna do outcome. Padrao: outcome.")
    return p.parse_args(argv)


def load_trades(args):
    df = pd.read_csv(args.csv)

    required = [args.col_wallet, args.col_side, args.col_size, args.col_time]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Colunas ausentes no CSV: {missing}.\n"
            f"Colunas disponiveis: {list(df.columns)}\n"
            f"Ajuste com --col-wallet / --col-side / --col-size / --col-time."
        )

    if args.outcome is not None:
        if args.col_outcome not in df.columns:
            raise ValueError(
                f"--outcome foi pedido mas a coluna '{args.col_outcome}' "
                f"nao existe. Colunas: {list(df.columns)}"
            )
        before = len(df)
        df = df[df[args.col_outcome].astype(str) == args.outcome]
        print(f"Filtro outcome='{args.outcome}': {before} -> {len(df)} trades.")
        if df.empty:
            raise ValueError("Nenhum trade apos o filtro de outcome.")

    return df


def to_datetime(series):
    """Converte timestamps para datetime. Tenta epoch (s) e depois ISO."""
    s = pd.to_numeric(series, errors="coerce")
    if s.notna().mean() > 0.9:
        # Maioria numerica -> assume epoch. Heuristica s vs ms pelo magnitude.
        unit = "ms" if s.dropna().median() > 1e12 else "s"
        return pd.to_datetime(s, unit=unit, errors="coerce")
    return pd.to_datetime(series, errors="coerce", utc=True).dt.tz_localize(None)


def build_matrix(df, args):
    wallet = args.col_wallet

    # Volume com sinal: BUY -> +, SELL -> -.
    side = df[args.col_side].astype(str).str.upper()
    sign = np.where(side.str.startswith("B"), 1.0, -1.0)
    size = pd.to_numeric(df[args.col_size], errors="coerce").fillna(0.0)
    df = df.assign(
        signed=sign * size,
        dt=to_datetime(df[args.col_time]),
    )
    df = df.dropna(subset=["dt"])

    # Recorta a janela temporal, se pedido.
    if args.start:
        df = df[df["dt"] >= pd.to_datetime(args.start)]
    if args.end:
        df = df[df["dt"] <= pd.to_datetime(args.end)]
    if df.empty:
        raise ValueError("Nenhum trade na janela temporal escolhida.")

    # Grade temporal regular cobrindo todo o periodo.
    t0 = df["dt"].min().floor(args.freq)
    t1 = df["dt"].max().ceil(args.freq)
    grid = pd.date_range(t0, t1, freq=args.freq)
    print(f"Grade temporal: {len(grid)} instantes de {t0} a {t1} (freq={args.freq}).")

    # Para cada carteira, soma o volume com sinal por bin e acumula no tempo.
    df["bin"] = df["dt"].dt.floor(args.freq)
    flow = (
        df.groupby([wallet, "bin"])["signed"]
        .sum()
        .unstack(fill_value=0.0)        # carteiras x bins (esparsa)
        .reindex(columns=grid, fill_value=0.0)
    )
    positions = flow.cumsum(axis=1)     # posicao acumulada = soma cumulativa

    n_before = len(positions)

    # Normalizacao pelo maximo valor absoluto de cada carteira (eq. 2).
    max_abs = positions.abs().max(axis=1)
    # Descarta carteiras com posicao constante (max_abs == 0 -> nunca varia).
    keep = max_abs > 0
    positions = positions[keep]
    max_abs = max_abs[keep]
    positions = positions.div(max_abs, axis=0)

    n_after = len(positions)
    print(f"Carteiras: {n_before} -> {n_after} apos descartar posicao constante.")
    print(f"Matriz X final: {positions.shape[0]} carteiras x {positions.shape[1]} instantes.")

    return positions


def main(argv=None):
    args = parse_args(argv)
    out = args.out or (args.csv.rsplit(".", 1)[0] + "_X.csv")

    try:
        df = load_trades(args)
        X = build_matrix(df, args)
    except (ValueError, KeyError) as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 1
    except FileNotFoundError:
        print(f"Arquivo nao encontrado: {args.csv}", file=sys.stderr)
        return 1

    X.to_csv(out)
    print(f"Matriz salva em: {out}")
    print("Linhas = carteiras (index), colunas = instantes da grade temporal.")
    print("Pronta para alimentar o autoencoder (cada linha e um vetor de dimensao T).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
