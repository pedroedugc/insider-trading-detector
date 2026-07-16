"""
Extrai mercados e historicos de carteira do dump publico de trades do
Polymarket (HuggingFace: SII-WANGZJ/Polymarket_data), substituindo as duas
coletas via API — sem o teto de ~3500 trades por mercado nem a censura do
historico por carteira.

Arquivos do dump (baixados uma vez para --dump-dir):
  users.parquet    1 linha por (fill x parte): address, role (maker/taker),
                   direction (BUY/SELL), token_amount, price, usd_amount,
                   timestamp, condition_id, nonusdc_side (token1/token2).
                   Ordenado por address — filtros por carteira sao baratos.
  markets.parquet  catalogo: slug, condition_id, token1/2, answer1/2, volume.

Cobertura do dump: nov/2022 a 04/mai/2026 (era CLOB; verificado no proprio
arquivo — o README diz mar/2026, mas o snapshot e mais novo). Mercados com
trades apos o corte ficam com o tape truncado — nao usar o dump para eles.

Passo 1 (--slug/--slugs-file): tape completo de cada mercado ->
  data/raw/<slug>/trades.csv no schema do pipeline (proxyWallet, side, size,
  price, timestamp, outcome, conditionId). Filtro --min-usd 100 por trade,
  consistente com a coleta original (filtro_cash_min do events.csv).

Passo 2 (--histories): agrega o historico COMPLETO (sem filtro de valor) de
  toda carteira presente em data/raw/*/trades.csv (inclusive tapes vindos da
  API) -> data/wallets/wallet_histories.csv, mesmo schema do
  polymarket_fetch_wallet_history.py, sempre com capped=0. Carteiras cuja
  vida toda e posterior ao corte do dump nao aparecem (ficam sem historico).

Uso:
  python scripts/extract_from_dump.py --slug <slug> [--slug <slug> ...]
  python scripts/extract_from_dump.py --slugs-file slugs.txt
  python scripts/extract_from_dump.py --histories          # so o passo 2
  python scripts/extract_from_dump.py --slug <slug> --histories

Requer: duckdb, pandas. Dump em --dump-dir (padrao C:/Users/lolfa/polymarket_data).
"""

import argparse
import json
from pathlib import Path

import duckdb
import pandas as pd

DEFAULT_DUMP_DIR = r"C:\Users\lolfa\polymarket_data"

HISTORY_FIELDS = [
    "wallet", "n_trades_total", "capped", "earliest_ts", "latest_ts",
    "n_markets", "lifetime_usdc", "per_market_json",
]


def resolve_markets(con, slugs: list) -> pd.DataFrame:
    """slug -> condition_id + mapeamento token1/token2 -> Yes/No."""
    mk = con.execute(
        "SELECT slug, condition_id, answer1, answer2, volume, end_date "
        "FROM markets WHERE slug IN (SELECT unnest(?))", [slugs]
    ).df()
    missing = set(slugs) - set(mk["slug"])
    if missing:
        raise SystemExit(f"Slugs ausentes do markets.parquet: {sorted(missing)}")
    dup = mk[mk.duplicated("slug", keep=False)]
    if len(dup):
        raise SystemExit(f"Slug ambiguo no markets.parquet:\n{dup}")
    return mk


def extract_markets(con, mk: pd.DataFrame, out_dir: Path, min_usd: float, force: bool) -> None:
    """Todos os mercados em UMA varredura do users.parquet (a varredura domina
    o custo; por-mercado seriam ~1 min x N mercados)."""
    if not force:
        done = mk["slug"].apply(lambda s: (out_dir / s / "trades.csv").exists())
        for s in mk.loc[done, "slug"]:
            print(f"{s}: ja existe — pulando (use --force para sobrescrever).")
        mk = mk[~done]
    if mk.empty:
        return
    con.register("sel", mk[["slug", "condition_id", "answer1", "answer2"]])
    df = con.execute("""
        SELECT s.slug,
               u.address       AS proxyWallet,
               u.direction     AS side,
               u.token_amount  AS size,
               u.price,
               u.timestamp,
               CASE WHEN u.nonusdc_side = 'token1' THEN s.answer1 ELSE s.answer2 END AS outcome,
               u.condition_id  AS conditionId,
               u.transaction_hash AS transactionHash,
               u.role
        FROM users u JOIN sel s ON u.condition_id = s.condition_id
        WHERE u.usd_amount >= ?
        ORDER BY u.timestamp
    """, [min_usd]).df()
    for slug, tape in df.groupby("slug"):
        out = out_dir / slug / "trades.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        tape.drop(columns=["slug"]).to_csv(out, index=False)
        print(f"{slug}: {len(tape)} trades, {tape['proxyWallet'].nunique()} carteiras -> {out}")


def build_histories(con, raw_dir: Path, out_path: Path) -> None:
    """Historico de vida de toda carteira presente nos tapes de data/raw."""
    wallets, target_cids = set(), set()
    for csv_path in sorted(raw_dir.glob("*/trades.csv")):
        df = pd.read_csv(csv_path, usecols=["proxyWallet", "conditionId"])
        wallets.update(df["proxyWallet"].dropna().unique())
        target_cids.update(df["conditionId"].dropna().unique())
    print(f"Historicos: {len(wallets)} carteiras, {len(target_cids)} mercados alvo.")

    con.register("target_wallets", pd.DataFrame({"wallet": sorted(wallets)}))
    con.register("target_cids", pd.DataFrame({"cid": sorted(target_cids)}))

    # Vida inteira (sem filtro de valor), so das carteiras alvo.
    # users.parquet e ordenado por address -> pushdown poda os row groups.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE base AS
        SELECT address, timestamp, usd_amount, condition_id
        FROM users
        WHERE address IN (SELECT wallet FROM target_wallets)
    """)
    agg = con.execute("""
        SELECT address AS wallet,
               COUNT(*)                    AS n_trades_total,
               0                           AS capped,
               MIN(timestamp)              AS earliest_ts,
               MAX(timestamp)              AS latest_ts,
               COUNT(DISTINCT condition_id) AS n_markets,
               ROUND(SUM(usd_amount), 2)   AS lifetime_usdc
        FROM base GROUP BY address
    """).df()

    # Por mercado alvo: primeiro trade, volume e atividade ANTES da entrada.
    pm = con.execute("""
        WITH pm AS (
            SELECT address, condition_id,
                   MIN(timestamp)            AS first_ts,
                   ROUND(SUM(usd_amount), 2) AS usdc,
                   COUNT(*)                  AS n_trades
            FROM base
            WHERE condition_id IN (SELECT cid FROM target_cids)
            GROUP BY address, condition_id
        )
        SELECT pm.*,
               COALESCE(pr.prior_trades, 0) AS prior_trades,
               COALESCE(pr.prior_usdc, 0)   AS prior_usdc
        FROM pm
        LEFT JOIN (
            SELECT p.address, p.condition_id,
                   COUNT(*)                     AS prior_trades,
                   ROUND(SUM(b.usd_amount), 2)  AS prior_usdc
            FROM pm p JOIN base b
              ON b.address = p.address AND b.timestamp < p.first_ts
            GROUP BY p.address, p.condition_id
        ) pr USING (address, condition_id)
    """).df()

    per_market = {
        wallet: {
            r.condition_id: {
                "first_ts": int(r.first_ts), "usdc": float(r.usdc),
                "n_trades": int(r.n_trades), "prior_trades": int(r.prior_trades),
                "prior_usdc": float(r.prior_usdc),
            } for r in g.itertuples()
        } for wallet, g in pm.groupby("address")
    }
    agg["per_market_json"] = agg["wallet"].map(
        lambda w: json.dumps(per_market.get(w, {})))

    sem_historico = len(wallets) - len(agg)
    if sem_historico:
        print(f"AVISO: {sem_historico} carteiras sem nenhum trade no dump "
              f"(vida inteira posterior ao corte de 04/mar/2026).")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    agg[HISTORY_FIELDS].to_csv(out_path, index=False)
    print(f"{len(agg)} historicos -> {out_path}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Extrai tapes e historicos do dump do Polymarket.")
    p.add_argument("--dump-dir", default=DEFAULT_DUMP_DIR)
    p.add_argument("--slug", action="append", default=[], help="Mercado a extrair (repetivel).")
    p.add_argument("--slugs-file", help="Arquivo com um slug por linha.")
    p.add_argument("--histories", action="store_true", help="Reconstroi wallet_histories.csv.")
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--out-histories", default="data/wallets/wallet_histories.csv")
    p.add_argument("--min-usd", type=float, default=100.0,
                   help="Filtro de valor por trade no tape (padrao 100, como na coleta via API).")
    p.add_argument("--force", action="store_true", help="Sobrescreve trades.csv existentes.")
    args = p.parse_args(argv)

    slugs = list(args.slug)
    if args.slugs_file:
        slugs += [s.strip() for s in Path(args.slugs_file).read_text().splitlines()
                  if s.strip() and not s.startswith("#")]
    if not slugs and not args.histories:
        raise SystemExit("Nada a fazer: passe --slug/--slugs-file e/ou --histories.")

    dump = Path(args.dump_dir)
    con = duckdb.connect()
    con.execute(f"CREATE VIEW users AS SELECT * FROM read_parquet('{dump / 'users.parquet'}')")
    con.execute(f"CREATE VIEW markets AS SELECT * FROM read_parquet('{dump / 'markets.parquet'}')")

    if slugs:
        mk = resolve_markets(con, slugs)
        extract_markets(con, mk, Path(args.raw_dir), args.min_usd, args.force)

    if args.histories:
        build_histories(con, Path(args.raw_dir), Path(args.out_histories))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
