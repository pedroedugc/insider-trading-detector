"""
Baixa o historico completo de trades de cada carteira que aparece nos
mercados coletados, para calcular features cross-market (idade da conta,
atividade previa, share do mercado no volume total da carteira).

Fluxo:
  1. Le todos os data/raw/<slug>/trades.csv e coleta as carteiras unicas
     (uniao entre mercados) e os condition_ids alvo.
  2. Para cada carteira, pagina /trades?user=<wallet> da Data API ate
     esgotar (ou atingir o teto de offset = 3000, mesmo teto do fetch
     por mercado -- carteiras com >~3500 trades ficam censuradas, mas
     essas sao justamente as NAO-burner, entao a censura e informativa).
  3. Agrega por carteira: total de trades, timestamp mais antigo visto,
     numero de mercados distintos, volume USDC total; e, por mercado
     alvo: primeiro trade no mercado, volume no mercado, trades ANTES
     de entrar no mercado.
  4. Salva incrementalmente em data/wallets/wallet_histories.csv.
     Reexecutar retoma de onde parou (carteiras ja salvas sao puladas).

Uso:
  python polymarket_fetch_wallet_history.py
  python polymarket_fetch_wallet_history.py --raw-dir data/raw --out data/wallets/wallet_histories.csv

Requer: requests, pandas.
"""

import argparse
import csv
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

DATA_BASE = "https://data-api.polymarket.com"
PAGE_SIZE = 500
MAX_OFFSET = 3000          # teto rigido da Data API
SLEEP_BETWEEN_CALLS = 0.1  # pausa entre chamadas dentro de um worker
MAX_RETRIES = 5
DEFAULT_WORKERS = 5

_local = threading.local()


def get_session() -> requests.Session:
    """Uma Session por thread (requests.Session nao e thread-safe)."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    return _local.session

FIELDNAMES = [
    "wallet",
    "n_trades_total",      # total de trades vistos (censurado se capped=1)
    "capped",              # 1 se atingiu o teto de offset (historico incompleto)
    "earliest_ts",         # timestamp mais antigo visto
    "latest_ts",
    "n_markets",           # numero de conditionIds distintos
    "lifetime_usdc",       # soma de size*price sobre todo o historico visto
    "per_market_json",     # dict {conditionId alvo: {first_ts, usdc, n_trades, prior_trades, prior_usdc}}
]


def collect_wallets(raw_dir: Path):
    """Une as carteiras de todos os trades.csv e retorna tambem os
    condition_ids alvo (dos mercados investigados)."""
    wallets = set()
    target_cids = set()
    for csv_path in sorted(raw_dir.glob("*/trades.csv")):
        df = pd.read_csv(csv_path, usecols=["proxyWallet", "conditionId"])
        wallets.update(df["proxyWallet"].dropna().unique())
        target_cids.update(df["conditionId"].dropna().unique())
        print(f"  {csv_path.parent.name}: {df['proxyWallet'].nunique()} carteiras")
    return sorted(wallets), target_cids


def fetch_wallet_trades(wallet: str):
    """Pagina /trades?user= ate esgotar ou atingir o teto de offset.

    Retorna (lista de trades, capped). Cada trade mantem apenas os campos
    necessarios para a agregacao.
    """
    session = get_session()
    trades = []
    offset = 0
    capped = False
    while True:
        params = {"user": wallet, "limit": PAGE_SIZE, "offset": offset}
        for attempt in range(MAX_RETRIES):
            try:
                resp = session.get(f"{DATA_BASE}/trades", params=params, timeout=30)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            break
        else:
            raise RuntimeError(f"Falhas repetidas na API para {wallet} (offset {offset}).")

        if resp.status_code == 400 and "offset" in resp.text.lower():
            capped = True
            break
        resp.raise_for_status()
        page = resp.json()
        if not isinstance(page, list):
            raise RuntimeError(f"Resposta inesperada: {json.dumps(page)[:200]}")

        trades.extend(page)
        if len(page) < PAGE_SIZE:
            break
        offset += PAGE_SIZE
        if offset > MAX_OFFSET:
            capped = True
            break
        time.sleep(SLEEP_BETWEEN_CALLS)
    return trades, capped


def aggregate(wallet: str, trades: list, capped: bool, target_cids: set) -> dict:
    """Reduz o historico da carteira a uma linha do CSV de saida."""
    if not trades:
        return {
            "wallet": wallet, "n_trades_total": 0, "capped": int(capped),
            "earliest_ts": "", "latest_ts": "", "n_markets": 0,
            "lifetime_usdc": 0.0, "per_market_json": "{}",
        }

    ts = [int(t["timestamp"]) for t in trades]
    usdc = [float(t.get("size", 0) or 0) * float(t.get("price", 0) or 0) for t in trades]
    cids = [t.get("conditionId", "") for t in trades]

    per_market = {}
    for cid in target_cids & set(cids):
        idx = [i for i, c in enumerate(cids) if c == cid]
        first_ts = min(ts[i] for i in idx)
        per_market[cid] = {
            "first_ts": first_ts,
            "usdc": round(sum(usdc[i] for i in idx), 2),
            "n_trades": len(idx),
            "prior_trades": sum(1 for i in range(len(ts)) if ts[i] < first_ts),
            "prior_usdc": round(sum(usdc[i] for i in range(len(ts)) if ts[i] < first_ts), 2),
        }

    return {
        "wallet": wallet,
        "n_trades_total": len(trades),
        "capped": int(capped),
        "earliest_ts": min(ts),
        "latest_ts": max(ts),
        "n_markets": len(set(cids)),
        "lifetime_usdc": round(sum(usdc), 2),
        "per_market_json": json.dumps(per_market),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Baixa historico por carteira (features cross-market).")
    p.add_argument("--raw-dir", default="data/raw", help="Diretorio com <slug>/trades.csv.")
    p.add_argument("--out", default="data/wallets/wallet_histories.csv", help="CSV de saida (incremental).")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                   help=f"Threads paralelas (padrao: {DEFAULT_WORKERS}).")
    args = p.parse_args(argv)

    raw_dir = Path(args.raw_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("Coletando carteiras unicas dos mercados...")
    wallets, target_cids = collect_wallets(raw_dir)
    print(f"Total: {len(wallets)} carteiras unicas, {len(target_cids)} mercados alvo.")

    done = set()
    if out_path.exists():
        done = set(pd.read_csv(out_path, usecols=["wallet"])["wallet"])
        print(f"Retomando: {len(done)} carteiras ja coletadas.")

    todo = [w for w in wallets if w not in done]
    print(f"Faltam {len(todo)} carteiras.")

    write_header = not out_path.exists()
    t_start = time.time()
    write_lock = threading.Lock()
    done_count = [0]

    def process(wallet: str):
        trades, capped = fetch_wallet_trades(wallet)
        return aggregate(wallet, trades, capped, target_cids)

    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
            f.flush()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process, w): w for w in todo}
            for fut in as_completed(futures):
                wallet = futures[fut]
                try:
                    row = fut.result()
                except (RuntimeError, requests.HTTPError, requests.RequestException) as e:
                    print(f"  ERRO em {wallet}: {e}", file=sys.stderr, flush=True)
                    continue
                with write_lock:
                    writer.writerow(row)
                    f.flush()
                    done_count[0] += 1
                    i = done_count[0]
                if i % 100 == 0:
                    rate = i / (time.time() - t_start)
                    eta_min = (len(todo) - i) / rate / 60
                    print(f"  {i}/{len(todo)} carteiras ({rate:.1f}/s, ETA {eta_min:.0f} min)",
                          flush=True)

    print(f"Concluido. Historico salvo em: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
