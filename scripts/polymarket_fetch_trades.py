"""
Baixa toda a atividade de trades de um mercado especifico do Polymarket.

Fluxo:
  1. Resolve o slug do mercado -> condition_id usando a Gamma API.
  2. Pagina o endpoint /trades da Data API ate esgotar os resultados.
  3. Salva tudo em CSV e JSON.

Uso:
  python polymarket_fetch_trades.py trump-wins-2024
  python polymarket_fetch_trades.py trump-wins-2024 --out meus_trades

Requer apenas a biblioteca `requests` (pip install requests).
Todos os dados sao publicos; nenhuma chave de API e necessaria.
"""

import argparse
import csv
import json
import sys
import time
from typing import Optional

import requests

GAMMA_BASE = "https://gamma-api.polymarket.com"
DATA_BASE = "https://data-api.polymarket.com"

# Tamanho de pagina. O endpoint aceita ate ~500; usamos 500 para
# minimizar o numero de chamadas.
PAGE_SIZE = 500

# Pausa entre chamadas para evitar rate limiting (em segundos).
SLEEP_BETWEEN_CALLS = 0.25


def resolve_condition_id(slug: str) -> str:
    """Dado o slug de um mercado ou evento, retorna o condition_id correspondente.

    Tenta primeiro o endpoint /markets. Se nao encontrar, tenta /events e
    extrai o condition_id do primeiro mercado do evento.
    """
    # --- tentativa 1: endpoint /markets ---
    url = f"{GAMMA_BASE}/markets"
    resp = requests.get(url, params={"slug": slug}, timeout=30)
    resp.raise_for_status()
    markets = resp.json()

    if markets:
        market = markets[0]
        condition_id = market.get("conditionId")
        if condition_id:
            question = market.get("question", "(sem titulo)")
            print(f"Mercado encontrado: {question}")
            print(f"  condition_id = {condition_id}")
            return condition_id

    # --- tentativa 2: endpoint /events ---
    print(f"  Nao encontrado em /markets. Tentando /events...")
    url = f"{GAMMA_BASE}/events"
    resp = requests.get(url, params={"slug": slug}, timeout=30)
    resp.raise_for_status()
    events = resp.json()

    if not events:
        raise ValueError(
            f"Nenhum mercado ou evento encontrado para o slug '{slug}'."
        )

    event = events[0]
    event_markets = event.get("markets", [])
    if not event_markets:
        raise ValueError(
            f"Evento '{slug}' encontrado, mas sem mercados. "
            f"Resposta: {json.dumps(event)[:300]}"
        )

    if len(event_markets) > 1:
        print(
            f"  Evento com {len(event_markets)} mercados; usando o primeiro. "
            "Use --condition-id para escolher outro."
        )
        for i, m in enumerate(event_markets):
            print(f"    [{i}] {m.get('question', '?')} -> {m.get('conditionId', '?')}")

    market = event_markets[0]
    condition_id = market.get("conditionId")
    if not condition_id:
        raise ValueError(
            f"Evento '{slug}' encontrado, mas o mercado nao tem conditionId. "
            f"Resposta: {json.dumps(market)[:300]}"
        )

    title = event.get("title", "(sem titulo)")
    question = market.get("question", "(sem titulo)")
    print(f"Evento encontrado: {title}")
    print(f"  Mercado: {question}")
    print(f"  condition_id = {condition_id}")
    return condition_id


def fetch_all_trades(
    condition_id: str,
    filter_type: Optional[str] = None,
    filter_amount: Optional[float] = None,
) -> list:
    """Pagina o endpoint /trades ate trazer todos os trades do mercado.

    O endpoint usa paginacao por offset. Continuamos pedindo paginas ate
    receber uma pagina com menos resultados que PAGE_SIZE (= ultima pagina).

    A Data API impoe um teto rigido de offset = 3000 (erro "max historical
    activity offset exceeded" acima disso), entao no maximo ~3500 trades
    mais recentes ficam disponiveis por mercado. Como os trades vem em
    ordem decrescente de timestamp, isso cobre justamente a janela mais
    proxima da resolucao -- a mais relevante para detectar comportamento
    de insider. Quando o teto e atingido, paramos e avisamos.

    Filtro de size (opcional): filter_type deve ser 'CASH' (valor em USDC)
    ou 'TOKENS' (quantidade de shares), e filter_amount e o piso minimo.
    Os dois precisam ser fornecidos juntos -- a API exige isso.
    """
    url = f"{DATA_BASE}/trades"
    all_trades = []
    offset = 0

    while True:
        params = {
            "market": condition_id,
            "limit": PAGE_SIZE,
            "offset": offset,
        }
        if filter_type and filter_amount is not None:
            params["filterType"] = filter_type
            params["filterAmount"] = filter_amount
        resp = requests.get(url, params=params, timeout=30)
        if resp.status_code == 400 and "offset" in resp.text.lower():
            print(
                f"  offset {offset}: limite da API atingido ({resp.text.strip()}). "
                f"Mantendo os {len(all_trades)} trades mais recentes ja coletados."
            )
            break
        resp.raise_for_status()
        page = resp.json()

        if not isinstance(page, list):
            raise RuntimeError(
                f"Resposta inesperada da Data API: {json.dumps(page)[:300]}"
            )

        all_trades.extend(page)
        print(f"  offset {offset}: +{len(page)} trades (total {len(all_trades)})")

        # Ultima pagina: veio menos que o tamanho cheio.
        if len(page) < PAGE_SIZE:
            break

        offset += PAGE_SIZE
        time.sleep(SLEEP_BETWEEN_CALLS)

    return all_trades


def save_outputs(trades: list, out_prefix: str) -> None:
    """Salva os trades em JSON (fiel) e CSV (achatado para analise)."""
    json_path = f"{out_prefix}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(trades, f, ensure_ascii=False, indent=2)
    print(f"JSON salvo em: {json_path}")

    if not trades:
        print("Nenhum trade para salvar em CSV.")
        return

    # Une todas as chaves vistas para montar o cabecalho do CSV, ja que
    # trades podem ter campos opcionais que aparecem so em alguns registros.
    fieldnames = []
    for t in trades:
        for k in t.keys():
            if k not in fieldnames:
                fieldnames.append(k)

    csv_path = f"{out_prefix}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for t in trades:
            writer.writerow(t)
    print(f"CSV salvo em:  {csv_path}")


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Baixa todos os trades de um mercado Polymarket."
    )
    parser.add_argument("slug", help="Slug do mercado (ex: trump-wins-2024)")
    parser.add_argument(
        "--out",
        default=None,
        help="Prefixo dos arquivos de saida (padrao: o proprio slug).",
    )
    parser.add_argument(
        "--condition-id",
        default=None,
        help="Passa o condition_id direto, pulando a resolucao via Gamma.",
    )
    parser.add_argument(
        "--filter-type",
        default=None,
        choices=["CASH", "TOKENS"],
        help="Tipo do filtro de size: CASH (USDC) ou TOKENS (shares). "
        "Deve vir junto com --filter-amount.",
    )
    parser.add_argument(
        "--filter-amount",
        type=float,
        default=None,
        help="Size minimo do trade (piso). Deve vir junto com --filter-type.",
    )
    args = parser.parse_args(argv)

    if (args.filter_type is None) != (args.filter_amount is None):
        parser.error(
            "--filter-type e --filter-amount devem ser usados juntos."
        )

    out_prefix = args.out or args.slug

    try:
        if args.condition_id:
            condition_id = args.condition_id
            print(f"Usando condition_id fornecido: {condition_id}")
        else:
            print(f"Resolvendo slug '{args.slug}'...")
            condition_id = resolve_condition_id(args.slug)

        print("Baixando trades (paginado)...")
        if args.filter_type:
            print(
                f"  filtro: {args.filter_type} >= {args.filter_amount}"
            )
        trades = fetch_all_trades(
            condition_id,
            filter_type=args.filter_type,
            filter_amount=args.filter_amount,
        )
        print(f"Total de trades coletados: {len(trades)}")

        save_outputs(trades, out_prefix)
    except requests.HTTPError as e:
        print(f"Erro HTTP: {e}", file=sys.stderr)
        return 1
    except (ValueError, RuntimeError) as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
