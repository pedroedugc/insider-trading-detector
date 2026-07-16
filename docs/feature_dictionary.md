# Dicionário de Features — Carteiras Polymarket

19 features por carteira, construídas por `scripts/build_wallet_features.py`, usadas
como entrada do autoencoder de detecção de *insider trading* e do flag
`insider_likeness` (direção da anomalia).

| # | Feature | Grupo | Escala | O que mede | Assinatura de insider |
|---|---------|-------|--------|------------|----------------------|
| 1 | `entry_rel` | Timing | [0, 1] — fração da janela observada do mercado | Momento do **primeiro** trade da carteira no mercado | ≈ 1: entra pouco antes da resolução |
| 2 | `exit_rel` | Timing | [0, 1] — fração da janela | Momento do **último** trade | ≈ 1: entra e não sai até resolver |
| 3 | `active_span` | Timing | [0, 1] — fração da janela | Duração da atividade (último − primeiro trade) | ≈ 0: atividade pontual |
| 4 | `burst_24h` | Timing | (0, 1] — fração do volume da carteira | Máx. fração do volume USDC dentro de qualquer janela de 24h | ≈ 1: tudo em uma rajada |
| 5 | `vwap_buy_price` | Economia de entrada | (0, 1) — preço em USDC por share | Preço médio ponderado das compras | Baixo: compra o improvável que se confirma |
| 6 | `total_usdc_log` | Economia de entrada | log10(1 + USDC) ≈ [2, 6.5]* | Volume total movimentado no mercado | Alto: aposta grande |
| 7 | `max_trade_share` | Economia de entrada | (0, 1] — fração do volume | Maior trade individual / volume total | ≈ 1: uma tacada só |
| 8 | `buy_frac` | Convicção | [0, 1] — fração do volume | Fração compradora do volume USDC | ≈ 1: só compra (market maker ≈ 0.5) |
| 9 | `net_to_gross` | Convicção | [0, 1] — razão de shares | \|posição líquida\| / volume bruto, por outcome | ≈ 1: nunca hedgeou nem realizou lucro |
| 10 | `outcome_conc` | Convicção | (0, 1] — fração do volume | Concentração no outcome dominante | ≈ 1: um outcome só |
| 11 | `n_trades_log` | Atividade | log10(1 + nº) ≈ [0.3, 3] | Número de trades no mercado | Baixo: poucos trades decisivos |
| 12 | `mean_trade_usdc_log` | Atividade | log10(1 + USDC) | Tamanho médio do trade | Alto: trades grandes |
| 13 | `pnl_proxy_log` | Resultado | sign(pnl) · log10(1 + \|pnl\|) ≈ [−4.5, 4.5] | PnL mark-to-market: shares líquidos × último preço do tape + fluxo USDC líquido. Mercados resolvidos → último preço ≈ payout | Alto positivo: acertou grande (a assinatura mais direta) |
| 14 | `hold_time_log` | Sequenciamento | log10(1 + horas) | Tempo entre o centro (ponderado por USDC) das compras e o das vendas; sem vendas: até o fim do tape | Médio/alto: carregou a posição pelo evento. **≈ 0 = wash trader** (pares fecham em minutos) |
| 15 | `phase_sep` | Sequenciamento | [0, 1] — fração do volume vendido | Fração das vendas DEPOIS da última compra (sem vendas: 1) | ≈ 1: um ciclo compra→evento→venda. ≈ 0: compras e vendas intercaladas (wash/MM) |
| 16 | `account_age_days` | Cross-market | dias ≥ 0 (bruto; log1p no modelo)** | Idade da conta na entrada deste mercado | ≈ 0: conta nova (não implica sozinho em insider — ver nota) |
| 17 | `prior_trades_log` | Cross-market | log10(1 + nº)** | Trades da conta **antes** de entrar neste mercado | 0: sem vida pregressa |
| 18 | `lifetime_share` | Cross-market | [0, 1] — fração do volume da vida | Volume neste mercado / volume total da conta | ≈ 1: a conta existe (quase) só para esta aposta |
| 19 | `n_markets_log` | Cross-market | log10(1 + nº)** | Mercados distintos já negociados pela conta (vida toda) | Baixo: conta que existe para pouquíssimos mercados |

**Nota (fase 7 da evolução):** no tape completo, os insiders documentados **não**
são buy-and-hold — compram antes do evento e vendem depois (`buy_frac` ≈ 0.6,
`net_to_gross` ≈ 0.18 no cluster da OpenAI). `buy_frac` e `net_to_gross` seguem
como features do modelo, mas saíram da assinatura do `insider_likeness`; quem
separa insider de wash trader é o **sequenciamento** (14–15).

\* mínimo ≈ 2 porque a coleta usou filtro de trades ≥ \$100 (`filtro_cash_min` no `events.csv`).

\*\* censurado no teto da API (offset 3000) para contas com >~3.500 trades: `account_age_days` e
`n_markets_log` viram **limites inferiores** e `prior_trades_log` satura. Ver flag `history_capped`
(metadado, não-feature).

## Colunas de metadados (não entram no modelo)

`wallet`, `slug`, `n_trades`, `total_usdc`, `history_capped`, `categoria`, `motivo_suspeita`.

## Nota importante: idade da conta não é suspeita por si só

~30% das carteiras no dataset têm menos de 7 dias de idade — ser "nova" é comum, não
excepcional. O sinal de insider está na **conjunção** de conta nova + volume alto +
entrada tardia + convicção direcional (compra, sem hedge, preço baixo). Uma conta nova
sem convicção direcional (ex.: `buy_frac ≈ 0.5`, `net_to_gross ≈ 0`) tende a ser
*wash trading* (farming de volume), não insider trading — ver exemplo analisado na
conversa do notebook (carteira `0x9767c66dca9c37a07fac734e8b3ddca44cd5795e`, mercado
`israel-x-iran-ceasefire-before-july`: 7 pares compra/venda em 7 minutos, sempre a
um tick de prejuízo, sem posição líquida).
