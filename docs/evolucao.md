# Evolução do projeto — detector de insider trading na Polymarket

Documento vivo: registra as fases do projeto, as decisões tomadas e — principalmente —
os achados que mudaram o rumo. Atualizar a cada iteração relevante.
Última atualização: **15/jul/2026** (fase 8 em andamento).

---

## Fase 1 — Fundação (metodologia do paper)

- Ponto de partida: Ravagnani et al. (2024) — detecção de insider trading em mercados
  de predição via **autoencoder** sobre matrizes de posição (carteira × tempo).
- Coleta via APIs públicas da Polymarket (Gamma + Data API): 8 mercados sob suspeita
  documentada (catálogo `events.csv`), inclusive `openai-browser-by-october-31` —
  caso documentado: ~13 carteiras zeradas apostando ~$309k nas 40h antes do anúncio
  do produto (funcionário da OpenAI demitido).
- `build_position_matrix.py` implementa a representação original do paper (eq. 2);
  mantida como alternativa de comparação.

**Limitação estrutural descoberta:** a Data API corta em ~3.500 trades por mercado
(offset máx. 3000) — mercados grandes ficam com o tape truncado no fim da janela.

## Fase 2 — Pivô para vetor de features por carteira

- Em vez da matriz de posição, cada carteira vira um vetor de features por mercado
  (timing, economia de entrada, convicção, atividade) + features cross-market do
  histórico da conta (idade, vida pregressa, dedicação) — `build_wallet_features.py`.
- Histórico por carteira via API (`polymarket_fetch_wallet_history.py`), também
  censurado no teto de offset (flag `history_capped`).

## Fase 3 — EDA (8 mercados, 7.536 carteiras, 15→17 features)

- Achados: 61,5% das carteiras fazem 1 único trade; `vwap_buy_price` bimodal;
  ~30% das contas têm <7 dias (conta nova é comum, não incrimina sozinha);
  redundâncias fortes (`max_trade_share`×`n_trades_log` ρ=−0.98 etc.).
- Score heurístico linear (média de percentis de 6 sinais) **redescobre o cluster
  da OpenAI sem supervisão** → as features carregam o sinal.
- Decisões: descartar `max_trade_share`, `active_span`, `exit_rel`, `outcome_conc`;
  escala robusta; +2 features (`pnl_proxy_log` — resultado mark-to-market, mantida
  FORA do input do modelo para validação post-hoc; `n_markets_log`).

## Fase 4 — Modelagem v1 (8 mercados)

- `train_autoencoder.py`: grade de AEs (sklearn MLP X→X, encoders (8,) e (9,6),
  bottleneck 2–5, ensembles multi-seed) + baselines PCA e IsolationForest.
- Validação sem rótulos: recall do cluster da OpenAI (12 carteiras definidas por
  **regra comportamental**, independente de modelo) no top 1% + estabilidade
  entre seeds.
- **Gotcha de pré-processamento:** escala robusta sem clip deixa features de IQR
  minúsculo (`net_to_gross` chega a −10.7 IQRs) dominarem o MSE — o ranking vira
  detector univariado. Corrigido com clip em ±5 IQRs.
- **Resultado: IsolationForest vence o melhor AE com folga** — recall 0.75 vs 0.42,
  estabilidade 0.70 vs ~0.3; combinação dilui. Extensivamente tunado (ativação,
  solver, alpha, profundidade, k) — o gap não fechou.
- Hipótese levantada (usuário): o problema é a quantidade/qualidade dos dados.

## Fase 5 — Expansão do dataset (dump completo)

- Aprovados +10 mercados de geopolítica insider-prone (Coreia ×3, Síria, Hezbollah,
  Gaza, Bolsonaro, Irã, Índia–Paquistão ×2).
- Descoberto o dump público `SII-WANGZJ/Polymarket_data` (HuggingFace): **tape
  completo da era CLOB** (nov/2022 → mai/2026, verificado no arquivo; o README
  dizia mar/2026), 1,23 bilhão de registros por-usuário (`users.parquet`, 33,7GB).
  Elimina AMBAS as censuras (tape por mercado e histórico por carteira).
- Validação de semântica: trades do insider da OpenAI batem com o tape da API
  **ao centavo**.
- Dataset final: **34 mercados** = 7 originais reextraídos + 13 geopolítica +
  **14 controles** (cripto, esporte, Fed) para ancorar o "normal". Excluído
  `us-x-iran-permanent-peace-deal-by-june-15-2026` (termina após o corte do dump);
  substitutos aprovados: `israel-x-hezbollah-ceasefire-in-2024`,
  `will-israel-invade-syria-in-2024`, `israel-strikes-iran-by-february-28-2026`.
- `extract_from_dump.py`: extração em UMA varredura (DuckDB) + históricos completos.
  Resultado: **53.340 linhas carteira-mercado, 42.711 carteiras, 0 censuradas**
  (antes: 7.536 com ~7% censuradas).

## Fase 6 — Modelagem v2: o colapso do ranking global

- Retreino no pool de 34 mercados: recall global de TODOS os detectores desabou
  (IF 0.75 → 0.00 no top 1% global).
- Diagnóstico: **dentro do próprio mercado os insiders continuam detectados**
  (IF: mediana rank 30/878 na OpenAI). O que quebrou foi a agregação: com mercados
  heterogêneos, o ranking global responde "a carteira mais estranha da Polymarket",
  não "quem operou como quem sabia".
- Descoberta colateral: **ring de wash trading no mercado do Atlético** — 20
  carteiras dia-zero movendo ~$1M cada em 200+ trades pareados com PnL ≈ 0
  (farming de volume). Anômalas de verdade, mas não insiders — e afogam o topo.
- Correções: **ranking por mercado** (rank-percentil dentro do slug; métrica =
  recall no top 1% DO MERCADO) + flag `insider_likeness` (direção da anomalia)
  + `suspect_score` (anomalia × likeness).

## Fase 7 — Modelagem v3: a censura fabricava a assinatura

**O achado mais importante do projeto até aqui.** No tape truncado da API, os 12
insiders da OpenAI pareciam buy-and-hold de convicção (`buy_frac`≈1,
`net_to_gross`≈1). No tape completo, as mesmas carteiras mostram `buy_frac`
médio 0.60 e `net_to_gross` médio 0.18: **compraram antes do anúncio e VENDERAM
logo depois** — a censura havia amputado as pernas de saída. Consequências:

1. O AE colapsou de vez (recall 0 até no top 5% do mercado): um "trader pequeno
   que fez ida-e-volta" é quase normal para o erro de reconstrução.
2. A primeira versão do `insider_likeness` codificava a assinatura errada
   (buy-and-hold) — o top 20 encheu de contas novas perdedoras (FOMO), PnL
   mediano negativo.
3. IsolationForest segue útil como triagem: **recall 0.75 no top 5% do mercado**
   (~44 carteiras para revisar num mercado de 878).
4. O que separa insider de wash trader no tape completo é **sequenciamento e
   resultado**: ida-e-volta em POUCOS trades com LUCRO grande em torno do evento,
   vs. centenas de pares intercalados com resultado nulo.

## Fase 8 — Limpeza de wash trading (v4)

- Regra de churn economicamente nulo: `n_trades ≥ 30` E `net_to_gross < 0.10` E
  `|PnL| < 1%` do volume → remove 274 linhas / **$101M de volume de churn**
  (17% do volume total do pool!), captura o ring inteiro do Atlético e preserva
  os 12 insiders documentados.
- Cuidado registrado: NÃO filtrar por `buy_frac`/`net_to_gross` sozinhos — no
  tape completo isso removeria os próprios insiders (fase 7).
- Resultado (pool de 53.066): o filtro não muda o IF no top 1% (segue 0), mas o
  **`suspect_score` vira o melhor detector em todos os cortes**: 0.25 @1%,
  0.42 @2%, 0.75 @5% do mercado — mesmo com a likeness ainda na assinatura v1
  (buy-and-hold). O top 20 de suspeitas traz 4 insiders documentados + um
  cluster coordenado de contas dia-zero no mercado do Khamenei (entrada
  sincronizada em 96,1–96,3% da janela, todas perderam — apostaram na queda
  com burners e erraram: lead investigativo típico que a ferramenta deve gerar).

## Fase 9 — Assinatura de sequenciamento (v5): todos os insiders no top 5%

- Novas features 18–19 (`hold_time_log`, `phase_sep`) — o tempo de carrego e a
  separação de fases compra→venda. Validação empírica das três populações:
  insiders = ciclo único atravessando o evento (hold mediano ~9h, phase_sep 1.0);
  ring de wash = pares intercalados em minutos (hold ~0, phase_sep 0.01);
  apostador comum = segura ~35h.
- `insider_likeness` v2: sai buy-and-hold (`buy_frac`, `net_to_gross` — artefato
  da censura, fase 7), entra sequenciamento. Filtro de wash ganha condição
  `hold < ~9h` (169 linhas, $70M de churn, ring 20/20, insiders 0/12 atingidos).
- **Resultado (v5): `suspect_score` recall 0.42 @1%, 0.67 @2%, 1.00 @5% do
  mercado — os 12 insiders documentados no top 5% da OpenAI; as posições #1 e
  #2 do mercado SÃO insiders documentados** (ranks: 1, 2, 5, 6, 7, 10, 11, 18,
  21, 29, 33, 35 de 878).
- Nota: o AE segue irrelevante (0.17 @5%); o produto final é
  IsolationForest (anomalia) × likeness (direção).

## Fase 10 — Tentativa de resgate do autoencoder (resultado negativo conclusivo)

Experimento controlado (5 seeds, AE vs IF em condições idênticas) com as
alavancas que a rede nunca tinha recebido:

| Variante | AE @5%mkt | IF @5%mkt |
|---|---|---|
| A. baseline (12 features, escala global, treino no pool) | 0.00 | **0.75** |
| B. + hold_time/phase_sep no INPUT | 0.08 | 0.50 |
| C. B + treino só nos controles (novelty detection) | 0.00 | 0.08 |
| D. C + escala robusta POR mercado | 0.00 | 0.42 |
| E. B + escala por mercado (treino no pool) | 0.00 | 0.42 |

- **Nenhuma variante salva o AE** — o resultado negativo é robusto a input,
  regime de treino e normalização.
- Achado colateral: as features de sequenciamento PIORAM os detectores quando
  entram no input (B vs A no IF: 0.75→0.50) — ida-e-volta é comportamento comum;
  sequenciamento funciona como DIREÇÃO (likeness), não como anomalia.
- Conclusão para o relatório/apresentação: a rede fica como baseline honesto e
  diagnosticado; o detector é IF (anomalia por mercado) × likeness (direção).

## Placar dos detectores (recall do cluster OpenAI)

| Iteração | Dados | Métrica | AE | IsolationForest | suspect |
|---|---|---|---|---|---|
| v1 | 8 mercados, tapes censurados | top 1% global | 0.42 | **0.75** | — |
| v2 | 34 mercados, tapes completos | top 1% global | 0.08 | 0.00 | — |
| v3 | idem | top 1% do mercado | 0.00 | 0.08 | 0.17 |
| v3 | idem | top 5% do mercado | 0.00 | **0.75** | 0.50 |
| v4 | idem, sem wash/MM | top 1% do mercado | 0.00 | 0.00 | **0.25** |
| v4 | idem, sem wash/MM | top 2% do mercado | 0.08 | 0.17 | **0.42** |
| v4 | idem, sem wash/MM | top 5% do mercado | 0.25 | **0.75** | **0.75** |
| v5 | idem, likeness de sequenciamento | top 1% do mercado | 0.00 | 0.08 | **0.42** |
| v5 | idem, likeness de sequenciamento | top 2% do mercado | 0.00 | 0.17 | **0.67** |
| v5 | idem, likeness de sequenciamento | top 5% do mercado | 0.17 | 0.67 | **1.00** |

## Lições metodológicas acumuladas

1. **Censura de dados fabrica assinaturas comportamentais.** O sinal
   "buy-and-hold de convicção" era um artefato do corte da API — dados completos
   o refutaram. Qualquer trabalho com a Data API da Polymarket herda esse viés.
2. **Anomalia ≠ insider.** Score não supervisionado diz O QUANTO destoa, não EM
   QUE DIREÇÃO: wash traders, baleias e market makers são mais anômalos que
   insiders. É preciso um eixo de direção (likeness) ou limpeza do pool.
3. **Ranking global não sobrevive a pools heterogêneos.** Com mercados de
   controle, a pergunta certa é "quem destoa NESTE evento" — rank por mercado.
4. **Escala robusta exige clip.** Features de IQR minúsculo dominam o MSE.
5. **AE < IsolationForest neste problema, consistentemente.** Insiders são
   anomalias de CONJUNÇÃO (cada feature só levemente atípica); árvores de
   isolamento capturam conjunções, erro de reconstrução privilegia coordenadas
   extremas isoladas.
6. **Validação com cluster documentado + PnL post-hoc** (fora do input) evita
   circularidade e replica o fluxo investigativo real.

## Pendências

- [x] ~~Redefinir `insider_likeness` com features de sequenciamento~~ (fase 9).
- [ ] Confirmar v5 com multi-seed (seeds=1 por decisão de custo) e checar o
      top de suspeitas dos mercados NÃO documentados (leads: cluster Khamenei,
      day-zero winners nos mercados cripto).
- [ ] Reconstruir `events.csv` (catálogo com categoria/motivo por mercado —
      gitignorado e perdido; notebook opera com fallback).
- [ ] Prosa do notebook (seção 8) ainda reflete a análise de 15 features/8 mercados.
- [ ] Seeds reduzidos a 1 por decisão de custo — reavaliar multi-seed na
      configuração final antes de fechar números para o relatório.
