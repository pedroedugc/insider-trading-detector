# Esboço da apresentação (10 min) — no formato do modelo

Cada slide referencia um arquétipo de `formato_apresentacao.md` (A1–A7).
Conteúdo pronto para virar slide; números todos verificados em `evolucao.md`.

---

## Slide 1 — Capa (A1, fundo escuro)
- Eyebrow: `PROJETO FINAL · REDES NEURAIS`
- Título (serifado, 2 linhas): **Detecção de Insider Trading na Polymarket**
- Subtítulo (itálico): *Autoencoders, baselines e 1,23 bilhão de trades — e por
  que os maiores achados vieram dos dados, não da arquitetura*
- Linha do grupo: (preencher) · Rodapé: disciplina · universidade · 2026.1

## Slide 2 — O que foi construído (A2, cards numerados)
- Card **01** `FEITO` — ETAPA DADOS — **Pipeline de dados completo**: dump público
  da era CLOB (1,23B registros), 34 mercados (13 geopolítica insider-prone +
  7 originais + 14 controles), 53k pares carteira-mercado, histórico sem censura.
- Card **02** `FEITO` — ETAPA MODELAGEM — **Detector em duas dimensões**: grade de
  autoencoders + IsolationForest/PCA (anomalia por mercado) × `insider_likeness`
  (direção da anomalia).
- Callout Σ **Consolidação:** os 12 insiders documentados da OpenAI no top 5% do
  seu mercado (12/12); as posições #1 e #2 do ranking SÃO insiders documentados.
- A SEGUIR (WIP): confirmação multi-seed · leads não documentados (cluster Khamenei).

## Slide 3 — O problema (A4, comparação de conceitos)
- Título: **Quem sabia antes? Detecção sem rótulos**
- Card 1 (ícone 🎯) — MERCADOS DE PREDIÇÃO — apostas em eventos reais
  (geopolítica, produtos, decisões judiciais); quem tem informação privilegiada
  lucra antes do evento. Chips: `geopolítica` `lançamentos` `judicial`
- Card 2 (ícone 🔍) — O CASO DOCUMENTADO — funcionário da OpenAI: ~13 carteiras
  recém-criadas apostam ~$309k no lançamento do navegador 40h antes do anúncio.
  Chips: `conta 0 dias` `$309k` `40h antes`
- Callout ✓: **Objetivo.** Detectar o padrão SEM rótulos — ninguém publica lista
  de insiders → detecção de anomalias não supervisionada (Ravagnani et al. 2024).

## Slide 4 — Dados: API censurada vs dump completo (A3, comparação A/B)
- Título: **A API esconde exatamente o que interessa**
- Card `API pública` — chip vermelho `Censurado` — corta em ~3.500 trades por
  mercado e por carteira; 8 mercados, 7,5k carteiras; a janela observada é
  enviesada para o fim do mercado.
- Card `Dump CLOB completo` — chip verde `Completo` — `1.23B` registros
  (2022–2026, HuggingFace + DuckDB); 34 mercados, `53.340` pares
  carteira-mercado, históricos exatos.
- Callout ?: **Pergunta-chave.** Por que 14 mercados-controle (cripto, esporte,
  Fed)? O modelo precisa aprender o "normal" onde insider é impossível.

## Slide 5 — Representação e validação (A4)
- Título: **19 features por carteira-mercado**
- Card 1 — VETOR DE FEATURES — timing, economia de entrada, convicção,
  atividade, sequenciamento, cross-market. Chips: `entry_rel` `vwap` `hold_time`
  `phase_sep` `idade da conta`
- Card 2 — VALIDAÇÃO SEM RÓTULOS — cluster da OpenAI definido por REGRA
  comportamental (12 carteiras), independente de modelo; métrica = recall no
  top X% do mercado. Chips: `idade=0` `entrada≥98%` `≥$5k`
- Callout ✓: **Anti-circularidade.** O PnL fica FORA do input — lucro valida
  depois (post-hoc), senão "ganhou → suspeito" seria tautologia.

## Slide 6 — Resultado 1: a rede perde para o baseline (A3)
- Título: **O autoencoder perde — e sabemos por quê**
- Card `autoencoder` — XGrade 2 profundidades × bottleneck 2–5, multi-seed —
  recall `0.42` — chip vermelho `Perde`
- Card `isolation forest` — 300 árvores, mesmo input — recall `0.75` — chip
  verde `Vence` *(dados v1; o padrão se repete em TODAS as 5 iterações + 5
  variantes de resgate: input, novelty detection, escala por mercado)*
- Callout ?: **Pergunta-chave.** Insiders são anomalias de CONJUNÇÃO (cada
  feature só levemente atípica). Árvores de isolamento capturam conjunções;
  o erro de reconstrução privilegia coordenadas extremas isoladas.

## Slide 7 — Resultado 2: a censura fabricava a assinatura (A3)
- Título: **Dados censurados inventam sinal**
- Card `tape censurado (API)` — os 12 insiders parecem buy-and-hold —
  `buy_frac ≈ 1.0` · `net_to_gross ≈ 1.0` — chip `Artefato`
- Card `tape completo (dump)` — as MESMAS carteiras — `buy_frac ≈ 0.60` ·
  `net_to_gross ≈ 0.18` — chip `Real` — compraram antes do anúncio e VENDERAM
  logo depois: a censura amputava as vendas.
- Callout !: **O achado central.** O "sinal" que o modelo v1 aprendia era
  artefato da coleta — viés de corte de dados PARECE sinal e contamina todo o
  pipeline downstream.

## Slide 8 — Resultado 3: anomalia ≠ insider (A5, terminal + tiles)
- Título: **O tempo de carrego separa as espécies de anômalo**
- Terminal (`hold_time.py — output`): tabela das 3 populações — wash ring
  (Atlético): hold ~0h, phase_sep 0.01, PnL≈0, 200+ trades · insiders OpenAI:
  hold ~9h, phase_sep 1.0, poucos trades · apostador comum: hold ~35h.
- Stat tiles: `20` carteiras dia-zero no ring · `$1M` giradas por carteira com
  PnL ≈ 0 (farming de volume) · `0h` de carrego = wash.
- LEITURA: score não supervisionado diz O QUANTO destoa, não EM QUE DIREÇÃO.
  Correções: ranking POR mercado + filtro de churn nulo + eixo de direção
  (`insider_likeness` com sequenciamento).

## Slide 9 — Resultado final (A6, terminal + legenda)
- Título: **12 de 12 insiders no top 5% do mercado**
- Terminal (`placar.py — output`): tabela v1→v5 (recall @1/2/5% por iteração,
  AE vs IF vs suspect — copiar de `evolucao.md`).
- Card verde — **suspect_score = anomalia × direção**: 0.42 @1% · 0.67 @2% ·
  **1.00 @5%**; ranks dos 12: 1, 2, 5, 6, 7, 10, 11, 18, 21, 29, 33, 35 (de 878).
- Card dourado — **Post-hoc**: os suspeitos não documentados também concentram
  PnL positivo — o dinheiro confirma o comportamento.
- Card vermelho — **Atenção**: run final com 1 seed; validação em 1 único
  cluster rotulado; leads novos (Khamenei) sem confirmação externa.

## Slide 10 — Fechamento (A7, fundo escuro)
- Título: **O que este projeto ensina sobre ML aplicado**
- Stat rows (mono):
  - `0.75 → 1.00` — recall @5% do mercado, v3 → v5 (sequenciamento)
  - `+0.17` — ganho do eixo de DIREÇÃO sobre anomalia pura (@1%: 0.25→0.42)
  - `0.17` (salmão) — o melhor AE @5% na v5: a rede não acompanha
  - `$70M` — volume de wash trading removido do pool
- Caixa dourada — CONCLUSÃO: **as três maiores vitórias vieram de olhar os
  dados** (censura fabricando assinatura, wash trading, tempo de carrego) —
  não de tunar arquitetura. A rede neural fica como baseline honesto e
  geometricamente diagnosticado.
- PRÓXIMOS PASSOS (WIP): multi-seed final · investigar leads (cluster Khamenei,
  day-zero winners) · relatório.
