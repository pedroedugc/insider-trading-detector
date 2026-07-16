# Apresentação (10 min) — Detecção de insider trading na Polymarket

Roteiro para aula de redes neurais. ~10 slides, ~1 min cada; tempos indicados.
Fio condutor: *"construímos um autoencoder para achar insiders — e as três
descobertas mais importantes vieram de onde não esperávamos"*.

---

## 1. O problema (1 min)
- Mercados de predição (Polymarket): apostas em eventos reais — geopolítica,
  lançamentos de produto, decisões judiciais.
- Quem tem informação privilegiada pode lucrar antes do evento. Caso documentado:
  ~13 carteiras recém-criadas apostaram ~$309k no lançamento do navegador da
  OpenAI 40h antes do anúncio (funcionário demitido).
- Objetivo: detectar padrões de insider trading **sem rótulos** (ninguém publica
  uma lista de insiders) — detecção de anomalias não supervisionada.
- Base: metodologia de Ravagnani et al. (2024), adaptada.

## 2. Os dados (1,5 min)
- v1: APIs públicas da Polymarket — 8 mercados suspeitos, ~7,5k carteiras.
  **Limitação escondida**: a API corta em ~3.500 trades/mercado e por carteira.
- v2: dump público completo (HuggingFace) — **1,23 bilhão de registros**, era
  CLOB inteira (2022–2026). Extração via DuckDB (uma varredura, minutos).
- Dataset final: **34 mercados** = 13 geopolítica insider-prone + 7 originais
  + **14 controles** (cripto, esporte, Fed — onde insider é impossível) →
  53k pares carteira-mercado, históricos completos e sem censura.
- Por que controles: o modelo precisa aprender o "normal" fora de mercados suspeitos.

## 3. Representação: 19 features por carteira-mercado (1 min)
- Grupos: timing (entrada tardia, rajada), economia de entrada (preço, volume),
  convicção (compra e segura?), atividade, **sequenciamento** (tempo de carrego,
  separação compra→venda), resultado (PnL — fora do input!), cross-market
  (idade da conta, dedicação).
- Decisão metodológica: **PnL fica fora do input** — usar lucro para detectar
  seria circular ("ganhou → suspeito"); ele valida depois, post-hoc.

## 4. Modelos e validação (1,5 min)
- Autoencoder (MLP X→X): aprende a reconstruir a carteira típica; anomalia =
  erro de reconstrução. Grade: 2 profundidades × bottleneck 2–5.
- Baselines: PCA (reconstrução linear) e IsolationForest.
- Validação sem rótulos: o cluster da OpenAI definido por **regra comportamental**
  (12 carteiras) como conjunto de teste fraco → recall no top X% do ranking.
- Gotcha de pré-processamento p/ a aula: escala robusta SEM clip deixa uma
  feature de IQR minúsculo dominar o MSE — o AE vira detector univariado.
  Clip em ±5 IQRs.

## 5. Resultado 1 — o autoencoder PERDE para o baseline (1 min)
- IsolationForest: recall 0.75 | melhor AE: 0.42 (tunado extensivamente:
  ativação, solver, regularização, profundidade — o gap nunca fechou).
- Por quê: insiders são anomalias de **conjunção** (cada feature só levemente
  atípica; a combinação é rara). Árvores de isolamento capturam conjunções;
  erro de reconstrução privilegia coordenadas extremas isoladas.
- Lição para a aula: **sempre rode o baseline simples antes da rede neural** —
  e reporte quando ele ganhar.

## 6. Resultado 2 — dados censurados FABRICAM assinatura (1,5 min)
- **O achado central do projeto.** No tape truncado da API, os insiders pareciam
  buy-and-hold: compravam e nunca vendiam (buy_frac≈1, net_to_gross≈1).
- No tape completo, as MESMAS carteiras: buy_frac≈0.6, net_to_gross≈0.18 —
  **compraram antes do anúncio e venderam logo depois**. A censura tinha
  amputado as vendas.
- Consequência: o "sinal" que o modelo v1 aprendia era artefato da coleta.
  Qualquer pipeline de ML herda os vieses do corte dos dados — e eles podem
  PARECER sinal.

## 7. Resultado 3 — anomalia ≠ insider (1 min)
- Com 34 mercados, o topo global do ranking foi tomado por um **ring de wash
  trading**: 20 carteiras dia-zero girando ~$1M cada em 200+ trades pareados,
  PnL ≈ 0 (farming de volume). Anômalas — mas não insiders.
- Correções: (a) ranking **por mercado** ("quem destoa NESTE evento");
  (b) filtro de churn economicamente nulo; (c) eixo de **direção**:
  `insider_likeness`.
- Score não supervisionado diz O QUANTO destoa; não diz EM QUE DIREÇÃO.

## 8. A chave final: sequenciamento (tempo de carrego) (1 min)
- O que separa insider de wash trader: **hold time** e separação de fases.
  Wash: pares fecham em minutos (hold ~0). Insider: UM ciclo compra→evento→venda
  (hold mediano ~9h). Apostador comum: ~35h.
- `suspect_score` = anomalia (IsolationForest, rank por mercado) × likeness
  (assinatura de sequenciamento).

## 9. Resultado final (1 min)
- **Os 12 insiders documentados no top 5% do seu mercado (12/12); as posições
  #1 e #2 do ranking do mercado SÃO insiders documentados** (ranks 1, 2, 5, 6,
  7, 10, 11, 18, 21, 29, 33, 35 de 878 carteiras).
- Evolução do recall@top-5%-do-mercado: v3 0.75 → v4 0.75 → **v5 1.00**
  (mostrar tabela-placar das 5 iterações).
- Post-hoc: os suspeitos não documentados também concentram PnL positivo —
  o dinheiro confirma o comportamento.

## 10. Conclusões e limitações (0,5–1 min)
- O produto final nem usa a rede neural: IsolationForest + feature engineering
  informado pelo domínio venceu. O AE ficou como baseline honesto.
- Limitações: 1 único cluster rotulado como validação; run final com 1 seed;
  novos leads (cluster coordenado no mercado do Khamenei) sem confirmação externa.
- Mensagem de encerramento: *em ML aplicado, as maiores vitórias vieram de
  olhar os DADOS (censura, wash trading), não de tunar a arquitetura.*

---

## Figuras/tabelas sugeridas (pegar prontas)
1. Slide 2: diagrama do pipeline (CLAUDE.md / evolucao.md) + números do dataset.
2. Slide 5: tabela-placar v1 (AE vs IF vs PCA) — `docs/evolucao.md`.
3. Slide 6: barras before/after de buy_frac e net_to_gross dos 12 insiders
   (tape censurado vs completo) — os números estão na fase 7 da evolução.
4. Slide 7: scatter do ring do Atlético (volume × n_trades, PnL≈0).
5. Slide 8: medianas de hold_time das 3 populações (0h / 9h / 35h).
6. Slide 9: tabela-placar completa (5 iterações × 3 cortes) + ranks dos 12.
7. Notebook `analise_exploratoria_features.ipynb`: histogramas e PCA 2D, se
   sobrar espaço no slide 3.
