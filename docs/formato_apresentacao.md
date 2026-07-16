# Formato de apresentação (extraído de apresentacao-modelo/)

Sistema de design + arquétipos de slide extraídos de
`Slides_Progresso_XGBoost_StatsBomb.pdf` (7 slides, 16:9). Serve de especificação
para todas as apresentações do projeto.

## 1. Identidade visual

**Paleta:**
| Papel | Cor | Uso |
|---|---|---|
| Verde-escuro (quase preto) | ≈ `#122018` | Fundo da capa e de slides de fechamento; faixas de destaque (callouts); janelas de "terminal" |
| Creme | ≈ `#F2EFE3` | Fundo dos slides de conteúdo |
| Mostarda/dourado | ≈ `#D9A521` | COR DE MARCA: barra vertical na borda esquerda de TODO slide, eyebrows, números grandes, linhas divisórias, caixa de conclusão |
| Branco | `#FFFFFF` | Cards sobre o fundo creme (sombra suave, cantos arredondados) |
| Terracota | ≈ `#C0532F` | Alertas, status negativo ("Instável"), rótulos "A SEGUIR (WIP)" |
| Verde-badge | escuro | Chips de status positivos ("FEITO", "Estável") — texto branco |

**Tipografia (3 famílias):**
- **Serifada display** (estilo Playfair/Lora bold): título da capa e números grandes
  ("01", "626", "8.5%") — sempre em dourado ou creme.
- **Sans-serif** (estilo Inter/Lato): títulos de conteúdo (peso 600, cor quase-preta),
  corpo de texto (cinza-escuro), legendas.
- **Monoespaçada**: nomes de modelos (`A_xgb`), métricas (`0.7191 ± 0.0516`),
  código, deltas, conteúdo de terminal e tag-chips.

**Elementos recorrentes:**
- Barra mostarda vertical (~10px) colada na borda esquerda de todos os slides;
  faixa fina verde-escura no rodapé dos slides claros.
- Círculos decorativos em dois tons de verde no canto (capa: topo-direito;
  fechamento: rodapé-direito).
- **Eyebrow**: micro-rótulo em caixa alta dourada no topo-esquerdo, formato
  `SEÇÃO · SUBSEÇÃO` (ex.: "ETAPA 8 · IMPLEMENTADA", "RESULTADOS · AUC (CV 5-FOLD)").
- **Callout escuro**: faixa horizontal verde-escura de largura total com ícone
  circular dourado + rótulo bold dourado ("Pergunta-chave.", "Consolidação:",
  "Isolamento garantido.") + texto branco; números/código em mono dourado inline.
- **Chips**: status (FEITO/Estável/Instável) e tags técnicas em mono
  (`Ball Recovery`, `From Counter`) em caixinhas cinza-claro.
- **Terminal fake**: janela escura com 3 bolinhas (vermelho/amarelo/verde),
  nome do arquivo na barra de título (`resumo_descritivo.py — output`),
  tabela mono dentro.
- **Stat tiles**: cards brancos com número grande serifado dourado à esquerda +
  comparação bold + nota itálica ("626 | vs 1773 cadeias | StatsBomb é mais seletiva").

## 2. Arquétipos de slide

**A1 — Capa** (fundo escuro): eyebrow dourado > título serifado gigante (2 linhas,
creme) > subtítulo itálico serifado > linha divisória dourada curta > linha do
grupo > rodapé com disciplina/universidade/período. Círculos decorativos.

**A2 — Visão geral com cards numerados** (claro): 2 cards brancos lado a lado,
cada um com número serifado dourado ("01"), chip de status, ícone à direita,
eyebrow ("ETAPA n"), título bold, corpo curto. Abaixo: callout escuro de
consolidação (Σ). Última linha: "A SEGUIR (WIP):" em terracota + texto cinza.

**A3 — Comparação A/B** (claro): título + parágrafo-lead; 2 cards brancos com
nome mono grande, subtítulo dourado, linha bold + nota itálica, métrica mono
grande + chip de status (verde/vermelho); callout escuro "Pergunta-chave." com
números mono inline.

**A4 — Comparação de conceitos** (claro): 2 cards com ícone em círculo cinza,
eyebrow dourado, título bold, corpo, fileira de tag-chips mono; callout escuro
de garantia/definição ("✓ Isolamento garantido.").

**A5 — Terminal + stat tiles** (claro): terminal fake à esquerda (~60%) com
tabela de estatísticas; 3 stat tiles empilhados à direita; abaixo, caixa
cinza-clara "LEITURA" com eyebrow dourado e parágrafo interpretativo.

**A6 — Terminal + legenda** (claro): terminal grande à esquerda com tabela
consolidada; 3 cards à direita, cada um com bolinha colorida (verde/dourado/
vermelho) + rótulo bold + corpo curto (o vermelho reservado a ressalva/cautela).

**A7 — Fechamento/leitura** (fundo escuro): título branco; à esquerda, pilha de
4 linhas-stat (número mono grande dourado — negativo em salmão — + rótulo bold +
sub em mono); à direita, caixa DOURADA "CONCLUSÃO PARCIAL" com corpo escuro e
ênfases em terracota; rodapé "PRÓXIMOS PASSOS (WIP):" dourado + texto branco.

## 3. Regras de conteúdo (estilo da narrativa)

- Todo slide tem eyebrow contextualizando a seção; título como PERGUNTA quando
  o slide investiga algo ("O prior físico agrega valor?").
- Números sempre protagonistas: grandes, mono ou serifados, nunca no meio do texto.
- Comparações SEMPRE em pares de cards (A vs B), com chip de veredito.
- Cada slide de resultado fecha com interpretação assistida: callout
  "Pergunta-chave"/"LEITURA"/"CONCLUSÃO PARCIAL" — o slide entrega a leitura, não
  só os dados.
- Ressalvas têm cor própria (terracota) e nunca são omitidas ("Atenção: B_xgb_sb
  — gap grande indica sobreajuste").
- Fecho com próximos passos explícitos (WIP).
