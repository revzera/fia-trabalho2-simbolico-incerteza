# Do Simbólico à Incerteza: previsão do abandono escolar no ensino médio

Trabalho Integrado de **Fundamentos de Inteligência Artificial** (UFAM / IComp, 2026/02), Prof. Edjard Mota.
Enunciado: "Trabalho Integrado: Do Simbólico à Incerteza", material da disciplina.

**Aluno:** Paulo Ricardo Lima de Souza (entrega individual) · **Turma:** CB01 · **Domínio:** P2 Educação

**Pergunta:** no início do ano letivo, dá para prever se uma escola pública de ensino médio terá **abandono alto**
(taxa de abandono > 5%) ao final do ano?

**Dados oficiais e reais** de 19.906 escolas públicas de ensino médio (INEP 2023–2024 + IBGE). Relatório: [relatorio/relatorio.pdf](relatorio/relatorio.pdf).

---

## Resultados (validação cruzada 5-fold, mesmos folds em todas as etapas)

| Etapa | Modelo | Acurácia | F1 (abandono alto) |
|---|---|---|---|
| — | Sempre "baixo" (referência) | 74,9% | 0 |
| — | Repetir o ano anterior (referência) | 78,6% | 0,589 |
| 1 | Árvore ID3 do zero (profundidade 4) | 80,7% | 0,572 |
| 2 | Regressão logística do zero (limiar 0,5) | 81,0% | 0,524 |
| 2 | Regressão logística do zero (limiar 0,25 = proporção da classe) | 77,7% | 0,622 |
| 4 | Naive Bayes categórico do zero | 79,3% | 0,573 |
| 4 | Naive Bayes + EM (K = 2) | 79,6% | 0,541 |
| 5 | Rede bayesiana (enumeração do zero) | 79,6% | 0,572 |
| 6 | Fuzzy: prioridade ≥ 50 | 79,9% | 0,590 |

Outros resultados:
- **Regressão linear** (alvo: taxa de abandono em %): R² = 0,32 (univariada), 0,39 (multivariada por gradiente descendente e Ridge).
- **Rede bayesiana:** 38 parâmetros, contra 63 da distribuição conjunta.
- **Fuzzy:** nas faixas de prioridade baixa, média e alta, a taxa real de abandono alto é 12%, 41% e 66%. Em F1 ele empata com "repetir o ano anterior"; o ganho dele é graduar a prioridade com regras legíveis. Com ruído de ±0,03, o corte rígido em 0,5 muda 23% das decisões perto da fronteira, e qualquer saída graduada (a própria probabilidade ou o fuzzy) evita isso.

Vários números ficaram abaixo do "gabarito esperado" do enunciado. O relatório explica por quê: são dados
reais por escola, e provavelmente falta neles a situação socioeconômica de cada aluno.

## Estrutura

| Arquivo | Conteúdo |
|---|---|
| `baixar_dados.py` | baixa os dados do INEP e do IBGE para `data/raw/` (~400 MB, fora do git) |
| `preparar_dados.py` | monta a base `data/processed/escolas_em_2024.csv` a partir dos dados baixados |
| `etapa1.ipynb` … `etapa6.ipynb` | um notebook por etapa, já executados |
| `utils.py` | carga da base, folds estratificados, métricas |
| `arvore.py` | LEARN-DECISION-TREE (ID3), entropia e ganho |
| `linear.py` | regressão linear (fechada e gradiente descendente, com L2) e logística |
| `naive_bayes.py` | MLE/MAP de Bernoulli e Naive Bayes categórico e gaussiano |
| `em.py` | EM para mistura de gaussianas e Naive Bayes com variável oculta |
| `rede.py` | rede bayesiana: CPTs, inferência por enumeração, d-separação |
| `fuzzy.py` | sistema Mamdani (scikit-fuzzy) e versão manual para conferência |
| `resultados/` | criado ao executar os notebooks: métricas (JSON) e probabilidades fora da amostra (CSV) |
| `figuras/` | figuras usadas no relatório |
| `relatorio/` | relatório em LaTeX (`relatorio.tex`) e PDF |

## Como reproduzir

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt       # Linux/macOS: .venv/bin/pip

# baixa os dados dos portais oficiais e monta a base
.venv/Scripts/python baixar_dados.py
.venv/Scripts/python preparar_dados.py

# executa os notebooks em ordem (a Etapa 6 usa as probabilidades salvas pelas Etapas 4 e 5)
for i in 1 2 3 4 5 6; do .venv/Scripts/jupyter nbconvert --to notebook --execute --inplace etapa$i.ipynb; done

# relatório (Tectonic ou qualquer distribuição LaTeX com XeLaTeX)
cd relatorio && tectonic relatorio.tex
```

A semente é fixa (`42`) em todas as etapas.

## Fontes (acesso em 04/12/2026)

- INEP: Indicadores Educacionais por escola, 2023 e 2024 (taxas de rendimento, TDI, AFD, ATU, HAD). <https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/indicadores-educacionais>
- INEP: Microdados do Censo Escolar 2024. <https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/censo-escolar>
- IBGE/SIDRA: tabela 5938 (PIB dos Municípios, 2023) e tabela 4709 (população, Censo 2022). <https://sidra.ibge.gov.br>
