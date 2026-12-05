"""Funções comuns a todas as etapas: carregar a base, dividir em folds e medir desempenho."""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
RAIZ = Path(__file__).resolve().parent
BASE = RAIZ / "data" / "processed" / "escolas_em_2024.csv"
FIGURAS = RAIZ / "figuras"
RESULTADOS = RAIZ / "resultados"
RESULTADOS.mkdir(exist_ok=True)

ALVO = "abandono_alto"          # 1 = taxa de abandono no EM em 2024 acima de 5%
ATRIBUTOS_CAT = ["abandono_ant", "distorcao_cat", "noturno_cat", "integral", "eja", "regiao"]
ATRIBUTOS_NUM = ["abandono_2023", "distorcao", "pct_noturno", "pct_integral", "horas_aula",
                 "alunos_turma", "formacao_adequada", "pib_per_capita", "matriculas_em"]


def carregar() -> pd.DataFrame:
    np.random.seed(SEED)
    return pd.read_csv(BASE)


def folds_estratificados(y, k: int = 5, seed: int = SEED):
    """Divide os índices em k folds mantendo a proporção de cada classe (como StratifiedKFold)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for classe in np.unique(y):
        idx = np.flatnonzero(y == classe)
        rng.shuffle(idx)
        for i, parte in enumerate(np.array_split(idx, k)):
            folds[i].extend(parte.tolist())
    todos = np.arange(len(y))
    for i in range(k):
        teste = np.array(sorted(folds[i]))
        treino = np.setdiff1d(todos, teste)
        yield treino, teste


def metricas(y_true, y_pred) -> dict:
    """Acurácia + precisão, recall e F1 da classe positiva (abandono alto)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    vp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    prec = vp / (vp + fp) if vp + fp else 0.0
    rec = vp / (vp + fn) if vp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"acuracia": float(np.mean(y_true == y_pred)), "precisao": float(prec),
            "recall": float(rec), "f1": float(f1)}


def validacao_cruzada(treinar_prever, X, y, k: int = 5) -> pd.DataFrame:
    """treinar_prever(X_tr, y_tr, X_te) -> y_pred. Devolve uma linha de métricas por fold."""
    linhas = []
    for treino, teste in folds_estratificados(y, k):
        pred = treinar_prever(X.iloc[treino] if hasattr(X, "iloc") else X[treino],
                              y[treino],
                              X.iloc[teste] if hasattr(X, "iloc") else X[teste])
        linhas.append(metricas(y[teste], pred))
    return pd.DataFrame(linhas)


def resumo_cv(df: pd.DataFrame) -> str:
    return "  ".join(f"{c}={df[c].mean():.3f}±{df[c].std():.3f}" for c in df.columns)


def salvar_figura(fig, nome: str) -> None:
    FIGURAS.mkdir(exist_ok=True)
    fig.savefig(FIGURAS / nome, dpi=150, bbox_inches="tight")
