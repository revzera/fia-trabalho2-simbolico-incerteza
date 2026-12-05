"""LEARN-DECISION-TREE (ID3) implementada do zero, para atributos categóricos.

Segue o pseudocódigo do enunciado (Listing 1) e de Russell & Norvig, cap. 19:
  - folha quando as classes são uniformes ou acabam os atributos;
  - escolhe o atributo de maior ganho de informação;
  - um filho por valor do atributo.
Acrescenta profundidade máxima (poda prévia) e, para valores nunca vistos em um nó,
responde a classe majoritária daquele nó (como PLURALITY-VALUE no livro).
"""
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def entropia(y) -> float:
    """H(Y) = -sum p log2 p."""
    y = np.asarray(y)
    if len(y) == 0:
        return 0.0
    _, cont = np.unique(y, return_counts=True)
    p = cont / cont.sum()
    return float(-np.sum(p * np.log2(p)))


def ganho(X: pd.DataFrame, y, atributo: str) -> float:
    """Ganho(A) = H(pai) - sum_v |S_v|/|S| * H(S_v)."""
    y = np.asarray(y)
    h_filhos = 0.0
    for v in X[atributo].unique():
        mask = (X[atributo] == v).to_numpy()
        h_filhos += mask.mean() * entropia(y[mask])
    return entropia(y) - h_filhos


def tabela_ganhos(X: pd.DataFrame, y, atributos) -> pd.DataFrame:
    """Para o relatório: contagens por valor, entropias e ganho de cada atributo."""
    y = np.asarray(y)
    linhas = []
    for a in atributos:
        for v in sorted(X[a].unique()):
            m = (X[a] == v).to_numpy()
            linhas.append({"atributo": a, "valor": v, "n": int(m.sum()),
                           "positivos": int(y[m].sum()), "H": entropia(y[m])})
    det = pd.DataFrame(linhas)
    g = {a: ganho(X, y, a) for a in atributos}
    det["ganho_atributo"] = det["atributo"].map(g)
    return det


@dataclass
class No:
    atributo: str | None = None           # None => folha
    classe: int = 0                       # classe majoritária (resposta da folha)
    n: int = 0
    positivos: int = 0
    filhos: dict = field(default_factory=dict)

    @property
    def folha(self) -> bool:
        return self.atributo is None


def classe_majoritaria(y) -> int:
    return Counter(np.asarray(y).tolist()).most_common(1)[0][0]


def aprender(X: pd.DataFrame, y, atributos, prof_max: int | None = None, min_amostras: int = 1,
             _prof: int = 0, _pai=None) -> No:
    y = np.asarray(y)
    if len(y) == 0:                                   # exemplos vazios: classe do pai
        return No(classe=classe_majoritaria(_pai), n=0)
    no = No(classe=classe_majoritaria(y), n=len(y), positivos=int(y.sum()))
    if (len(np.unique(y)) == 1 or not atributos
            or (prof_max is not None and _prof >= prof_max) or len(y) < min_amostras):
        return no
    ganhos = {a: ganho(X, y, a) for a in atributos}
    melhor = max(ganhos, key=ganhos.get)
    if ganhos[melhor] <= 0:
        return no
    no.atributo = melhor
    resto = [a for a in atributos if a != melhor]
    for v in X[melhor].unique():
        m = (X[melhor] == v).to_numpy()
        no.filhos[v] = aprender(X[m], y[m], resto, prof_max, min_amostras, _prof + 1, y)
    return no


def prever_um(no: No, linha) -> int:
    while not no.folha:
        filho = no.filhos.get(linha[no.atributo])
        if filho is None:                             # valor não visto no treino
            return no.classe
        no = filho
    return no.classe


def prever(no: No, X: pd.DataFrame) -> np.ndarray:
    return np.array([prever_um(no, linha) for _, linha in X.iterrows()])


def profundidade(no: No) -> int:
    return 0 if no.folha else 1 + max(profundidade(f) for f in no.filhos.values())


def n_folhas(no: No) -> int:
    return 1 if no.folha else sum(n_folhas(f) for f in no.filhos.values())


def imprimir(no: No, prof_max: int = 99, _ind: str = "", _rotulo: str = "") -> str:
    """Desenho em texto da árvore (até prof_max níveis)."""
    nomes = {0: "baixo", 1: "ALTO"}
    info = f"[n={no.n}, alto={no.positivos / no.n:.0%}]" if no.n else "[n=0]"
    if no.folha or prof_max == 0:
        return f"{_ind}{_rotulo}-> {nomes[no.classe]} {info}\n"
    s = f"{_ind}{_rotulo}{no.atributo}? {info}\n"
    for v in sorted(no.filhos, key=str):
        s += imprimir(no.filhos[v], prof_max - 1, _ind + "    ", f"{v}: ")
    return s


def regras(no: No, _cond=()) -> list[tuple[tuple, int, int, int]]:
    """Lista de regras SE ... ENTÃO (condições, classe, n, positivos), uma por folha."""
    if no.folha:
        return [(_cond, no.classe, no.n, no.positivos)]
    out = []
    for v, f in no.filhos.items():
        out += regras(f, _cond + ((no.atributo, v),))
    return out
