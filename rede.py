"""Rede bayesiana discreta do zero: CPTs por contagem, inferência por enumeração e d-separação.

Inferência: ENUMERATION-ASK de Russell & Norvig (cap. 13):
    P(X | e) = α Σ_y P(X, e, y), com P(x1..xn) = Π_i P(x_i | pais(X_i)).
d-separação: critério do grafo ancestral moralizado (Lauritzen):
    X ⟂ Y | Z  sse X e Y ficam desconectados no grafo não-direcionado obtido ao
    (1) manter só X ∪ Y ∪ Z e seus ancestrais, (2) "casar" os pais de cada nó,
    (3) tirar a direção das arestas e (4) remover os nós de Z.
"""
from itertools import product

import numpy as np
import pandas as pd


class RedeBayesiana:
    def __init__(self, pais: dict[str, list[str]], valores: dict[str, list]):
        self.pais = pais
        self.valores = valores
        self.ordem = self._ordem_topologica()
        self.cpt: dict[str, dict] = {}

    # ---------------- estrutura ----------------------------------------------------
    def _ordem_topologica(self):
        ordem, visitados = [], set()

        def visita(n):
            if n in visitados:
                return
            for p in self.pais[n]:
                visita(p)
            visitados.add(n)
            ordem.append(n)

        for n in self.pais:
            visita(n)
        return ordem

    def arestas(self):
        return [(p, n) for n in self.ordem for p in self.pais[n]]

    def n_parametros(self) -> int:
        """Parâmetros livres: para cada nó, (|valores|-1) × Π |valores dos pais|."""
        tot = 0
        for n in self.ordem:
            linhas = int(np.prod([len(self.valores[p]) for p in self.pais[n]])) if self.pais[n] else 1
            tot += (len(self.valores[n]) - 1) * linhas
        return tot

    def n_parametros_conjunta(self) -> int:
        return int(np.prod([len(v) for v in self.valores.values()])) - 1

    # ---------------- aprendizado das CPTs -----------------------------------------
    def fit(self, df: pd.DataFrame, alpha: float = 1.0):
        """P(X = x | pais = u) = (contagem(x, u) + α) / (contagem(u) + α·|X|)   (Laplace)."""
        for n in self.ordem:
            ps = self.pais[n]
            tabela = {}
            combos = product(*[self.valores[p] for p in ps]) if ps else [()]
            for u in combos:
                m = np.ones(len(df), dtype=bool)
                for p, v in zip(ps, u):
                    m &= (df[p] == v).to_numpy()
                cont = df.loc[m, n].value_counts()
                tot = m.sum() + alpha * len(self.valores[n])
                tabela[u] = {x: (cont.get(x, 0) + alpha) / tot for x in self.valores[n]}
            self.cpt[n] = tabela
        return self

    def p(self, no, valor, atribuicao) -> float:
        u = tuple(atribuicao[p] for p in self.pais[no])
        return self.cpt[no][u][valor]

    def cpt_df(self, no) -> pd.DataFrame:
        linhas = [{**dict(zip(self.pais[no], u)), **{f"P({no}={x})": pr for x, pr in dist.items()}}
                  for u, dist in self.cpt[no].items()]
        return pd.DataFrame(linhas)

    # ---------------- inferência por enumeração ------------------------------------
    def _enumerar_tudo(self, variaveis, e):
        if not variaveis:
            return 1.0
        Y, resto = variaveis[0], variaveis[1:]
        if Y in e:
            return self.p(Y, e[Y], e) * self._enumerar_tudo(resto, e)
        return sum(self.p(Y, y, e) * self._enumerar_tudo(resto, {**e, Y: y}) for y in self.valores[Y])

    def consulta(self, X: str, evidencia: dict) -> dict:
        """ENUMERATION-ASK(X, e): distribuição de X dada a evidência."""
        q = {x: self._enumerar_tudo(self.ordem, {**evidencia, X: x}) for x in self.valores[X]}
        alfa = 1.0 / sum(q.values())
        return {x: v * alfa for x, v in q.items()}

    def conjunta(self, atribuicao: dict) -> float:
        return float(np.prod([self.p(n, atribuicao[n], atribuicao) for n in self.ordem]))

    # ---------------- d-separação --------------------------------------------------
    def ancestrais(self, nos):
        out, pilha = set(), list(nos)
        while pilha:
            n = pilha.pop()
            if n not in out:
                out.add(n)
                pilha.extend(self.pais[n])
        return out

    def d_separados(self, X: set, Y: set, Z: set) -> bool:
        X, Y, Z = set(X), set(Y), set(Z)
        anc = self.ancestrais(X | Y | Z)
        viz = {n: set() for n in anc}
        for n in anc:                                      # arestas pai-filho, sem direção
            for p in self.pais[n]:
                viz[n].add(p); viz[p].add(n)
            for a in self.pais[n]:                         # moralização: casar os pais
                for b in self.pais[n]:
                    if a != b:
                        viz[a].add(b)
        visitados, pilha = set(), [x for x in X]
        while pilha:                                       # busca sem passar por Z
            n = pilha.pop()
            if n in visitados or n in Z:
                continue
            if n in Y:
                return False
            visitados.add(n)
            pilha.extend(viz[n] - visitados)
        return True

    # ---------------- ponte para o pgmpy -------------------------------------------
    def para_pgmpy(self):
        from pgmpy.factors.discrete import TabularCPD
        from pgmpy.models import DiscreteBayesianNetwork
        modelo = DiscreteBayesianNetwork(self.arestas())
        for n in self.ordem:
            ps = self.pais[n]
            combos = list(product(*[self.valores[p] for p in ps])) if ps else [()]
            valores = [[self.cpt[n][u][x] for u in combos] for x in self.valores[n]]
            modelo.add_cpds(TabularCPD(n, len(self.valores[n]), valores, evidence=ps or None,
                                       evidence_card=[len(self.valores[p]) for p in ps] or None,
                                       state_names={n: self.valores[n], **{p: self.valores[p] for p in ps}}))
        modelo.check_model()
        return modelo
