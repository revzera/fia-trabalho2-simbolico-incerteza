"""Sistema de inferência fuzzy (Mamdani) com scikit-fuzzy: prioridade de intervenção na escola.

Entradas (probabilidades calculadas fora da amostra):
    risco_rede : P(abandono alto | evidências) pela rede bayesiana (Etapa 5)
    risco_em   : P(abandono alto | atributos) pelo Naive Bayes com EM (Etapa 4)
Saída:
    prioridade : 0–100 (baixa, média, alta)

Funções de pertinência triangulares. Os cortes usam dois marcos do problema:
a taxa nacional de abandono alto (~0,25) e o limiar de decisão rígida (0,5).
"""
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

UNIV_P = np.round(np.arange(0, 1.001, 0.01), 2)
UNIV_PRIO = np.arange(0, 101, 1)

MF_RISCO = {"baixo": [0.0, 0.0, 0.35], "medio": [0.15, 0.40, 0.65], "alto": [0.45, 1.0, 1.0]}
MF_PRIO = {"baixa": [0, 0, 50], "media": [20, 50, 80], "alta": [50, 100, 100]}

REGRAS_TEXTO = [
    "R1: SE risco_rede é alto E risco_em NÃO é baixo ENTÃO prioridade é alta",
    "R2: SE risco_rede é médio E risco_em é alto ENTÃO prioridade é alta",
    "R3: SE risco_rede é médio E risco_em é médio ENTÃO prioridade é média",
    "R4: SE (risco_rede é alto E risco_em é baixo) OU (risco_rede é baixo E risco_em é alto) ENTÃO prioridade é média",
    "R5: SE (risco_rede é baixo E risco_em NÃO é alto) OU (risco_rede é médio E risco_em é baixo) ENTÃO prioridade é baixa",
]


def construir():
    rede = ctrl.Antecedent(UNIV_P, "risco_rede")
    em = ctrl.Antecedent(UNIV_P, "risco_em")
    prio = ctrl.Consequent(UNIV_PRIO, "prioridade", defuzzify_method="centroid")
    for var in (rede, em):
        for nome, pts in MF_RISCO.items():
            var[nome] = fuzz.trimf(var.universe, pts)
    for nome, pts in MF_PRIO.items():
        prio[nome] = fuzz.trimf(prio.universe, pts)

    regras = [
        ctrl.Rule(rede["alto"] & ~em["baixo"], prio["alta"], label="R1"),
        ctrl.Rule(rede["medio"] & em["alto"], prio["alta"], label="R2"),
        ctrl.Rule(rede["medio"] & em["medio"], prio["media"], label="R3"),
        ctrl.Rule((rede["alto"] & em["baixo"]) | (rede["baixo"] & em["alto"]), prio["media"], label="R4"),
        ctrl.Rule((rede["baixo"] & ~em["alto"]) | (rede["medio"] & em["baixo"]), prio["baixa"], label="R5"),
    ]
    return ctrl.ControlSystem(regras), (rede, em, prio)


class Prioridade:
    """Avalia o sistema com cache (entradas arredondadas a 0,01, a resolução do universo)."""

    def __init__(self):
        self.sistema, self.variaveis = construir()
        self.sim = ctrl.ControlSystemSimulation(self.sistema)
        self.cache = {}

    def __call__(self, p_rede: float, p_em: float) -> float:
        chave = (round(float(p_rede), 2), round(float(p_em), 2))
        if chave not in self.cache:
            self.sim.input["risco_rede"], self.sim.input["risco_em"] = chave
            self.sim.compute()
            self.cache[chave] = float(self.sim.output["prioridade"])
        return self.cache[chave]

    def varios(self, p_rede, p_em) -> np.ndarray:
        return np.array([self(a, b) for a, b in zip(p_rede, p_em)])


def mamdani_manual(p_rede: float, p_em: float, detalhado: bool = False):
    """Mesmo sistema feito à mão (min para E, max para OU, 1-μ para NÃO, corte por min, agregação por max,
    centroide), para conferir o scikit-fuzzy e mostrar cada passo no relatório."""
    mu = lambda pts, x: float(fuzz.interp_membership(UNIV_P, fuzz.trimf(UNIV_P, pts), x))
    r = {k: mu(v, p_rede) for k, v in MF_RISCO.items()}
    e = {k: mu(v, p_em) for k, v in MF_RISCO.items()}
    forca = {
        "R1": min(r["alto"], 1 - e["baixo"]),
        "R2": min(r["medio"], e["alto"]),
        "R3": min(r["medio"], e["medio"]),
        "R4": max(min(r["alto"], e["baixo"]), min(r["baixo"], e["alto"])),
        "R5": max(min(r["baixo"], 1 - e["alto"]), min(r["medio"], e["baixo"])),
    }
    saida = {"R1": "alta", "R2": "alta", "R3": "media", "R4": "media", "R5": "baixa"}
    agregado = np.zeros_like(UNIV_PRIO, dtype=float)
    for regra, f in forca.items():
        agregado = np.maximum(agregado, np.minimum(f, fuzz.trimf(UNIV_PRIO, MF_PRIO[saida[regra]])))
    centroide = float(np.sum(UNIV_PRIO * agregado) / np.sum(agregado)) if agregado.sum() else 50.0
    if detalhado:
        return {"pert_rede": r, "pert_em": e, "forca": forca, "agregado": agregado, "prioridade": centroide}
    return centroide
