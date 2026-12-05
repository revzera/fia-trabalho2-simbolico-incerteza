"""MLE/MAP de Bernoulli e Naive Bayes (categórico e gaussiano) implementados do zero."""
import numpy as np
import pandas as pd


# ---------- estimadores de um parâmetro de Bernoulli ---------------------------------
def mle_bernoulli(x) -> float:
    """θ_MLE = k / n  (maximiza θ^k (1-θ)^(n-k))."""
    x = np.asarray(x)
    return float(x.sum() / len(x))


def map_bernoulli(x, a: float = 2.0, b: float = 2.0) -> float:
    """θ_MAP com prior Beta(a, b) = moda da posterior Beta(a+k, b+n-k) = (k + a - 1) / (n + a + b - 2)."""
    x = np.asarray(x)
    return float((x.sum() + a - 1) / (len(x) + a + b - 2))


# ---------- Naive Bayes categórico ----------------------------------------------------
class NaiveBayesCategorico:
    """P(c | x) ∝ P(c) Π_i P(x_i | c), com suavização de Laplace (alpha)."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y)
        self.classes = np.unique(y)
        self.atributos = list(X.columns)
        self.log_prior = {c: np.log(np.mean(y == c)) for c in self.classes}
        self.log_lik = {}                     # (atributo, classe) -> {valor: log P(valor | classe)}
        for a in self.atributos:
            valores = X[a].unique()
            for c in self.classes:
                col = X.loc[y == c, a]
                cont = col.value_counts()
                tot = len(col) + self.alpha * len(valores)
                self.log_lik[(a, c)] = {v: np.log((cont.get(v, 0) + self.alpha) / tot) for v in valores}
        return self

    def log_conjunta(self, X: pd.DataFrame) -> np.ndarray:
        """Matriz N × C com log P(c) + Σ log P(x_i | c)."""
        out = np.zeros((len(X), len(self.classes)))
        for j, c in enumerate(self.classes):
            out[:, j] = self.log_prior[c]
            for a in self.atributos:
                tab = self.log_lik[(a, c)]
                piso = np.log(1e-9)
                out[:, j] += X[a].map(lambda v: tab.get(v, piso)).to_numpy()
        return out

    def predict_proba(self, X):
        lj = self.log_conjunta(X)
        lj -= lj.max(axis=1, keepdims=True)
        p = np.exp(lj)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes[np.argmax(self.log_conjunta(X), axis=1)]


# ---------- Naive Bayes gaussiano (cada atributo ~ Normal dentro da classe) ------------
def log_normal_diag(X, mu, var):
    """log Π_i N(x_i; mu_i, var_i) — a suposição 'naive' = covariância diagonal."""
    return -0.5 * np.sum(np.log(2 * np.pi * var) + (X - mu) ** 2 / var, axis=1)


class NaiveBayesGaussiano:
    def fit(self, X, y):
        y = np.asarray(y)
        self.classes = np.unique(y)
        self.log_prior = np.log([np.mean(y == c) for c in self.classes])
        self.mu = np.array([X[y == c].mean(axis=0) for c in self.classes])
        self.var = np.array([X[y == c].var(axis=0) + 1e-6 for c in self.classes])
        return self

    def log_conjunta(self, X):
        return np.column_stack([self.log_prior[j] + log_normal_diag(X, self.mu[j], self.var[j])
                                for j in range(len(self.classes))])

    def predict_proba(self, X):
        lj = self.log_conjunta(X)
        lj -= lj.max(axis=1, keepdims=True)
        p = np.exp(lj)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes[np.argmax(self.log_conjunta(X), axis=1)]
