"""Algoritmo EM (Expectation-Maximization) do zero, seguindo o Listing 3 do enunciado.

mistura_gaussiana_em: K componentes gaussianas com covariância diagonal.
    Z ∈ {1..K} é a variável oculta (a que componente cada exemplo pertence).
    E-step: r[k, x] ∝ θ_k · P(x | k)              (responsabilidades)
    M-step: θ_k = N_k / N; μ_k e σ²_k = médias ponderadas por r[k, ·]

NaiveBayesEM: classificador em que, DENTRO de cada classe, os dados vêm de uma
    mistura de K "perfis" ocultos; cada perfil é um Naive Bayes gaussiano.
    P(x | c) = Σ_z P(z | c) Π_i N(x_i; μ_{c,z,i}, σ²_{c,z,i})
    A variável oculta Z permite dependência entre atributos dentro da classe,
    que o Naive Bayes puro proíbe.
"""
import numpy as np

from naive_bayes import log_normal_diag


def _logsumexp(M, axis):
    m = M.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(M - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def mistura_gaussiana_em(X, K=2, max_iter=200, tol=1e-6, seed=42, var_min=1e-3):
    """Retorna dict com theta (K,), mu (K,d), var (K,d), resp (N,K), loglik (lista por iteração)."""
    rng = np.random.default_rng(seed)
    N, d = X.shape
    # inicialização: K exemplos aleatórios como médias, variância global, pesos iguais
    mu = X[rng.choice(N, K, replace=False)].astype(float)
    var = np.tile(X.var(axis=0) + var_min, (K, 1))
    theta = np.full(K, 1.0 / K)
    loglik = []
    for _ in range(max_iter):
        # ---- E-step ---------------------------------------------------------------
        log_r = np.column_stack([np.log(theta[k]) + log_normal_diag(X, mu[k], var[k]) for k in range(K)])
        log_px = _logsumexp(log_r, axis=1)                  # log P(x) = log Σ_k θ_k P(x|k)
        r = np.exp(log_r - log_px[:, None])                  # normalizar r[:, x]
        loglik.append(float(log_px.sum()))
        # ---- M-step ---------------------------------------------------------------
        Nk = r.sum(axis=0) + 1e-12
        theta = Nk / N
        mu = (r.T @ X) / Nk[:, None]
        var = (r.T @ X ** 2) / Nk[:, None] - mu ** 2 + var_min
        if len(loglik) > 1 and abs(loglik[-1] - loglik[-2]) < tol * abs(loglik[-2]):
            break
    # log-verossimilhança final com os parâmetros atualizados
    log_r = np.column_stack([np.log(theta[k]) + log_normal_diag(X, mu[k], var[k]) for k in range(K)])
    return {"theta": theta, "mu": mu, "var": var, "resp": np.exp(log_r - _logsumexp(log_r, 1)[:, None]),
            "loglik": loglik}


def log_densidade_mistura(X, modelo):
    log_r = np.column_stack([np.log(modelo["theta"][k]) + log_normal_diag(X, modelo["mu"][k], modelo["var"][k])
                             for k in range(len(modelo["theta"]))])
    return _logsumexp(log_r, axis=1)


class NaiveBayesEM:
    """Naive Bayes com variável oculta Z (K perfis por classe), treinado por EM."""

    def __init__(self, K=2, max_iter=200, seed=42):
        self.K, self.max_iter, self.seed = K, max_iter, seed

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes = np.unique(y)
        self.log_prior = np.log([np.mean(y == c) for c in self.classes])
        self.modelos = [mistura_gaussiana_em(X[y == c], self.K, self.max_iter, seed=self.seed)
                        for c in self.classes]
        return self

    def log_conjunta(self, X):
        return np.column_stack([self.log_prior[j] + log_densidade_mistura(X, m)
                                for j, m in enumerate(self.modelos)])

    def predict_proba(self, X):
        lj = self.log_conjunta(X)
        lj -= lj.max(axis=1, keepdims=True)
        p = np.exp(lj)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes[np.argmax(self.log_conjunta(X), axis=1)]
