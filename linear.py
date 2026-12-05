"""Regressão linear (fórmula fechada e gradiente descendente, com L2) e regressão logística, do zero."""
import numpy as np


class Padronizador:
    """z = (x - média) / desvio, com média e desvio calculados só no treino."""

    def fit(self, X):
        self.media = X.mean(axis=0)
        self.dp = X.std(axis=0)
        self.dp[self.dp == 0] = 1.0
        return self

    def transform(self, X):
        return (X - self.media) / self.dp


def com_intercepto(X):
    return np.column_stack([np.ones(len(X)), X])


def r2(y, y_pred) -> float:
    return 1 - np.sum((y - y_pred) ** 2) / np.sum((y - np.mean(y)) ** 2)


# ---------- regressão linear univariada: fórmula fechada ----------------------------
def linear_simples(x, y):
    """w1 = cov(x, y) / var(x);  w0 = ȳ - w1·x̄   (mínimos quadrados)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    w1 = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    w0 = y.mean() - w1 * x.mean()
    return w0, w1


# ---------- regressão linear multivariada: gradiente descendente (+ L2) --------------
def linear_gd(X, y, alpha=0.1, num_iter=2000, lam=0.0, tol=1e-10):
    """Listing 2 do enunciado, vetorizado.  Perda = (1/2N)·Σ(y - Xw)² + (λ/2N)·Σ w_j² (sem w0).

    Retorna (w, historico_da_perda).  X deve estar padronizado (sem coluna de 1s).
    """
    Xb = com_intercepto(X)
    N, d = Xb.shape
    w = np.zeros(d)
    alpha = alpha / (1 + lam / N)                 # passo menor quando λ é grande: evita divergência
    hist = []
    for _ in range(num_iter):
        erro = y - Xb @ w                         # erro <- y[j] - <w, X[j]>
        grad = Xb.T @ erro / N                    # soma de erro * X[j], dividido por N
        reg = lam * np.r_[0.0, w[1:]] / N         # L2 não penaliza o intercepto
        w = w + alpha * (grad - reg)              # w <- w + alpha * grad
        perda = 0.5 * np.mean(erro ** 2) + 0.5 * lam * np.sum(w[1:] ** 2) / N
        if hist and abs(hist[-1] - perda) < tol:
            hist.append(perda)
            break
        hist.append(perda)
    return w, np.array(hist)


def prever_linear(w, X):
    return com_intercepto(X) @ w


# ---------- regressão logística ------------------------------------------------------
def sigmoide(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def logistica_gd(X, y, alpha=0.5, num_iter=3000, lam=0.0, tol=1e-10):
    """Maximiza a log-verossimilhança (= minimiza a entropia cruzada) por gradiente.

    grad = Xᵀ (y - σ(Xw)) / N   — a mesma forma da regressão linear, trocando Xw por σ(Xw).
    """
    Xb = com_intercepto(X)
    N, d = Xb.shape
    w = np.zeros(d)
    alpha = alpha / (1 + lam / N)
    hist = []
    for _ in range(num_iter):
        p = sigmoide(Xb @ w)
        grad = Xb.T @ (y - p) / N - lam * np.r_[0.0, w[1:]] / N
        w = w + alpha * grad
        eps = 1e-12
        perda = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
        if hist and abs(hist[-1] - perda) < tol:
            hist.append(perda)
            break
        hist.append(perda)
    return w, np.array(hist)


def prob_logistica(w, X):
    return sigmoide(com_intercepto(X) @ w)
