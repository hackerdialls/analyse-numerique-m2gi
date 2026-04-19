"""
Méthodes itératives pour Ax = b
Jacobi · Gauss-Seidel · Relaxation (SOR)
M2 Génie Informatique 2025-2026 | Analyse Numérique et Applications
"""

import numpy as np
import time


# ══════════════════════════════════════════════════════════
#  SCHÉMAS
# ══════════════════════════════════════════════════════════

def schema_jacobi(A, b, x):
    """
    Schéma de Jacobi :
        x_new[i] = ( b[i] - Σ_{j≠i} A[i,j]*x[j] ) / A[i,i]

    Calcule x_{k+1} entièrement depuis x_k (pas de mise à jour immédiate).
    """
    n     = len(b)
    x_new = np.zeros(n)
    for i in range(n):
        s = sum(A[i][j] * x[j] for j in range(n) if j != i)
        x_new[i] = (b[i] - s) / A[i][i]
    return x_new


def schema_gauss_seidel(A, b, x):
    """
    Schéma de Gauss-Seidel :
        x_new[i] = ( b[i] - Σ_{j<i} A[i,j]*x_new[j]
                           - Σ_{j>i} A[i,j]*x[j]    ) / A[i,i]

    Utilise immédiatement les composantes déjà mises à jour (j < i).
    """
    n     = len(b)
    x_new = x.copy()
    for i in range(n):
        s1 = sum(A[i][j] * x_new[j] for j in range(i))
        s2 = sum(A[i][j] * x[j]     for j in range(i + 1, n))
        x_new[i] = (b[i] - s1 - s2) / A[i][i]
    return x_new


def schema_relaxation(A, b, x, omega):
    """
    Schéma de Relaxation (SOR) :
        x_gs     = Gauss-Seidel step
        x_new[i] = (1 - ω)*x[i] + ω*x_gs[i]

    ω = 1  →  Gauss-Seidel pur
    ω > 1  →  sur-relaxation
    ω < 1  →  sous-relaxation
    """
    n     = len(b)
    x_new = x.copy()
    for i in range(n):
        s1   = sum(A[i][j] * x_new[j] for j in range(i))
        s2   = sum(A[i][j] * x[j]     for j in range(i + 1, n))
        x_gs = (b[i] - s1 - s2) / A[i][i]
        x_new[i] = (1 - omega) * x[i] + omega * x_gs
    return x_new


# ══════════════════════════════════════════════════════════
#  ALGORITHME GÉNÉRAL (boucle while — cours)
# ══════════════════════════════════════════════════════════

def algorithme_general(A, b, x0, eps, it_max, schema="Jacobi", coeff=0.0):
    """
    Résout Ax = b par méthode itérative.

    Algorithme (cours) :
        x  ← x0,  nb ← 0
        tant que ||Ax - b|| > ε  ET  nb < it_max :
            x = Schema(A, b, x)
            nb += 1

    Paramètres :
        schema : "Jacobi" | "Gauss-Seidel" | "Relaxation"
        coeff  : ω = 1 + coeff  (uniquement pour Relaxation)

    Retourne un dict avec solution, résidus, nb_iterations, temps_ms.
    """
    A   = np.array(A, dtype=float)
    b   = np.array(b, dtype=float)
    x   = np.array(x0, dtype=float).copy()
    nb  = 0
    residuals = []
    omega     = 1.0 + coeff
    t0        = time.perf_counter()

    while True:
        res = np.linalg.norm(np.dot(A, x) - b)
        residuals.append(res)
        if res <= eps or nb >= it_max:
            break
        if   schema == "Jacobi":       x = schema_jacobi(A, b, x)
        elif schema == "Gauss-Seidel": x = schema_gauss_seidel(A, b, x)
        elif schema == "Relaxation":   x = schema_relaxation(A, b, x, omega)
        nb += 1

    t1 = time.perf_counter()
    return {
        "schema"        : schema,
        "omega"         : omega if schema == "Relaxation" else None,
        "solution"      : x,
        "residuals"     : residuals,
        "nb_iterations" : nb,
        "res_finale"    : residuals[-1] if residuals else None,
        "converge"      : (residuals[-1] <= eps) if residuals else False,
        "temps_ms"      : (t1 - t0) * 1000,
    }


def est_diagonale_dominante(A):
    """Retourne True si A est à diagonale strictement dominante."""
    A    = np.array(A, dtype=float)
    diag = np.abs(np.diag(A))
    off  = np.sum(np.abs(A), axis=1) - diag
    return bool(np.all(diag > off))


# ──────────────────────────────────────────────────────────
#  Test autonome
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":

    A = np.array([[ 4., -1.,  0.],
                  [-1.,  4., -1.],
                  [ 0., -1.,  4.]], dtype=float)
    b = np.array([3., 2., 3.], dtype=float)
    x0 = np.zeros(3)

    print(f"Diagonale dominante : {est_diagonale_dominante(A)}")
    print(f"Solution exacte     : {np.linalg.solve(A, b)}\n")

    for sch in ["Jacobi", "Gauss-Seidel", "Relaxation"]:
        coeff = 0.2 if sch == "Relaxation" else 0.0
        r = algorithme_general(A, b, x0, eps=1e-6, it_max=200, schema=sch, coeff=coeff)
        print(f"{sch:<16}  it={r['nb_iterations']:>4}  "
              f"résidu={r['res_finale']:.2e}  "
              f"temps={r['temps_ms']:.4f} ms  "
              f"convergé={r['converge']}")
        print(f"  solution = {r['solution']}")
