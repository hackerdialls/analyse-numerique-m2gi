"""
Spline Quadratique C1 — version NumPy
Importe Position et EvaluerSpline depuis spline_pur.py.
M2 Génie Informatique 2025-2026 | Analyse Numérique et Applications
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

# ── Import depuis le module pur (sans bibliothèque) ──────
from spline_pur import Position, EvaluerSpline


def SplineQuadratique_numpy(x, y, z0=0.0):
    """
    Même algorithme que SplineQuadratique() dans spline_pur.py
    mais les listes Python sont remplacées par des np.array / np.zeros.

    Entrées : x[0..n], y[0..n]  (liste ou array)
              z0  — condition libre
    Sorties : z[0..n], h[0..n-1]  (np.array)
    """
    x = np.array(x, dtype=float)   # liste → np.array
    y = np.array(y, dtype=float)
    n = len(x) - 1

    h = np.zeros(n)       # np.zeros au lieu de [0.0]*n
    z = np.zeros(n + 1)   # np.zeros au lieu de [0.0]*(n+1)
    z[0] = z0

    for i in range(n):
        h[i]   = x[i + 1] - x[i]
        z[i+1] = 2 * (y[i+1] - y[i]) / h[i] - z[i]

    return z, h


def TracerSpline_numpy(x, y, z, h, nb_points=500):
    """
    Tracé du spline par morceaux — NumPy + Matplotlib.
    Utilise np.linspace pour discrétiser chaque morceau.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(h)

    plt.figure(figsize=(10, 5))

    for i in range(n):
        x_seg = np.linspace(x[i], x[i+1], nb_points // n)
        dx    = x_seg - x[i]
        a     = 0.5 * (z[i+1] - z[i]) / h[i]
        y_seg = a * dx**2 + z[i] * dx + y[i]
        plt.plot(x_seg, y_seg, linewidth=2.5, label=f"$S_{i}(x)$")

    plt.scatter(x, y, color='red', zorder=5, s=70,
                edgecolors='white', linewidths=1.2, label='Nœuds')
    for xi in x[1:-1]:
        plt.axvline(xi, color='gray', linestyle='--', linewidth=0.7, alpha=0.5)

    plt.title('Spline Quadratique C¹ — NumPy', fontsize=14)
    plt.xlabel('x'); plt.ylabel('S(x)')
    plt.legend(fontsize=8); plt.grid(True, linestyle=':', alpha=0.4)
    plt.tight_layout()
    plt.savefig('spline_numpy.png', dpi=150)
    print("Figure sauvegardée : spline_numpy.png")
    plt.show()


# ──────────────────────────────────────────────────────────
#  Test autonome
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":

    x  = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    y  = [0.0, 0.8, 0.9, 0.1, -0.8, -1.0]
    z0 = 0.0

    # Construction NumPy
    z, h = SplineQuadratique_numpy(x, y, z0)

    print("── Tableaux NumPy ──")
    print(f"z = {z}")
    print(f"h = {h}")

    # Position + Évaluation — fonctions importées de spline_pur
    x_arr = list(x)
    print("\n── Position + Évaluation (spline_pur.Position / EvaluerSpline) ──")
    for X in [0.5, 1.5, 2.5, 3.5, 4.5]:
        i = Position(x_arr, X)
        s = EvaluerSpline(x_arr, y, z.tolist(), h.tolist(), X)
        print(f"  X={X}  →  position={i}  →  S({X})={s:.6f}")

    # Tracé
    TracerSpline_numpy(x, y, z, h)
