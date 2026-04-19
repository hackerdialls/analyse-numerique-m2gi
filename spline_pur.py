"""
Spline Quadratique C1 — Python pur (aucune bibliothèque)
M2 Génie Informatique 2025-2026 | Analyse Numérique et Applications
"""


def SplineQuadratique(x, y, z0=0.0):
    """
    Construction de la spline quadratique C1.

    Algorithme (cours) :
        Pour i = 0 à n-1 :
            h[i]   = x[i+1] - x[i]
            z[i+1] = 2*(y[i+1]-y[i]) / h[i] - z[i]

    Entrées : x[0..n], y[0..n]  (listes Python)
              z0  — condition libre (dérivée en x0)
    Sorties : z[0..n], h[0..n-1]  (listes Python)
    """
    n = len(x) - 1
    h = [0.0] * n
    z = [0.0] * (n + 1)
    z[0] = z0

    for i in range(n):
        h[i]   = x[i + 1] - x[i]
        z[i+1] = 2 * (y[i+1] - y[i]) / h[i] - z[i]

    return z, h


def Position(x, X):
    """
    Trouve i tel que x[i] <= X < x[i+1].

    Algorithme (cours) — boucle while :
        i = 0
        tant que i < n-1 et X > x[i+1] : i += 1

    Entrées : x[0..n]  (liste), X  (float)
    Sortie  : i  (entier)
    """
    n = len(x) - 1

    if X < x[0] or X > x[n]:
        raise ValueError(f"X = {X} hors de [{x[0]}, {x[n]}]")

    i = 0
    while i < n - 1 and X > x[i + 1]:
        i += 1

    return i


def EvaluerSpline(x, y, z, h, X):
    """
    Évalue S(X) sur la spline.

    Formule (cours) :
        i  = Position(x, X)
        dx = X - x[i]
        S  = (z[i+1]-z[i]) / (2*h[i]) * dx² + z[i]*dx + y[i]

    Entrées : x, y, z, h  (listes Python), X  (float)
    Sortie  : S(X)  (float)
    """
    i  = Position(x, X)
    dx = X - x[i]
    return 0.5 * (z[i+1] - z[i]) / h[i] * dx**2 + z[i] * dx + y[i]


# ──────────────────────────────────────────────────────────
#  Test autonome
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":

    x  = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    y  = [0.0, 0.8, 0.9, 0.1, -0.8, -1.0]
    z0 = 0.0

    z, h = SplineQuadratique(x, y, z0)
    n    = len(x) - 1

    print("── Coefficients (Python pur) ──")
    print(f"{'i':>2}  {'h[i]':>6}  {'z[i]':>8}  {'z[i+1]':>8}  {'a[i]':>10}")
    print("-" * 44)
    for i in range(n):
        a = 0.5 * (z[i+1] - z[i]) / h[i]
        print(f"{i:>2}  {h[i]:>6.3f}  {z[i]:>8.4f}  {z[i+1]:>8.4f}  {a:>10.6f}")

    print("\n── Position + Évaluation ──")
    for X in [0.5, 1.5, 2.5, 3.5, 4.5]:
        i = Position(x, X)
        s = EvaluerSpline(x, y, z, h, X)
        print(f"  X={X}  →  position={i}  →  S({X})={s:.6f}")

    print("\n── Vérification aux nœuds ──")
    for j in range(len(x)):
        T = x[j] if x[j] < x[-1] else x[j] - 1e-12
        s = EvaluerSpline(x, y, z, h, T)
        print(f"  S({x[j]:.1f}) = {s:.8f}   err = {abs(s - y[j]):.2e}")
