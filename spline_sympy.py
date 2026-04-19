"""
Spline Quadratique C1 — version SymPy (valeurs exactes)
Importe Position depuis spline_pur.py.
M2 Génie Informatique 2025-2026 | Analyse Numérique et Applications
"""

import sympy as sp

# ── Import depuis le module pur (sans bibliothèque) ──────
from spline_pur import Position


def SplineQuadratique_sympy(x, y, z0=0):
    """
    Même algorithme que SplineQuadratique() dans spline_pur.py
    mais chaque valeur est convertie en sp.Rational
    → coefficients exacts (fractions rationnelles).

    Entrées : x[0..n], y[0..n]  (liste de float)
              z0  — condition libre
    Sorties : z[0..n], h[0..n-1]  (listes de sp.Rational)
              x_s, y_s            (listes de sp.Rational)
    """
    n   = len(x) - 1
    x_s = [sp.Rational(v).limit_denominator(10000) for v in x]
    y_s = [sp.Rational(v).limit_denominator(10000) for v in y]

    h   = [sp.Integer(0)] * n
    z   = [sp.Integer(0)] * (n + 1)
    z[0] = sp.Rational(z0).limit_denominator(10000)

    for i in range(n):
        h[i]   = x_s[i + 1] - x_s[i]
        z[i+1] = 2 * (y_s[i+1] - y_s[i]) / h[i] - z[i]

    return z, h, x_s, y_s


def ExpressionsSymboliques(x_s, y_s, z, h):
    """
    Génère les expressions SymPy exactes de chaque morceau S_i(x).

    Formule :
        a_i  = (z[i+1] - z[i]) / (2*h[i])
        S_i(x) = a_i*(x-x_i)² + z_i*(x-x_i) + y_i

    Sortie : liste de n expressions sp.Expr
    """
    t     = sp.Symbol('x')
    n     = len(h)
    exprs = []
    for i in range(n):
        a    = sp.Rational(1, 2) * (z[i+1] - z[i]) / h[i]
        expr = sp.expand(a * (t - x_s[i])**2 + z[i] * (t - x_s[i]) + y_s[i])
        exprs.append(expr)
    return exprs


def EvaluerSpline_sympy(x_s, y_s, z, h, X):
    """
    Évalue S(X) de façon exacte (résultat : fraction sp.Rational).
    Réutilise Position() importée de spline_pur.

    Entrées : x_s, y_s, z, h  (listes sp.Rational)
              X  (float ou sp.Rational)
    Sortie  : valeur exacte (sp.Rational)
    """
    X_s = sp.Rational(X).limit_denominator(10000)
    # Position réutilise la logique pure (convertit x_s en float)
    x_float = [float(v) for v in x_s]
    i  = Position(x_float, float(X_s))
    dx = X_s - x_s[i]
    a  = sp.Rational(1, 2) * (z[i+1] - z[i]) / h[i]
    return sp.expand(a * dx**2 + z[i] * dx + y_s[i])


def AfficherCoefficients(x_s, y_s, z, h):
    """Affiche les coefficients exacts dans la console."""
    n = len(h)
    print("\n── Coefficients exacts (SymPy) ──")
    print(f"{'i':>2}  {'h[i]':>6}  {'z[i]':>12}  {'z[i+1]':>12}  {'a[i]':>16}")
    print("-" * 56)
    for i in range(n):
        a = sp.Rational(1, 2) * (z[i+1] - z[i]) / h[i]
        print(f"{i:>2}  {str(h[i]):>6}  {str(z[i]):>12}  {str(z[i+1]):>12}  {str(a):>16}")


def AfficherSymbolique(x_s, y_s, z, h):
    """Affiche chaque morceau S_i(x) sous forme symbolique."""
    exprs = ExpressionsSymboliques(x_s, y_s, z, h)
    print("\n── Expressions symboliques S_i(x) — SymPy ──")
    print("=" * 55)
    for i, expr in enumerate(exprs):
        print(f"\n  S_{i}(x) sur [{x_s[i]}, {x_s[i+1]}] :")
        sp.pprint(expr, use_unicode=True)
    print("=" * 55)


# ──────────────────────────────────────────────────────────
#  Test autonome
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":

    x  = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    y  = [0.0, 0.8, 0.9, 0.1, -0.8, -1.0]
    z0 = 0.0

    z, h, x_s, y_s = SplineQuadratique_sympy(x, y, z0)

    AfficherCoefficients(x_s, y_s, z, h)
    AfficherSymbolique(x_s, y_s, z, h)

    print("\n── Évaluation exacte ──")
    for X in [0.5, 1.5, 2.5, 3.5, 4.5]:
        s = EvaluerSpline_sympy(x_s, y_s, z, h, X)
        print(f"  S({X}) = {s}  =  {float(s):.6f}")

    print("\n── Vérification aux nœuds (exact) ──")
    for j in range(len(x)):
        T = x[j] if x[j] < x[-1] else x[j] - 1e-12
        s = EvaluerSpline_sympy(x_s, y_s, z, h, T)
        print(f"  S({x[j]:.1f}) = {s}   err = {abs(float(s) - y[j]):.2e}")
