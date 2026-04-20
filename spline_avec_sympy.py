"""
Spline Quadratique C1 — Avec SymPy (valeurs exactes)
M2 Génie Informatique 2025-2026 | Analyse Numérique et Applications
"""

import streamlit as st
import sympy as sp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import time

# ══════════════════════════════════════════════════════════
#  ALGORITHME  (cours) — version SymPy
# ══════════════════════════════════════════════════════════

def construire_spline_sympy(x, y, z0=0):
    """
    Même algorithme que la version sans SymPy,
    mais chaque valeur est convertie en sp.Rational
    → coefficients exacts (fractions rationnelles).

    Récurrence :
        h[i]   = x[i+1] - x[i]          (fraction exacte)
        z[i+1] = 2*(y[i+1]-y[i])/h[i] - z[i]   (fraction exacte)

    Sorties : z, h, x_s, y_s  (listes de sp.Rational)
    """
    n   = len(x) - 1
    x_s = [sp.Rational(v).limit_denominator(10000) for v in x]
    y_s = [sp.Rational(v).limit_denominator(10000) for v in y]

    h    = [sp.Integer(0)] * n
    z    = [sp.Integer(0)] * (n + 1)
    z[0] = sp.Rational(z0).limit_denominator(10000)

    for i in range(n):
        h[i]   = x_s[i + 1] - x_s[i]
        z[i+1] = 2 * (y_s[i+1] - y_s[i]) / h[i] - z[i]

    return z, h, x_s, y_s


def expressions_symboliques(x_s, y_s, z, h):
    """
    Génère l'expression SymPy exacte de chaque morceau S_i(x).
        a_i    = (z[i+1] - z[i]) / (2*h[i])
        S_i(x) = a_i*(x-x_i)² + z_i*(x-x_i) + y_i
    """
    t     = sp.Symbol('x')
    exprs = []
    for i in range(len(h)):
        a    = sp.Rational(1, 2) * (z[i+1] - z[i]) / h[i]
        expr = sp.expand(a * (t - x_s[i])**2 + z[i] * (t - x_s[i]) + y_s[i])
        exprs.append(expr)
    return exprs


def position(x, X):
    n = len(x) - 1
    i = 0
    while i < n - 1 and X > x[i + 1]:
        i += 1
    return i


def evaluer_sympy(x_s, y_s, z, h, X):
    """Évalue S(X) de façon exacte → résultat sp.Rational."""
    x_float = [float(v) for v in x_s]
    i       = position(x_float, float(X))
    X_s     = sp.Rational(X).limit_denominator(10000)
    dx      = X_s - x_s[i]
    a       = sp.Rational(1, 2) * (z[i+1] - z[i]) / h[i]
    return sp.expand(a * dx**2 + z[i] * dx + y_s[i]), i


# ══════════════════════════════════════════════════════════
#  INTERFACE
# ══════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Spline — Avec SymPy",
    page_icon="🟣",
    layout="wide"
)

st.title("🟣 Spline Quadratique C¹ — Avec SymPy")
st.caption("Implémentation SymPy (valeurs exactes) · M2 Génie Informatique 2025-2026")

with st.expander("📖 Différence avec la version sans SymPy"):
    st.markdown("""
| | Sans SymPy | Avec SymPy |
|---|---|---|
| Type de valeur | `float64` (approché) | `Rational` (fraction exacte) |
| Précision | ~15 décimales | Arbitraire |
| Vitesse | Rapide | Lente |
| Expressions | Non | Oui (LaTeX) |
""")
    st.latex(r"\text{NumPy : }h_i = 1.0  \qquad \text{SymPy : }h_i = \frac{1}{1}")

# ── Sidebar ───────────────────────────────────────────────
st.sidebar.header("⚙️ Paramètres")
nb = int(st.sidebar.number_input("Nombre de nœuds", min_value=2, max_value=12, value=6))
z0 = st.sidebar.number_input("Condition libre z₀", value=0.0, step=0.1)

# ── Saisie des nœuds ─────────────────────────────────────
DX = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
DY = [0.0, 0.8, 0.9, 0.1,-0.8,-1.0,-0.5, 0.3, 0.7, 0.2,  0.5, -0.3]

st.subheader("📋 Saisie des nœuds")
cols   = st.columns(nb)
x_vals = []
y_vals = []
for j in range(nb):
    with cols[j]:
        st.markdown(f"**Nœud {j}**")
        xj = st.number_input(f"x{j}", value=float(DX[j]), step=0.1,
                              format="%.2f", key=f"x{j}")
        yj = st.number_input(f"y{j}", value=float(DY[j]), step=0.1,
                              format="%.2f", key=f"y{j}")
        x_vals.append(xj)
        y_vals.append(yj)

if x_vals != sorted(x_vals) or len(set(round(v, 10) for v in x_vals)) != len(x_vals):
    st.error("❌ Les abscisses doivent être strictement croissantes.")
    st.stop()

# ── Calcul ────────────────────────────────────────────────
t_debut              = time.perf_counter()
z, h, x_s, y_s      = construire_spline_sympy(x_vals, y_vals, z0)
t_fin                = time.perf_counter()
duree                = t_fin - t_debut   # secondes

n = len(x_vals) - 1

# ── Métriques ─────────────────────────────────────────────
st.markdown("---")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Nœuds",           nb)
c2.metric("Morceaux",        n)
c3.metric("z₀",              z0)
c4.metric("Durée de calcul", f"{duree:.6f} s")
st.markdown("---")

# ── Onglets ───────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🔣 Expressions symboliques",
    "📈 Courbe",
    "🔢 Coefficients exacts",
    "🔍 Évaluation exacte",
])

# ── Expressions symboliques ───────────────────────────────
with tab1:
    st.subheader("Expressions S_i(x) — formes exactes (SymPy)")
    exprs = expressions_symboliques(x_s, y_s, z, h)
    for i, expr in enumerate(exprs):
        col_a, col_b = st.columns([1, 3])
        col_a.markdown(f"**$S_{{{i}}}(x)$**  \nsur $[{float(x_s[i]):.2g},\\ {float(x_s[i+1]):.2g}]$")
        col_b.latex(sp.latex(expr))
        st.markdown("---")

# ── Courbe ────────────────────────────────────────────────
with tab2:
    x_arr = np.array([float(v) for v in x_s])
    y_arr = np.array([float(v) for v in y_s])
    h_arr = np.array([float(v) for v in h])
    z_arr = np.array([float(v) for v in z])

    fig, ax = plt.subplots(figsize=(10, 5))
    for i in range(n):
        xs  = np.linspace(x_arr[i], x_arr[i+1], 300)
        dx  = xs - x_arr[i]
        a   = 0.5 * (z_arr[i+1] - z_arr[i]) / h_arr[i]
        ys  = a * dx**2 + z_arr[i] * dx + y_arr[i]
        ax.plot(xs, ys, linewidth=2, label=f"$S_{{{i}}}(x)$")
    ax.scatter(x_arr, y_arr, color='red', s=70, zorder=5,
               edgecolors='white', linewidths=1.2, label='Nœuds')
    for xi in x_arr[1:-1]:
        ax.axvline(xi, color='gray', linestyle='--', linewidth=0.7, alpha=0.5)
    ax.set_xlabel("x"); ax.set_ylabel("S(x)")
    ax.set_title("Spline Quadratique C¹ — SymPy (valeurs exactes)")
    ax.legend(fontsize=8); ax.grid(True, linestyle=':', alpha=0.4)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ── Coefficients exacts ───────────────────────────────────
with tab3:
    st.subheader("Coefficients exacts (fractions SymPy)")
    st.caption("h, z, a sont des fractions rationnelles exactes — pas d'arrondi.")
    rows = []
    for i in range(n):
        a = sp.Rational(1, 2) * (z[i+1] - z[i]) / h[i]
        rows.append({
            "i"       : i,
            "h[i]"    : str(h[i]),
            "z[i]"    : str(z[i]),
            "z[i+1]"  : str(z[i+1]),
            "a[i]"    : str(a),
            "a[i] ≈"  : float(a),
        })
    df = pd.DataFrame(rows)
    st.dataframe(df.style.format({"a[i] ≈": "{:.8f}"}), use_container_width=True)

# ── Évaluation exacte ─────────────────────────────────────
with tab4:
    st.subheader("Évaluation exacte en un point X")
    x_float = [float(v) for v in x_s]
    X_eval  = st.slider("Choisir X", float(x_s[0]), float(x_s[-1]),
                        float((float(x_s[0]) + float(x_s[-1])) / 2), step=0.01)
    X_c     = min(X_eval, float(x_s[-1]) - 1e-12)
    s_exact, i_pos = evaluer_sympy(x_s, y_s, z, h, X_c)

    st.success(f"**S({X_eval:.4f}) = {sp.latex(s_exact)}  ≈  {float(s_exact):.8f}**")
    st.info(f"Morceau i = {i_pos}  →  [{float(x_s[i_pos]):.2g}, {float(x_s[i_pos+1]):.2g}]")

    st.subheader("Vérification aux nœuds (valeurs exactes)")
    rows = []
    for j in range(len(x_vals)):
        T = x_vals[j] if x_vals[j] < x_vals[-1] else x_vals[j] - 1e-12
        s, _ = evaluer_sympy(x_s, y_s, z, h, T)
        rows.append({
            "i"              : j,
            "x[i]"           : x_vals[j],
            "y[i]"           : y_vals[j],
            "S(x[i]) exact"  : str(s),
            "S(x[i]) ≈"      : float(s),
            "erreur"         : abs(float(s) - y_vals[j]),
        })
    st.dataframe(
        pd.DataFrame(rows).style.format({
            "S(x[i]) ≈": "{:.8f}", "erreur": "{:.2e}"
        }),
        use_container_width=True,
    )

st.markdown("---")
st.caption("M2 Génie Informatique 2025-2026 · Analyse Numérique et Applications")
