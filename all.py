"""
============================================================
  Analyse Numérique et Applications — M2 Génie Informatique 2025-2026
  ─────────────────────────────────────────────────────────
  Contenu :
    1. Spline Quadratique C¹ — sans SymPy (NumPy)
    2. Spline Quadratique C¹ — avec SymPy (valeurs exactes)
    3. Comparaison des durées NumPy vs SymPy
    4. Méthodes itératives : Jacobi · Gauss-Seidel · Relaxation
============================================================
"""

import streamlit as st
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import time

st.set_page_config(
    page_title="Analyse Numérique — M2 GI 2025-2026",
    page_icon="📐",
    layout="wide",
)

# ══════════════════════════════════════════════════════════
#  ALGORITHMES — SPLINE QUADRATIQUE
# ══════════════════════════════════════════════════════════

def spline_numpy(x, y, z0=0.0):
    """
    Construction de la spline quadratique C¹ — NumPy.

    Récurrence (cours) :
        h[i]   = x[i+1] - x[i]
        z[i+1] = 2*(y[i+1]-y[i])/h[i] - z[i]

    Entrées : x[0..n], y[0..n], z0 (condition libre)
    Sorties : z[0..n], h[0..n-1]  (np.array)
    """
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    n = len(x) - 1
    h = np.zeros(n)
    z = np.zeros(n + 1)
    z[0] = z0
    for i in range(n):
        h[i]   = x[i+1] - x[i]
        z[i+1] = 2 * (y[i+1] - y[i]) / h[i] - z[i]
    return z, h


def position(x, X):
    """
    Trouve i tel que x[i] <= X < x[i+1].

    Algorithme du cours (boucle while) :
        i = 0
        tant que i < n-1 et X > x[i+1] : i += 1
    """
    n = len(x) - 1
    if X < x[0] or X > x[n]:
        raise ValueError(f"X={X} hors de [{x[0]}, {x[n]}]")
    i = 0
    while i < n - 1 and X > x[i + 1]:
        i += 1
    return i


def evaluer_numpy(x, y, z, h, X):
    """
    Évalue S(X) — formule du cours :
        S_i(X) = a[i]*dx² + z[i]*dx + y[i]
        où dx = X - x[i],  a[i] = (z[i+1]-z[i]) / (2*h[i])
    """
    i  = position(x, X)
    dx = X - x[i]
    return 0.5 * (z[i + 1] - z[i]) / h[i] * dx**2 + z[i] * dx + y[i]


def spline_sympy_build(x, y, z0=0):
    """
    Construction de la spline quadratique C¹ — SymPy.
    Même algorithme que spline_numpy mais avec sp.Rational
    → coefficients exacts (fractions).

    Entrées : x[0..n], y[0..n], z0
    Sorties : z, h, x_s, y_s  (listes de sp.Rational)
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


def expressions_symboliques(x_s, y_s, z, h):
    """Génère les expressions SymPy exactes de chaque morceau S_i(x)."""
    t     = sp.Symbol('x')
    n     = len(h)
    exprs = []
    for i in range(n):
        a    = sp.Rational(1, 2) * (z[i+1] - z[i]) / h[i]
        expr = sp.expand(a * (t - x_s[i])**2 + z[i] * (t - x_s[i]) + y_s[i])
        exprs.append(expr)
    return exprs


# ══════════════════════════════════════════════════════════
#  ALGORITHMES — MÉTHODES ITÉRATIVES  Ax = b
# ══════════════════════════════════════════════════════════

def schema_jacobi(A, b, x):
    n     = len(b)
    x_new = np.zeros(n)
    for i in range(n):
        s = sum(A[i][j] * x[j] for j in range(n) if j != i)
        x_new[i] = (b[i] - s) / A[i][i]
    return x_new


def schema_gauss_seidel(A, b, x):
    n     = len(b)
    x_new = x.copy()
    for i in range(n):
        s1 = sum(A[i][j] * x_new[j] for j in range(i))
        s2 = sum(A[i][j] * x[j]     for j in range(i + 1, n))
        x_new[i] = (b[i] - s1 - s2) / A[i][i]
    return x_new


def schema_relaxation(A, b, x, omega):
    n     = len(b)
    x_new = x.copy()
    for i in range(n):
        s1   = sum(A[i][j] * x_new[j] for j in range(i))
        s2   = sum(A[i][j] * x[j]     for j in range(i + 1, n))
        x_gs = (b[i] - s1 - s2) / A[i][i]
        x_new[i] = (1 - omega) * x[i] + omega * x_gs
    return x_new


def algorithme_general(A, b, x0, eps, it_max, schema="Jacobi", coeff=0.0):
    """
    Résout Ax = b par méthode itérative.

    Algorithme (cours) :
        x  ← x0,  nb ← 0
        tant que ||Ax - b|| > ε  et  nb < it_max :
            x = Schema(A, b, x)
            nb += 1

    schema : "Jacobi" | "Gauss-Seidel" | "Relaxation"
    coeff  : ω = 1 + coeff  (uniquement pour Relaxation)
    """
    x         = x0.copy().astype(float)
    nb        = 0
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


# ══════════════════════════════════════════════════════════
#  PROBLÈMES PRÉDÉFINIS
# ══════════════════════════════════════════════════════════

PROBLEMES = {
    "3×3 — Tridiagonal (cours)": {
        "A": np.array([[ 4., -1.,  0.],
                       [-1.,  4., -1.],
                       [ 0., -1.,  4.]], dtype=float),
        "b": np.array([3., 2., 3.], dtype=float),
    },
    "4×4 — Diagonale strictement dominante": {
        "A": np.array([[10., -1.,  2.,  0.],
                       [-1., 11., -1.,  3.],
                       [ 2., -1., 10., -1.],
                       [ 0.,  3., -1.,  8.]], dtype=float),
        "b": np.array([6., 25., -11., 15.], dtype=float),
    },
    "2×2 — Simple": {
        "A": np.array([[4., 1.],
                       [2., 3.]], dtype=float),
        "b": np.array([9., 8.], dtype=float),
    },
}
for _p in PROBLEMES.values():
    _p["x_exact"] = np.linalg.solve(_p["A"], _p["b"])


# ══════════════════════════════════════════════════════════
#  INTERFACE — EN-TÊTE
# ══════════════════════════════════════════════════════════

st.title("📐 Analyse Numérique et Applications")
st.caption("M2 Génie Informatique 2025-2026  ·  "
           "Spline Quadratique C¹  ·  NumPy vs SymPy  ·  "
           "Jacobi · Gauss-Seidel · Relaxation")

algo = st.sidebar.radio(
    "Navigation",
    [
        "🔵 Spline — sans SymPy",
        "🟣 Spline — avec SymPy",
        "⚡ Comparaison des durées",
        "🟢 Méthodes itératives",
    ],
)


# ──────────────────────────────────────────────────────────
#  HELPER : saisie des nœuds (partagée par les deux splines)
# ──────────────────────────────────────────────────────────

DEFAULTS_X = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
DEFAULTS_Y = [0.0, 0.8, 0.9, 0.1, -0.8, -1.0, -0.5, 0.3, 0.7, 0.2]


def saisie_noeuds(prefix: str):
    """Renvoie (x_arr, y_arr, z0) depuis la sidebar + les colonnes."""
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Nœuds")
    nb = int(st.sidebar.number_input("Nombre de nœuds", 2, 10, 6, key=f"nb_{prefix}"))
    z0 = float(st.sidebar.number_input("Condition libre z₀", value=0.0, step=0.1, key=f"z0_{prefix}"))

    st.subheader("📋 Saisie des nœuds")
    cols   = st.columns(nb)
    x_vals, y_vals = [], []
    for j in range(nb):
        with cols[j]:
            st.markdown(f"**Nœud {j}**")
            xj = st.number_input(f"x{j}", value=float(DEFAULTS_X[j]),
                                 step=0.1, format="%.2f", key=f"{prefix}x{j}")
            yj = st.number_input(f"y{j}", value=float(DEFAULTS_Y[j]),
                                 step=0.1, format="%.2f", key=f"{prefix}y{j}")
            x_vals.append(xj)
            y_vals.append(yj)

    if x_vals != sorted(x_vals) or len(set(round(v, 10) for v in x_vals)) != len(x_vals):
        st.error("❌ Les abscisses doivent être strictement croissantes.")
        st.stop()

    return np.array(x_vals), np.array(y_vals), z0


# ══════════════════════════════════════════════════════════
#  1. SPLINE SANS SYMPY
# ══════════════════════════════════════════════════════════

if algo == "🔵 Spline — sans SymPy":

    st.header("🔵 Spline Quadratique C¹ — Sans SymPy (NumPy)")

    with st.expander("📖 Algorithme (cours)", expanded=False):
        st.markdown("""
```
Entrée : x[0..n], y[0..n], z0
  Pour i = 0 à n-1 :
      h[i]   = x[i+1] - x[i]
      z[i+1] = 2*(y[i+1]-y[i])/h[i] - z[i]

  Pour chaque morceau i :
      a[i] = (z[i+1] - z[i]) / (2*h[i])
      S_i(x) = a[i]*(x-x[i])² + z[i]*(x-x[i]) + y[i]
```
""")
        st.latex(r"z_{i+1} = \frac{2\,(y_{i+1}-y_i)}{h_i} - z_i")
        st.latex(r"S_i(x) = \frac{z_{i+1}-z_i}{2\,h_i}(x-x_i)^2 + z_i(x-x_i) + y_i")

    x_arr, y_arr, z0 = saisie_noeuds("np")
    n = len(x_arr) - 1

    t0 = time.perf_counter()
    z, h = spline_numpy(x_arr, y_arr, z0)
    t1 = time.perf_counter()
    duree_np = (t1 - t0) * 1e6

    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nœuds",    len(x_arr))
    c2.metric("Morceaux", n)
    c3.metric("z₀",       z0)
    c4.metric("Durée construction", f"{duree_np:.3f} µs")
    st.markdown("---")

    tab_c, tab_t, tab_e = st.tabs(["📈 Courbe", "🔢 Coefficients", "🔍 Évaluation"])

    with tab_c:
        fig, ax = plt.subplots(figsize=(10, 5))
        for i in range(n):
            x_seg = np.linspace(x_arr[i], x_arr[i+1], 200)
            dx    = x_seg - x_arr[i]
            a     = 0.5 * (z[i+1] - z[i]) / h[i]
            y_seg = a * dx**2 + z[i] * dx + y_arr[i]
            ax.plot(x_seg, y_seg, linewidth=2, label=f"$S_{i}(x)$")
        ax.scatter(x_arr, y_arr, color='red', zorder=5, s=70,
                   edgecolors='white', linewidths=1.2, label='Nœuds')
        for xi in x_arr[1:-1]:
            ax.axvline(xi, color='gray', linestyle='--', linewidth=0.7, alpha=0.5)
        ax.set_xlabel('x'); ax.set_ylabel('S(x)')
        ax.set_title('Spline Quadratique C¹ — NumPy')
        ax.legend(fontsize=8); ax.grid(True, linestyle=':', alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with tab_t:
        st.subheader("Tableau des coefficients")
        df = pd.DataFrame({
            "i"                            : list(range(n)),
            "x[i]"                         : x_arr[:-1],
            "x[i+1]"                       : x_arr[1:],
            "h[i]"                         : h,
            "z[i]"                         : z[:-1],
            "z[i+1]"                       : z[1:],
            "a[i] = (z[i+1]-z[i])/(2h[i])": 0.5 * (z[1:] - z[:-1]) / h,
        })
        st.dataframe(df.style.format("{:.6f}"), use_container_width=True)

    with tab_e:
        st.subheader("Évaluation en un point X")
        X_eval = st.slider("X", float(x_arr[0]), float(x_arr[-1]),
                           float((x_arr[0] + x_arr[-1]) / 2), step=0.01, key="sl_np")
        X_clamp = min(X_eval, float(x_arr[-1]) - 1e-12)
        i_pos   = position(x_arr.tolist(), X_clamp)
        S_val   = evaluer_numpy(x_arr.tolist(), y_arr.tolist(), z.tolist(), h.tolist(), X_clamp)
        st.success(f"**S({X_eval:.4f}) = {S_val:.8f}**")
        st.info(f"Morceau i = {i_pos}  →  [{x_arr[i_pos]:.2g}, {x_arr[i_pos+1]:.2g}]")

        with st.expander("📖 Détail du calcul"):
            dx = X_clamp - x_arr[i_pos]
            a  = 0.5 * (z[i_pos+1] - z[i_pos]) / h[i_pos]
            st.markdown(f"""
- dx = {X_eval:.4f} − {x_arr[i_pos]:.4f} = **{dx:.4f}**
- a[i] = (z[i+1]−z[i])/(2h[i]) = **{a:.6f}**
- a·dx² = {a*dx**2:.6f}
- z[i]·dx = {z[i_pos]*dx:.6f}
- y[i] = {y_arr[i_pos]:.6f}
- **S(X) = {S_val:.8f}**
""")

        st.subheader("Vérification aux nœuds")
        errs = []
        for j in range(len(x_arr)):
            T = float(x_arr[j]) if x_arr[j] < x_arr[-1] else float(x_arr[j]) - 1e-12
            s = evaluer_numpy(x_arr.tolist(), y_arr.tolist(), z.tolist(), h.tolist(), T)
            errs.append({"i": j, "x[i]": x_arr[j], "y[i]": y_arr[j],
                         "S(x[i])": round(s, 8), "erreur": abs(s - y_arr[j])})
        st.dataframe(
            pd.DataFrame(errs).style.format(
                {"x[i]": "{:.4f}", "y[i]": "{:.4f}", "S(x[i])": "{:.8f}", "erreur": "{:.2e}"}
            ),
            use_container_width=True,
        )


# ══════════════════════════════════════════════════════════
#  2. SPLINE AVEC SYMPY
# ══════════════════════════════════════════════════════════

elif algo == "🟣 Spline — avec SymPy":

    st.header("🟣 Spline Quadratique C¹ — Avec SymPy (valeurs exactes)")

    with st.expander("📖 Algorithme (cours) — version SymPy", expanded=False):
        st.markdown("""
Même algorithme que la version NumPy, mais chaque valeur est convertie
en `sp.Rational` pour obtenir des **coefficients exacts** (fractions).
```
x_s[i] = Rational(x[i])
y_s[i] = Rational(y[i])
z[i+1] = 2*(y_s[i+1]-y_s[i]) / h[i] - z[i]   ← fraction exacte
```
""")
        st.latex(r"z_{i+1} = \frac{2\,(y_{i+1}-y_i)}{h_i} - z_i")
        st.latex(r"S_i(x) = \frac{z_{i+1}-z_i}{2\,h_i}(x-x_i)^2 + z_i(x-x_i) + y_i")

    x_arr, y_arr, z0 = saisie_noeuds("sp")
    n = len(x_arr) - 1

    t0 = time.perf_counter()
    z_s, h_s, x_s, y_s = spline_sympy_build(x_arr.tolist(), y_arr.tolist(), z0)
    t1 = time.perf_counter()
    duree_sp = (t1 - t0) * 1e6

    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nœuds",    len(x_arr))
    c2.metric("Morceaux", n)
    c3.metric("z₀",       z0)
    c4.metric("Durée construction", f"{duree_sp:.3f} µs")
    st.markdown("---")

    tab_s, tab_t = st.tabs(["🔣 Expressions symboliques", "🔢 Coefficients exacts"])

    with tab_s:
        st.subheader("Expressions S_i(x) — formes exactes")
        exprs = expressions_symboliques(x_s, y_s, z_s, h_s)
        for i, expr in enumerate(exprs):
            st.markdown(f"**$S_{i}(x)$ sur $[{float(x_s[i]):.2g},\\ {float(x_s[i+1]):.2g}]$**")
            st.latex(sp.latex(expr))

    with tab_t:
        st.subheader("Coefficients exacts (fractions SymPy)")
        rows = []
        for i in range(n):
            a = sp.Rational(1, 2) * (z_s[i+1] - z_s[i]) / h_s[i]
            rows.append({
                "i"      : i,
                "h[i]"   : str(h_s[i]),
                "z[i]"   : str(z_s[i]),
                "z[i+1]" : str(z_s[i+1]),
                "a[i]"   : str(a),
                "a[i] ≈" : float(a),
            })
        df = pd.DataFrame(rows)
        st.dataframe(df.style.format({"a[i] ≈": "{:.8f}"}), use_container_width=True)
        st.caption("Les colonnes h, z, a affichent des fractions **exactes**.")


# ══════════════════════════════════════════════════════════
#  3. COMPARAISON DES DURÉES
# ══════════════════════════════════════════════════════════

elif algo == "⚡ Comparaison des durées":

    st.header("⚡ Comparaison des durées — NumPy vs SymPy")
    st.markdown("Même algorithme, deux implémentations : **NumPy** (flottants) vs **SymPy** (fractions exactes).")

    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Benchmark")
    nb_rep = int(st.sidebar.number_input("Répétitions", 50, 2000, 300, step=50))

    X_BM = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    Y_BM = [0.0, 0.8, 0.9, 0.1, -0.8, -1.0]

    st.info(f"Nœuds de référence : x = {X_BM}   y = {Y_BM}")
    st.info(f"Chaque construction est répétée **{nb_rep}** fois pour stabiliser la mesure.")

    if st.button("▶  Lancer le benchmark", type="primary"):

        with st.spinner("Calcul en cours…"):

            # ── NumPy ──
            t0 = time.perf_counter()
            for _ in range(nb_rep):
                spline_numpy(X_BM, Y_BM, 0.0)
            t1 = time.perf_counter()
            total_np  = (t1 - t0) * 1000          # ms total
            moy_np    = total_np / nb_rep * 1000   # µs / appel

            # ── SymPy ──
            t0 = time.perf_counter()
            for _ in range(nb_rep):
                spline_sympy_build(X_BM, Y_BM, 0.0)
            t1 = time.perf_counter()
            total_sp  = (t1 - t0) * 1000
            moy_sp    = total_sp / nb_rep * 1000

            ratio = moy_sp / moy_np if moy_np > 0 else float('inf')

        # Métriques
        c1, c2, c3 = st.columns(3)
        c1.metric("NumPy — moy/appel",  f"{moy_np:.2f} µs")
        c2.metric("SymPy — moy/appel",  f"{moy_sp:.2f} µs")
        c3.metric("Ratio SymPy / NumPy", f"× {ratio:.1f}")

        # ── Graphes ──────────────────────────────────────
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))

        # Bar chart
        ax = axes[0]
        bars = ax.bar(["NumPy", "SymPy"], [moy_np, moy_sp],
                      color=["#60a5fa", "#a78bfa"], width=0.4, edgecolor="#e2e8f0")
        for bar, val in zip(bars, [moy_np, moy_sp]):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.02,
                    f"{val:.2f} µs", ha="center", fontsize=11)
        ax.set_ylabel("Durée moyenne par appel (µs)")
        ax.set_title("Temps moyen — construction de la spline")
        ax.grid(True, axis='y', linestyle=':', alpha=0.4)

        # Courbe durée vs nombre de nœuds
        ax2  = axes[1]
        X_B  = list(range(15))
        Y_B  = [0, 0.8, 0.9, 0.1, -0.8, -1.0, -0.5, 0.3, 0.7, 0.2, 0.5, -0.3, 0.6, 0.1, -0.4]
        sizes = list(range(3, 13))
        t_np_s, t_sp_s = [], []
        REPS = 100
        for nb in sizes:
            xb, yb = X_B[:nb], Y_B[:nb]
            t0 = time.perf_counter()
            for _ in range(REPS): spline_numpy(xb, yb)
            t_np_s.append((time.perf_counter() - t0) * 1e7 / REPS)   # µs

            t0 = time.perf_counter()
            for _ in range(REPS): spline_sympy_build(xb, yb)
            t_sp_s.append((time.perf_counter() - t0) * 1e7 / REPS)

        ax2.plot(sizes, t_np_s, color="#60a5fa", marker='o', linewidth=2, label="NumPy")
        ax2.plot(sizes, t_sp_s, color="#a78bfa", marker='s', linewidth=2, label="SymPy")
        ax2.set_xlabel("Nombre de nœuds")
        ax2.set_ylabel("Durée moyenne (µs)")
        ax2.set_title("Durée de construction selon le nombre de nœuds")
        ax2.legend(); ax2.grid(True, linestyle=':', alpha=0.4)

        plt.tight_layout()
        st.pyplot(fig); plt.close()

        # Tableau récapitulatif
        st.subheader("📋 Récapitulatif")
        df_res = pd.DataFrame({
            "Méthode"                    : ["NumPy", "SymPy"],
            "Répétitions"                : [nb_rep, nb_rep],
            "Temps total (ms)"           : [f"{total_np:.4f}", f"{total_sp:.4f}"],
            "Temps moyen / appel (µs)"   : [f"{moy_np:.4f}", f"{moy_sp:.4f}"],
            "Type de valeurs"            : ["float64 (approché)", "Rational (exact)"],
            "Précision"                  : ["~15 chiffres décimaux", "Arbitraire (exacte)"],
        })
        st.dataframe(df_res, use_container_width=True)

        st.markdown(f"""
**Analyse :**
- SymPy est **{ratio:.0f}× plus lent** que NumPy pour construire la spline.
- **NumPy** : arithmétique flottante 64-bit, très rapide, précision limitée à ~15 décimales.
- **SymPy** : arithmétique symbolique exacte (fractions rationnelles), beaucoup plus lente.
- **Conclusion** : NumPy est adapté aux calculs numériques courants.
  SymPy est utile pour la vérification formelle, l'affichage symbolique et la pédagogie.
""")


# ══════════════════════════════════════════════════════════
#  4. MÉTHODES ITÉRATIVES
# ══════════════════════════════════════════════════════════

elif algo == "🟢 Méthodes itératives":

    st.header("🟢 Méthodes itératives — Résolution de Ax = b")

    with st.expander("📖 Algorithme général (cours)", expanded=False):
        st.markdown("""
```
Entrées : A, b, x₀, ε, It_max, schema, coeff
  x  ← x₀
  nb ← 0
  tant que ||Ax - b|| > ε  ET  nb < It_max :
      x = Schema(A, b, x)      ← Jacobi | Gauss-Seidel | Relaxation(ω=1+coeff)
      nb += 1
Sortie : x, nb_iterations, résidu_final, temps_calcul
```
""")

    # ── Sidebar ──────────────────────────────────────────
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Paramètres")

    schema_def  = st.sidebar.selectbox("Schéma par défaut", ["Jacobi", "Gauss-Seidel", "Relaxation"])
    coeff       = st.sidebar.number_input("Coeff. relaxation  (ω = 1 + coeff)",
                                          min_value=-0.99, max_value=1.0, value=0.0, step=0.05)
    st.sidebar.caption(f"ω = {1.0 + coeff:.2f}")

    eps_exp = st.sidebar.slider("Exposant ε  (10^x)", -12, -1, -6)
    eps     = 10 ** eps_exp
    st.sidebar.caption(f"ε = {eps:.2e}")

    it_max  = int(st.sidebar.number_input("Itérations max", 10, 5000, 200, step=10))

    prob_name     = st.sidebar.selectbox("Problème", list(PROBLEMES.keys()))
    comparer_tous = st.sidebar.toggle("Comparer les 3 méthodes", value=True)
    varier_eps    = st.sidebar.toggle("Étude : faire varier ε",  value=False)
    run           = st.sidebar.button("▶  RÉSOUDRE", type="primary", use_container_width=True)

    prob    = PROBLEMES[prob_name]
    A       = prob["A"]
    b_vec   = prob["b"]
    n       = len(b_vec)
    x_exact = prob["x_exact"]

    # Affichage du système
    c_A, c_b = st.columns([3, 2])
    with c_A:
        st.subheader(prob_name)
        st.write("**Matrice A :**")
        st.dataframe(
            pd.DataFrame(A, columns=[f"x{j+1}" for j in range(n)],
                         index=[f"ligne {i+1}" for i in range(n)]),
            use_container_width=True,
        )
    with c_b:
        st.write("**Vecteur b :**")
        st.dataframe(pd.DataFrame(b_vec, index=[f"b{i+1}" for i in range(n)], columns=["b"]),
                     use_container_width=True)
        st.write("**Solution exacte (numpy.linalg.solve) :**")
        st.dataframe(pd.DataFrame(x_exact, index=[f"x{i+1}" for i in range(n)], columns=["valeur"]),
                     use_container_width=True)

    # ── Résolution ────────────────────────────────────────
    if run:
        st.markdown("---")
        st.subheader("📊 Résultats")

        schemas = ["Jacobi", "Gauss-Seidel", "Relaxation"] if comparer_tous else [schema_def]
        x0      = np.zeros(n)
        resultats = {}
        for sch in schemas:
            c = coeff if sch == "Relaxation" else 0.0
            resultats[sch] = algorithme_general(A, b_vec, x0, eps, it_max, schema=sch, coeff=c)

        # Tableau comparatif
        st.subheader("📋 Tableau comparatif")
        rows = []
        for sch, r in resultats.items():
            rows.append({
                "Méthode"      : sch,
                "Itérations"   : r["nb_iterations"],
                "Résidu final" : f"{r['res_finale']:.4e}",
                "Convergé"     : "✅ OUI" if r["converge"] else "❌ NON",
                "Temps (ms)"   : f"{r['temps_ms']:.4f}",
                "ω"            : f"{r['omega']:.2f}" if r["omega"] else "—",
            })
        st.dataframe(pd.DataFrame(rows).set_index("Méthode"), use_container_width=True)

        # Solutions
        st.subheader("🎯 Solutions obtenues")
        sol_data = {"Composante": [f"x{i+1}" for i in range(n)],
                    "Exacte (numpy)": [f"{v:.8f}" for v in x_exact]}
        for sch, r in resultats.items():
            sol_data[sch] = [f"{v:.8f}" for v in r["solution"]]
        st.dataframe(pd.DataFrame(sol_data).set_index("Composante"), use_container_width=True)

        # Courbes de convergence
        st.subheader("📈 Courbes de convergence  ||Ax − b||₂")
        COLORS = {"Jacobi": "#60a5fa", "Gauss-Seidel": "#34d399", "Relaxation": "#f59e0b"}
        fig, ax = plt.subplots(figsize=(10, 4))
        for sch, r in resultats.items():
            if r["residuals"]:
                ax.semilogy(r["residuals"], color=COLORS[sch], linewidth=2,
                            label=f"{sch}  ({r['nb_iterations']} it. | {r['temps_ms']:.3f} ms)")
        ax.axhline(y=eps, color="#f87171", linestyle="--", linewidth=1.5, label=f"ε = {eps:.1e}")
        ax.set_xlabel("Itérations"); ax.set_ylabel("||Ax − b||₂")
        ax.set_title("Convergence des méthodes itératives")
        ax.legend(); ax.grid(True, linestyle=':', alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

        # Temps de calcul
        st.subheader("⏱ Temps de calcul")
        fig2, ax2 = plt.subplots(figsize=(6, 3))
        methodes   = list(resultats.keys())
        temps_vals = [resultats[m]["temps_ms"] for m in methodes]
        bars = ax2.bar(methodes, temps_vals,
                       color=[COLORS[m] for m in methodes], width=0.4)
        for bar, val in zip(bars, temps_vals):
            ax2.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + max(temps_vals) * 0.02,
                     f"{val:.4f} ms", ha="center", fontsize=10)
        ax2.set_ylabel("Temps (ms)")
        ax2.set_title("Comparaison des temps de calcul")
        ax2.grid(True, axis='y', linestyle=':', alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig2); plt.close()

        # Meilleur algorithme
        converges = {s: r for s, r in resultats.items() if r["converge"]}
        if converges:
            st.markdown("---")
            st.subheader("🏆 Classement")

            scores = {s: 0 for s in converges}
            for fn in [
                lambda s: converges[s]["nb_iterations"],
                lambda s: converges[s]["temps_ms"],
                lambda s: converges[s]["res_finale"],
            ]:
                for rang, s in enumerate(sorted(converges, key=fn)):
                    scores[s] += rang

            podium   = sorted(converges, key=lambda s: scores[s])
            medailles = ["🥇", "🥈", "🥉"]

            cols = st.columns(len(podium))
            for idx, sch in enumerate(podium):
                r = converges[sch]
                with cols[idx]:
                    st.metric(f"{medailles[idx]} {sch}",
                              f"{r['nb_iterations']} it.",
                              f"résidu {r['res_finale']:.2e}")
            st.success(f"Meilleur algorithme global : **{podium[0]}** (score = {scores[podium[0]]})")

        # Étude ε
        if varier_eps:
            st.markdown("---")
            st.subheader("📉 Étude de convergence — variation de ε")
            epsilons  = [10**e for e in range(-1, -10, -1)]
            etude_rows = []
            for ep in epsilons:
                row = {"ε": f"{ep:.1e}"}
                for sch in schemas:
                    c = coeff if sch == "Relaxation" else 0.0
                    r = algorithme_general(A, b_vec, x0, float(ep), it_max, schema=sch, coeff=c)
                    row[f"{sch} (it.)"] = r["nb_iterations"]
                    row[f"{sch} (ms)"]  = f"{r['temps_ms']:.4f}"
                etude_rows.append(row)
            st.dataframe(pd.DataFrame(etude_rows).set_index("ε"), use_container_width=True)

            fig3, ax3 = plt.subplots(figsize=(9, 4))
            for sch in schemas:
                its = [algorithme_general(A, b_vec, x0, float(ep), it_max,
                                          schema=sch, coeff=(coeff if sch == "Relaxation" else 0.0))
                       ["nb_iterations"] for ep in epsilons]
                ax3.plot(range(1, len(epsilons)+1), its, color=COLORS[sch],
                         marker='o', linewidth=2, label=sch)
            ax3.set_xticks(range(1, len(epsilons)+1))
            ax3.set_xticklabels([f"10⁻{i}" for i in range(1, 10)])
            ax3.set_xlabel("ε"); ax3.set_ylabel("Nombre d'itérations")
            ax3.set_title("Itérations nécessaires selon ε")
            ax3.legend(); ax3.grid(True, linestyle=':', alpha=0.4)
            plt.tight_layout()
            st.pyplot(fig3); plt.close()

        # Vérification Ax ≈ b
        with st.expander("🔍 Vérification Ax ≈ b"):
            for sch, r in resultats.items():
                st.write(f"**{sch}**")
                Ax    = np.dot(A, r["solution"])
                verif = pd.DataFrame({
                    "Ax[i]"  : [f"{v:.8f}" for v in Ax],
                    "b[i]"   : [f"{v:.8f}" for v in b_vec],
                    "Erreur" : [f"{abs(Ax[i] - b_vec[i]):.2e}" for i in range(n)],
                }, index=[f"ligne {i+1}" for i in range(n)])
                st.dataframe(verif, use_container_width=True)


# ── FOOTER ───────────────────────────────────────────────
st.markdown("---")
st.caption("M2 Génie Informatique 2025-2026 · Analyse Numérique et Applications")
