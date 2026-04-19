"""
Application Streamlit — Analyse Numérique et Applications
M2 Génie Informatique 2025-2026

Imports :
    spline_pur          → SplineQuadratique, Position, EvaluerSpline
    spline_numpy        → SplineQuadratique_numpy, TracerSpline_numpy
    spline_sympy        → SplineQuadratique_sympy, ExpressionsSymboliques, EvaluerSpline_sympy
    methodes_iteratives → algorithme_general, est_diagonale_dominante
"""

import streamlit as st
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import time

# ── Imports inter-modules ────────────────────────────────
from spline_pur  import SplineQuadratique, Position, EvaluerSpline
from spline_numpy import SplineQuadratique_numpy
from spline_sympy import (SplineQuadratique_sympy,
                           ExpressionsSymboliques,
                           EvaluerSpline_sympy)
from methodes_iteratives import algorithme_general, est_diagonale_dominante

# ══════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Analyse Numérique — M2 GI 2025-2026",
    page_icon="📐",
    layout="wide",
)

st.title("📐 Analyse Numérique et Applications")
st.caption(
    "M2 Génie Informatique 2025-2026  ·  "
    "Spline Quadratique C¹  ·  NumPy vs SymPy  ·  "
    "Jacobi · Gauss-Seidel · Relaxation"
)

# ── Navigation ───────────────────────────────────────────
page = st.sidebar.radio(
    "Navigation",
    [
        "🔵 Spline — sans SymPy",
        "🟣 Spline — avec SymPy",
        "⚡ Comparaison des durées",
        "🟢 Méthodes itératives",
    ],
)

# ══════════════════════════════════════════════════════════
#  HELPER : saisie des nœuds
# ══════════════════════════════════════════════════════════

DEFAULTS_X = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
DEFAULTS_Y = [0.0, 0.8, 0.9, 0.1, -0.8, -1.0, -0.5, 0.3, 0.7, 0.2]


def saisie_noeuds(prefix: str):
    """Saisie interactive des nœuds via sidebar + colonnes."""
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

    return x_vals, y_vals, z0


# ══════════════════════════════════════════════════════════
#  1. SPLINE SANS SYMPY  (spline_pur + spline_numpy)
# ══════════════════════════════════════════════════════════

if page == "🔵 Spline — sans SymPy":

    st.header("🔵 Spline Quadratique C¹ — Sans SymPy")
    st.caption("Modules utilisés : `spline_pur.py` · `spline_numpy.py`")

    with st.expander("📖 Algorithme (cours)"):
        st.markdown("""
```
Entrée : x[0..n], y[0..n], z0
  Pour i = 0 à n-1 :
      h[i]   = x[i+1] - x[i]
      z[i+1] = 2*(y[i+1]-y[i]) / h[i] - z[i]
  Pour chaque morceau i :
      a[i]   = (z[i+1] - z[i]) / (2*h[i])
      S_i(x) = a[i]*(x-x[i])² + z[i]*(x-x[i]) + y[i]
```
""")
        st.latex(r"z_{i+1} = \frac{2(y_{i+1}-y_i)}{h_i} - z_i")
        st.latex(r"S_i(x) = \frac{z_{i+1}-z_i}{2h_i}(x-x_i)^2 + z_i(x-x_i) + y_i")

    x_vals, y_vals, z0 = saisie_noeuds("np")
    n = len(x_vals) - 1

    # Construction via spline_numpy (np.array / np.zeros)
    t0 = time.perf_counter()
    z_np, h_np = SplineQuadratique_numpy(x_vals, y_vals, z0)
    t1 = time.perf_counter()
    duree = (t1 - t0) * 1e6

    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nœuds",    len(x_vals))
    c2.metric("Morceaux", n)
    c3.metric("z₀",       z0)
    c4.metric("Durée construction", f"{duree:.3f} µs")
    st.markdown("---")

    tab_c, tab_t, tab_e = st.tabs(["📈 Courbe", "🔢 Coefficients", "🔍 Évaluation"])

    with tab_c:
        fig, ax = plt.subplots(figsize=(10, 5))
        x_arr = np.array(x_vals); y_arr = np.array(y_vals)
        for i in range(n):
            x_seg = np.linspace(x_arr[i], x_arr[i+1], 200)
            dx    = x_seg - x_arr[i]
            a     = 0.5 * (z_np[i+1] - z_np[i]) / h_np[i]
            y_seg = a * dx**2 + z_np[i] * dx + y_arr[i]
            ax.plot(x_seg, y_seg, linewidth=2, label=f"$S_{i}(x)$")
        ax.scatter(x_arr, y_arr, color='red', zorder=5, s=70,
                   edgecolors='white', linewidths=1.2, label='Nœuds')
        for xi in x_arr[1:-1]:
            ax.axvline(xi, color='gray', linestyle='--', linewidth=0.7, alpha=0.5)
        ax.set_xlabel('x'); ax.set_ylabel('S(x)')
        ax.set_title('Spline Quadratique C¹ — NumPy')
        ax.legend(fontsize=8); ax.grid(True, linestyle=':', alpha=0.4)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with tab_t:
        df = pd.DataFrame({
            "i"      : list(range(n)),
            "x[i]"   : x_arr[:-1],
            "x[i+1]" : x_arr[1:],
            "h[i]"   : h_np,
            "z[i]"   : z_np[:-1],
            "z[i+1]" : z_np[1:],
            "a[i]"   : 0.5 * (z_np[1:] - z_np[:-1]) / h_np,
        })
        st.dataframe(df.style.format("{:.6f}"), use_container_width=True)

    with tab_e:
        X_eval  = st.slider("X", float(x_arr[0]), float(x_arr[-1]),
                            float((x_arr[0] + x_arr[-1]) / 2), step=0.01, key="sl_np")
        X_c     = min(X_eval, float(x_arr[-1]) - 1e-12)
        # EvaluerSpline importée de spline_pur
        S_val   = EvaluerSpline(x_vals, y_vals, z_np.tolist(), h_np.tolist(), X_c)
        i_pos   = Position(x_vals, X_c)
        st.success(f"**S({X_eval:.4f}) = {S_val:.8f}**")
        st.info(f"Morceau i = {i_pos}  →  [{x_vals[i_pos]:.2g}, {x_vals[i_pos+1]:.2g}]")

        with st.expander("📖 Détail du calcul"):
            dx = X_c - x_vals[i_pos]
            a  = 0.5 * (z_np[i_pos+1] - z_np[i_pos]) / h_np[i_pos]
            st.markdown(f"""
- **dx** = {X_c:.4f} − {x_vals[i_pos]:.4f} = **{dx:.4f}**
- **a[i]** = (z[i+1]−z[i])/(2·h[i]) = **{a:.6f}**
- a·dx² = {a*dx**2:.6f}   |   z[i]·dx = {z_np[i_pos]*dx:.6f}   |   y[i] = {y_vals[i_pos]:.6f}
- **S(X) = {S_val:.8f}**
""")

        st.subheader("Vérification aux nœuds")
        errs = []
        for j in range(len(x_vals)):
            T = x_vals[j] if x_vals[j] < x_vals[-1] else x_vals[j] - 1e-12
            s = EvaluerSpline(x_vals, y_vals, z_np.tolist(), h_np.tolist(), T)
            errs.append({"i": j, "x[i]": x_vals[j], "y[i]": y_vals[j],
                         "S(x[i])": round(s, 8), "erreur": abs(s - y_vals[j])})
        st.dataframe(
            pd.DataFrame(errs).style.format(
                {"x[i]": "{:.4f}", "y[i]": "{:.4f}", "S(x[i])": "{:.8f}", "erreur": "{:.2e}"}
            ),
            use_container_width=True,
        )


# ══════════════════════════════════════════════════════════
#  2. SPLINE AVEC SYMPY  (spline_pur + spline_sympy)
# ══════════════════════════════════════════════════════════

elif page == "🟣 Spline — avec SymPy":

    st.header("🟣 Spline Quadratique C¹ — Avec SymPy")
    st.caption("Modules utilisés : `spline_pur.py` · `spline_sympy.py`")

    with st.expander("📖 Différence avec la version NumPy"):
        st.markdown("""
Même algorithme, mais les valeurs flottantes sont remplacées par `sp.Rational` :

| Version | Type de valeur | Précision |
|---|---|---|
| NumPy   | `float64`      | ~15 décimales (approché) |
| SymPy   | `sp.Rational`  | Fraction exacte (arbitraire) |

```python
# NumPy :  h[i] = x[i+1] - x[i]          → float64
# SymPy :  h[i] = Rational(x[i+1]) - Rational(x[i])  → fraction exacte
```
""")

    x_vals, y_vals, z0 = saisie_noeuds("sp")
    n = len(x_vals) - 1

    t0 = time.perf_counter()
    z_s, h_s, x_s, y_s = SplineQuadratique_sympy(x_vals, y_vals, z0)
    t1 = time.perf_counter()
    duree = (t1 - t0) * 1e6

    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nœuds",    len(x_vals))
    c2.metric("Morceaux", n)
    c3.metric("z₀",       z0)
    c4.metric("Durée construction", f"{duree:.3f} µs")
    st.markdown("---")

    tab_s, tab_t, tab_e = st.tabs(
        ["🔣 Expressions symboliques", "🔢 Coefficients exacts", "🔍 Évaluation exacte"]
    )

    with tab_s:
        st.subheader("Expressions S_i(x) — formes exactes")
        exprs = ExpressionsSymboliques(x_s, y_s, z_s, h_s)
        for i, expr in enumerate(exprs):
            st.markdown(f"**$S_{i}(x)$ sur $[{float(x_s[i]):.2g},\\ {float(x_s[i+1]):.2g}]$**")
            st.latex(sp.latex(expr))

    with tab_t:
        rows = []
        for i in range(n):
            a = sp.Rational(1, 2) * (z_s[i+1] - z_s[i]) / h_s[i]
            rows.append({
                "i"       : i,
                "h[i]"    : str(h_s[i]),
                "z[i]"    : str(z_s[i]),
                "z[i+1]"  : str(z_s[i+1]),
                "a[i]"    : str(a),
                "a[i] ≈"  : float(a),
            })
        df = pd.DataFrame(rows)
        st.dataframe(df.style.format({"a[i] ≈": "{:.8f}"}), use_container_width=True)
        st.caption("h, z, a : fractions **exactes** (SymPy). Colonne 'a[i] ≈' : valeur décimale.")

    with tab_e:
        X_eval = st.slider("X", float(x_s[0]), float(x_s[-1]),
                           float((float(x_s[0]) + float(x_s[-1])) / 2),
                           step=0.01, key="sl_sp")
        X_c = min(X_eval, float(x_s[-1]) - 1e-12)
        # EvaluerSpline_sympy importée de spline_sympy
        s_exact = EvaluerSpline_sympy(x_s, y_s, z_s, h_s, X_c)
        st.success(f"**S({X_eval:.4f}) = {sp.latex(s_exact)}**  ≈  {float(s_exact):.8f}")

        st.subheader("Vérification aux nœuds (valeurs exactes)")
        errs = []
        for j in range(len(x_vals)):
            T = x_vals[j] if x_vals[j] < x_vals[-1] else x_vals[j] - 1e-12
            s = EvaluerSpline_sympy(x_s, y_s, z_s, h_s, T)
            errs.append({"i": j, "x[i]": x_vals[j], "y[i]": y_vals[j],
                         "S(x[i]) exact": str(s),
                         "S(x[i]) ≈": float(s),
                         "erreur": abs(float(s) - y_vals[j])})
        st.dataframe(
            pd.DataFrame(errs).style.format({"S(x[i]) ≈": "{:.8f}", "erreur": "{:.2e}"}),
            use_container_width=True,
        )


# ══════════════════════════════════════════════════════════
#  3. COMPARAISON DES DURÉES
# ══════════════════════════════════════════════════════════

elif page == "⚡ Comparaison des durées":

    st.header("⚡ Comparaison des durées — NumPy vs SymPy")
    st.markdown(
        "**Même algorithme**, deux implémentations : "
        "`spline_numpy.py` (float64) vs `spline_sympy.py` (fractions exactes)."
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Benchmark")
    nb_rep = int(st.sidebar.number_input("Répétitions", 50, 2000, 300, step=50))

    X_BM = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    Y_BM = [0.0, 0.8, 0.9, 0.1, -0.8, -1.0]

    st.info(f"Nœuds de référence : x = {X_BM}   |   y = {Y_BM}")
    st.info(f"Chaque construction est répétée **{nb_rep}** fois pour stabiliser la mesure.")

    if st.button("▶  Lancer le benchmark", type="primary"):

        with st.spinner("Calcul en cours…"):

            # NumPy — SplineQuadratique_numpy (spline_numpy.py)
            t0 = time.perf_counter()
            for _ in range(nb_rep):
                SplineQuadratique_numpy(X_BM, Y_BM, 0.0)
            t1 = time.perf_counter()
            total_np = (t1 - t0) * 1000
            moy_np   = total_np / nb_rep * 1000   # µs/appel

            # SymPy — SplineQuadratique_sympy (spline_sympy.py)
            t0 = time.perf_counter()
            for _ in range(nb_rep):
                SplineQuadratique_sympy(X_BM, Y_BM, 0.0)
            t1 = time.perf_counter()
            total_sp = (t1 - t0) * 1000
            moy_sp   = total_sp / nb_rep * 1000

            ratio = moy_sp / moy_np if moy_np > 0 else float('inf')

        c1, c2, c3 = st.columns(3)
        c1.metric("NumPy — moy/appel",  f"{moy_np:.2f} µs")
        c2.metric("SymPy — moy/appel",  f"{moy_sp:.2f} µs")
        c3.metric("Ratio SymPy/NumPy",  f"× {ratio:.1f}")

        # ── Graphes ──────────────────────────────────────────
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))

        ax = axes[0]
        bars = ax.bar(["NumPy", "SymPy"], [moy_np, moy_sp],
                      color=["#60a5fa", "#a78bfa"], width=0.4)
        for bar, val in zip(bars, [moy_np, moy_sp]):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.02,
                    f"{val:.2f} µs", ha="center", fontsize=11)
        ax.set_ylabel("Durée moyenne / appel (µs)")
        ax.set_title("Temps moyen — construction de la spline")
        ax.grid(True, axis='y', linestyle=':', alpha=0.4)

        ax2   = axes[1]
        X_B   = list(range(15))
        Y_B   = [0, 0.8, 0.9, 0.1, -0.8, -1.0, -0.5, 0.3, 0.7, 0.2, 0.5, -0.3, 0.6, 0.1, -0.4]
        sizes = list(range(3, 13))
        REPS  = 100
        t_np_s, t_sp_s = [], []
        for nb in sizes:
            xb, yb = X_B[:nb], Y_B[:nb]
            t0 = time.perf_counter()
            for _ in range(REPS): SplineQuadratique_numpy(xb, yb)
            t_np_s.append((time.perf_counter() - t0) * 1e7 / REPS)

            t0 = time.perf_counter()
            for _ in range(REPS): SplineQuadratique_sympy(xb, yb)
            t_sp_s.append((time.perf_counter() - t0) * 1e7 / REPS)

        ax2.plot(sizes, t_np_s, color="#60a5fa", marker='o', linewidth=2, label="NumPy")
        ax2.plot(sizes, t_sp_s, color="#a78bfa", marker='s', linewidth=2, label="SymPy")
        ax2.set_xlabel("Nombre de nœuds")
        ax2.set_ylabel("Durée moyenne (µs)")
        ax2.set_title("Durée selon le nombre de nœuds")
        ax2.legend(); ax2.grid(True, linestyle=':', alpha=0.4)

        plt.tight_layout(); st.pyplot(fig); plt.close()

        # Tableau récapitulatif
        st.subheader("📋 Récapitulatif")
        df_res = pd.DataFrame({
            "Méthode"                  : ["NumPy", "SymPy"],
            "Module"                   : ["spline_numpy.py", "spline_sympy.py"],
            "Répétitions"              : [nb_rep, nb_rep],
            "Temps total (ms)"         : [f"{total_np:.4f}", f"{total_sp:.4f}"],
            "Temps moyen/appel (µs)"   : [f"{moy_np:.4f}", f"{moy_sp:.4f}"],
            "Type de valeurs"          : ["float64 (approché)", "Rational (exact)"],
            "Précision"                : ["~15 chiffres", "Arbitraire"],
        })
        st.dataframe(df_res, use_container_width=True)

        st.markdown(f"""
**Analyse :**
- SymPy est **{ratio:.0f}× plus lent** que NumPy pour construire la spline.
- **NumPy** : arithmétique flottante 64-bit — rapide, précision ~15 décimales.
- **SymPy** : fractions rationnelles exactes — lent, précision arbitraire.
- **Conclusion** : NumPy pour le calcul numérique courant ; SymPy pour la vérification formelle.
""")


# ══════════════════════════════════════════════════════════
#  4. MÉTHODES ITÉRATIVES  (methodes_iteratives.py)
# ══════════════════════════════════════════════════════════

elif page == "🟢 Méthodes itératives":

    st.header("🟢 Méthodes itératives — Résolution de Ax = b")
    st.caption("Module utilisé : `methodes_iteratives.py`")

    with st.expander("📖 Algorithme général (cours)"):
        st.markdown("""
```
Entrées : A, b, x₀, ε, It_max, schema, coeff
  x  ← x₀,  nb ← 0
  tant que ||Ax - b|| > ε  ET  nb < It_max :
      x = Schema(A, b, x)
      nb += 1
Sortie : x, nb_iterations, résidu_final, temps_calcul
```
""")

    PROBLEMES = {
        "3×3 — Tridiagonal (cours)": {
            "A": np.array([[ 4., -1.,  0.],
                           [-1.,  4., -1.],
                           [ 0., -1.,  4.]], dtype=float),
            "b": np.array([3., 2., 3.], dtype=float),
        },
        "4×4 — Diagonale dominante": {
            "A": np.array([[10., -1.,  2.,  0.],
                           [-1., 11., -1.,  3.],
                           [ 2., -1., 10., -1.],
                           [ 0.,  3., -1.,  8.]], dtype=float),
            "b": np.array([6., 25., -11., 15.], dtype=float),
        },
        "2×2 — Simple": {
            "A": np.array([[4., 1.], [2., 3.]], dtype=float),
            "b": np.array([9., 8.], dtype=float),
        },
    }
    for _p in PROBLEMES.values():
        _p["x_exact"] = np.linalg.solve(_p["A"], _p["b"])

    # Sidebar
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Paramètres")
    schema_def    = st.sidebar.selectbox("Schéma", ["Jacobi", "Gauss-Seidel", "Relaxation"])
    coeff         = st.sidebar.number_input("Coeff. relaxation (ω = 1+coeff)",
                                            min_value=-0.99, max_value=1.0, value=0.0, step=0.05)
    st.sidebar.caption(f"ω = {1.0 + coeff:.2f}")
    eps_exp       = st.sidebar.slider("Exposant ε  (10^x)", -12, -1, -6)
    eps           = 10 ** eps_exp
    st.sidebar.caption(f"ε = {eps:.2e}")
    it_max        = int(st.sidebar.number_input("Itérations max", 10, 5000, 200, step=10))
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
    # Vérification diagonale dominante — fonction importée de methodes_iteratives
    if est_diagonale_dominante(A):
        st.success("✅ Matrice à diagonale strictement dominante → convergence garantie")
    else:
        st.warning("⚠️ Matrice NON diagonale dominante → convergence non garantie")

    c_A, c_b = st.columns([3, 2])
    with c_A:
        st.write(f"**{prob_name} — Matrice A :**")
        st.dataframe(
            pd.DataFrame(A, columns=[f"x{j+1}" for j in range(n)],
                         index=[f"ligne {i+1}" for i in range(n)]),
            use_container_width=True,
        )
    with c_b:
        st.write("**Vecteur b :**")
        st.dataframe(pd.DataFrame(b_vec, index=[f"b{i+1}" for i in range(n)], columns=["b"]),
                     use_container_width=True)
        st.write("**Solution exacte :**")
        st.dataframe(pd.DataFrame(x_exact, index=[f"x{i+1}" for i in range(n)], columns=["valeur"]),
                     use_container_width=True)

    if run:
        st.markdown("---")
        st.subheader("📊 Résultats")

        schemas = ["Jacobi", "Gauss-Seidel", "Relaxation"] if comparer_tous else [schema_def]
        x0      = np.zeros(n)
        # algorithme_general importé de methodes_iteratives.py
        resultats = {
            sch: algorithme_general(A, b_vec, x0, eps, it_max,
                                    schema=sch,
                                    coeff=(coeff if sch == "Relaxation" else 0.0))
            for sch in schemas
        }

        COLORS = {"Jacobi": "#60a5fa", "Gauss-Seidel": "#34d399", "Relaxation": "#f59e0b"}

        # Tableau comparatif
        st.subheader("📋 Tableau comparatif")
        rows = [{
            "Méthode"      : sch,
            "Itérations"   : r["nb_iterations"],
            "Résidu final" : f"{r['res_finale']:.4e}",
            "Convergé"     : "✅ OUI" if r["converge"] else "❌ NON",
            "Temps (ms)"   : f"{r['temps_ms']:.4f}",
            "ω"            : f"{r['omega']:.2f}" if r["omega"] else "—",
        } for sch, r in resultats.items()]
        st.dataframe(pd.DataFrame(rows).set_index("Méthode"), use_container_width=True)

        # Solutions
        st.subheader("🎯 Solutions obtenues")
        sol_data = {
            "Composante"    : [f"x{i+1}" for i in range(n)],
            "Exacte (numpy)": [f"{v:.8f}" for v in x_exact],
            **{sch: [f"{v:.8f}" for v in r["solution"]] for sch, r in resultats.items()}
        }
        st.dataframe(pd.DataFrame(sol_data).set_index("Composante"), use_container_width=True)

        # Courbes de convergence
        st.subheader("📈 Courbes de convergence  ||Ax − b||₂")
        fig, ax = plt.subplots(figsize=(10, 4))
        for sch, r in resultats.items():
            if r["residuals"]:
                ax.semilogy(r["residuals"], color=COLORS[sch], linewidth=2,
                            label=f"{sch}  ({r['nb_iterations']} it. | {r['temps_ms']:.3f} ms)")
        ax.axhline(y=eps, color="#f87171", linestyle="--", linewidth=1.5, label=f"ε = {eps:.1e}")
        ax.set_xlabel("Itérations"); ax.set_ylabel("||Ax − b||₂")
        ax.set_title("Convergence des méthodes itératives")
        ax.legend(); ax.grid(True, linestyle=':', alpha=0.4)
        plt.tight_layout(); st.pyplot(fig); plt.close()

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
        ax2.set_title("Temps de calcul par méthode")
        ax2.grid(True, axis='y', linestyle=':', alpha=0.4)
        plt.tight_layout(); st.pyplot(fig2); plt.close()

        # Classement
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
            podium    = sorted(converges, key=lambda s: scores[s])
            medailles = ["🥇", "🥈", "🥉"]
            cols = st.columns(len(podium))
            for idx, sch in enumerate(podium):
                r = converges[sch]
                with cols[idx]:
                    st.metric(f"{medailles[idx]} {sch}",
                              f"{r['nb_iterations']} it.",
                              f"résidu {r['res_finale']:.2e}")
            st.success(f"Meilleur algorithme global : **{podium[0]}**")

        # Étude ε
        if varier_eps:
            st.markdown("---")
            st.subheader("📉 Étude — variation de ε")
            epsilons   = [10**e for e in range(-1, -10, -1)]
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
            plt.tight_layout(); st.pyplot(fig3); plt.close()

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
