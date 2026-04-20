"""
Comparaison des durées d'exécution — Sans SymPy vs Avec SymPy
M2 Génie Informatique 2025-2026 | Analyse Numérique et Applications
"""

import streamlit as st
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import time

# ══════════════════════════════════════════════════════════
#  ALGORITHMES (importés localement pour être autonome)
# ══════════════════════════════════════════════════════════

def construire_sans_sympy(x, y, z0=0.0):
    """Spline quadratique — NumPy (float64)."""
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    n = len(x) - 1
    h = np.zeros(n)
    z = np.zeros(n + 1)
    z[0] = z0
    for i in range(n):
        h[i]   = x[i+1] - x[i]
        z[i+1] = 2.0 * (y[i+1] - y[i]) / h[i] - z[i]
    return z, h


def construire_avec_sympy(x, y, z0=0):
    """Spline quadratique — SymPy (fractions exactes)."""
    n   = len(x) - 1
    x_s = [sp.Rational(v).limit_denominator(10000) for v in x]
    y_s = [sp.Rational(v).limit_denominator(10000) for v in y]
    h   = [sp.Integer(0)] * n
    z   = [sp.Integer(0)] * (n + 1)
    z[0] = sp.Rational(z0).limit_denominator(10000)
    for i in range(n):
        h[i]   = x_s[i+1] - x_s[i]
        z[i+1] = 2 * (y_s[i+1] - y_s[i]) / h[i] - z[i]
    return z, h, x_s, y_s


def mesurer(fn, args, nb_rep):
    """Exécute fn(*args) nb_rep fois et retourne le temps moyen en µs."""
    t0 = time.perf_counter()
    for _ in range(nb_rep):
        fn(*args)
    t1 = time.perf_counter()
    return (t1 - t0) / nb_rep * 1e6


# ══════════════════════════════════════════════════════════
#  INTERFACE
# ══════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Comparaison NumPy vs SymPy",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Comparaison des durées — Sans SymPy vs Avec SymPy")
st.caption("Même algorithme, deux implémentations · M2 Génie Informatique 2025-2026")

st.markdown("""
| | Sans SymPy | Avec SymPy |
|---|---|---|
| Type de valeur | `float64` | `sp.Rational` (fraction exacte) |
| Fichier | `spline_sans_sympy.py` | `spline_avec_sympy.py` |
""")

# ── Sidebar ───────────────────────────────────────────────
st.sidebar.header("⚙️ Paramètres du benchmark")
nb_rep = int(st.sidebar.number_input(
    "Nombre de répétitions", min_value=50, max_value=3000, value=500, step=50
))
st.sidebar.caption("Plus le nombre est élevé, plus la mesure est stable.")

# Nœuds de référence
X_REF = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
Y_REF = [0.0, 0.8, 0.9, 0.1, -0.8, -1.0]

st.info(f"Nœuds de référence : x = {X_REF}   |   y = {Y_REF}")
st.info(f"Chaque algorithme est exécuté **{nb_rep}** fois pour stabiliser la mesure.")

# ── Lancer ────────────────────────────────────────────────
if st.button("▶  Lancer la comparaison", type="primary", use_container_width=True):

    with st.spinner("Calcul en cours…"):

        moy_np = mesurer(construire_sans_sympy, (X_REF, Y_REF, 0.0), nb_rep)
        moy_sp = mesurer(construire_avec_sympy, (X_REF, Y_REF, 0),   nb_rep)
        ratio  = moy_sp / moy_np if moy_np > 0 else float('inf')

    # ── Métriques ─────────────────────────────────────────
    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    c1.metric("Sans SymPy (NumPy)",  f"{moy_np:.4f} µs",  "float64")
    c2.metric("Avec SymPy",          f"{moy_sp:.4f} µs",  "Rational")
    c3.metric("SymPy est plus lent", f"× {ratio:.1f}",    "ratio")
    st.markdown("---")

    # ── Graphe 1 : Bar chart ──────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax1 = axes[0]
    bars = ax1.bar(
        ["Sans SymPy\n(NumPy)", "Avec SymPy"],
        [moy_np, moy_sp],
        color=["#60a5fa", "#a78bfa"],
        width=0.45,
        edgecolor="#e2e8f0",
    )
    for bar, val in zip(bars, [moy_np, moy_sp]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.02,
            f"{val:.4f} µs",
            ha="center", va="bottom", fontsize=11, fontweight="bold"
        )
    ax1.set_ylabel("Durée moyenne par appel (µs)", fontsize=11)
    ax1.set_title(f"Durée moyenne — {nb_rep} répétitions", fontsize=12)
    ax1.grid(True, axis='y', linestyle=':', alpha=0.5)

    # ── Graphe 2 : Durée vs nombre de nœuds ──────────────
    ax2    = axes[1]
    X_BASE = list(range(15))
    Y_BASE = [0, 0.8, 0.9, 0.1, -0.8, -1.0,
               -0.5, 0.3, 0.7, 0.2, 0.5, -0.3, 0.6, 0.1, -0.4]
    sizes  = list(range(3, 13))
    REPS   = 100
    t_np_l, t_sp_l = [], []

    for nb_n in sizes:
        xb = X_BASE[:nb_n]
        yb = Y_BASE[:nb_n]
        t_np_l.append(mesurer(construire_sans_sympy, (xb, yb, 0.0), REPS))
        t_sp_l.append(mesurer(construire_avec_sympy, (xb, yb, 0),   REPS))

    ax2.plot(sizes, t_np_l, color="#60a5fa", marker='o',
             linewidth=2, label="Sans SymPy (NumPy)")
    ax2.plot(sizes, t_sp_l, color="#a78bfa", marker='s',
             linewidth=2, label="Avec SymPy")
    ax2.set_xlabel("Nombre de nœuds", fontsize=11)
    ax2.set_ylabel("Durée moyenne (µs)", fontsize=11)
    ax2.set_title("Évolution selon le nombre de nœuds", fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, linestyle=':', alpha=0.5)

    plt.suptitle("Comparaison des durées d'exécution — Spline Quadratique C¹",
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Tableau récapitulatif ─────────────────────────────
    st.subheader("📋 Tableau récapitulatif")
    df = pd.DataFrame({
        "Implémentation"           : ["Sans SymPy (NumPy)", "Avec SymPy"],
        "Fichier"                  : ["spline_sans_sympy.py", "spline_avec_sympy.py"],
        "Répétitions"              : [nb_rep, nb_rep],
        "Durée moyenne / appel (µs)": [f"{moy_np:.4f}", f"{moy_sp:.4f}"],
        "Type de valeurs"          : ["float64 (approché)", "Rational (exact)"],
        "Précision"                : ["~15 décimales", "Arbitraire (exacte)"],
    })
    st.dataframe(df, use_container_width=True)

    # ── Tableau : durée vs nb nœuds ───────────────────────
    st.subheader("📋 Durée selon le nombre de nœuds")
    df2 = pd.DataFrame({
        "Nœuds"                      : sizes,
        "Sans SymPy (µs)"            : [f"{v:.4f}" for v in t_np_l],
        "Avec SymPy (µs)"            : [f"{v:.4f}" for v in t_sp_l],
        "Ratio (SymPy / Sans SymPy)" : [f"× {s/n:.1f}" for s, n in zip(t_sp_l, t_np_l)],
    })
    st.dataframe(df2, use_container_width=True)

    # ── Analyse ───────────────────────────────────────────
    st.subheader("📝 Analyse")
    st.markdown(f"""
**Résultats pour {len(X_REF)} nœuds ({nb_rep} répétitions) :**

- Sans SymPy (NumPy) : **{moy_np:.4f} µs** par construction
- Avec SymPy : **{moy_sp:.4f} µs** par construction
- SymPy est **{ratio:.0f} fois plus lent** que NumPy

**Pourquoi cette différence ?**

- **Sans SymPy** : NumPy utilise l'arithmétique flottante 64-bit du processeur.
  Les opérations sont exécutées directement en mémoire — très rapide.

- **Avec SymPy** : Chaque valeur est convertie en fraction rationnelle exacte (`sp.Rational`).
  Les opérations (+, /, −) manipulent des fractions symboliques, ce qui demande
  beaucoup plus de calculs que des flottants.

**Conclusion :** NumPy est adapté au calcul numérique courant.
SymPy est utile pour obtenir des expressions exactes et vérifier formellement les résultats.
""")

else:
    st.markdown("### Cliquez sur **▶ Lancer la comparaison** pour démarrer.")

st.markdown("---")
st.caption("M2 Génie Informatique 2025-2026 · Analyse Numérique et Applications")
