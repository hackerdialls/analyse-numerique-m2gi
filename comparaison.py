"""
Comparaison de l'exécution de la Spline Quadratique C1
  — Code sans SymPy  vs  Code avec SymPy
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
#  CODE DE LA SPLINE — SANS SYMPY
# ══════════════════════════════════════════════════════════

def spline_sans_sympy(x, y, z0=0.0):
    """
    Exécution de la spline quadratique C1 SANS SymPy.
    Utilise des listes Python et des opérations flottantes.

    Algorithme (cours) :
        h[i]   = x[i+1] - x[i]
        z[i+1] = 2*(y[i+1]-y[i]) / h[i] - z[i]
    """
    n    = len(x) - 1
    h    = [0.0] * n
    z    = [0.0] * (n + 1)
    z[0] = z0
    for i in range(n):
        h[i]   = x[i+1] - x[i]
        z[i+1] = 2.0 * (y[i+1] - y[i]) / h[i] - z[i]
    return z, h


# ══════════════════════════════════════════════════════════
#  CODE DE LA SPLINE — AVEC SYMPY
# ══════════════════════════════════════════════════════════

def spline_avec_sympy(x, y, z0=0):
    """
    Exécution de la spline quadratique C1 AVEC SymPy.
    Même algorithme, mais chaque valeur est un sp.Rational
    → calculs exacts sur des fractions rationnelles.

    Algorithme (cours) :
        h[i]   = x[i+1] - x[i]          (fraction exacte)
        z[i+1] = 2*(y[i+1]-y[i])/h[i] - z[i]   (fraction exacte)
    """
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


def mesurer_temps(fn, args, nb_rep):
    """Mesure le temps d'exécution moyen de fn(*args) sur nb_rep répétitions."""
    t0 = time.perf_counter()
    for _ in range(nb_rep):
        fn(*args)
    t1 = time.perf_counter()
    return (t1 - t0) / nb_rep   # secondes


# ══════════════════════════════════════════════════════════
#  INTERFACE
# ══════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Comparaison Spline",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Comparaison de l'exécution — Spline Quadratique C¹")
st.caption("Code sans SymPy  vs  Code avec SymPy · M2 Génie Informatique 2025-2026")

st.markdown("""
On exécute **le même algorithme de spline quadratique C¹** de deux façons :

| | Code sans SymPy | Code avec SymPy |
|---|---|---|
| **Fichier** | `spline_sans_sympy.py` | `spline_avec_sympy.py` |
| **Type de données** | Nombres flottants (`float`) | Fractions exactes (`sp.Rational`) |
| **Résultat** | Valeurs approchées | Valeurs exactes |
| **Vitesse** | Rapide | Lente |
""")

# ── Sidebar ───────────────────────────────────────────────
st.sidebar.header("⚙️ Paramètres")
nb_rep = int(st.sidebar.number_input(
    "Nombre de répétitions", min_value=10, max_value=2000, value=200, step=10
))
st.sidebar.caption("Le code est exécuté plusieurs fois pour obtenir une mesure stable.")

# Nœuds de référence (identiques pour les deux codes)
X_REF = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
Y_REF = [0.0, 0.8, 0.9, 0.1, -0.8, -1.0]

st.info(f"Nœuds utilisés (identiques pour les deux) : x = {X_REF}   |   y = {Y_REF}")

# ── Lancer ────────────────────────────────────────────────
if st.button("▶  Lancer la comparaison", type="primary", use_container_width=True):

    with st.spinner("Exécution des deux codes en cours…"):
        t_sans = mesurer_temps(spline_sans_sympy, (X_REF, Y_REF, 0.0), nb_rep)
        t_avec = mesurer_temps(spline_avec_sympy, (X_REF, Y_REF, 0),   nb_rep)
        ratio  = t_avec / t_sans if t_sans > 0 else float('inf')

    # ── Métriques ─────────────────────────────────────────
    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    c1.metric("Sans SymPy",          f"{t_sans:.6f} s")
    c2.metric("Avec SymPy",          f"{t_avec:.6f} s")
    c3.metric("Code avec SymPy est plus lent de", f"× {ratio:.1f}")
    st.markdown("---")

    # ── Graphe 1 : bar chart ──────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax1 = axes[0]
    couleurs = ["#60a5fa", "#a78bfa"]
    labels   = ["Sans SymPy", "Avec SymPy"]
    valeurs  = [t_sans, t_avec]
    bars     = ax1.bar(labels, valeurs, color=couleurs, width=0.45, edgecolor="#e2e8f0")
    for bar, val in zip(bars, valeurs):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.02,
            f"{val:.6f} s",
            ha="center", va="bottom", fontsize=11, fontweight="bold"
        )
    ax1.set_ylabel("Temps d'exécution moyen (s)", fontsize=11)
    ax1.set_title(f"Temps d'exécution de la spline\n({nb_rep} répétitions, {len(X_REF)} nœuds)", fontsize=11)
    ax1.grid(True, axis='y', linestyle=':', alpha=0.5)

    # ── Graphe 2 : évolution selon le nb de nœuds ────────
    ax2    = axes[1]
    X_BASE = list(range(15))
    Y_BASE = [0, 0.8, 0.9, 0.1, -0.8, -1.0,
               -0.5, 0.3, 0.7, 0.2, 0.5, -0.3, 0.6, 0.1, -0.4]
    sizes  = list(range(3, 13))
    REPS   = 50
    t_ss_l, t_as_l = [], []
    for nb_n in sizes:
        xb = X_BASE[:nb_n]
        yb = Y_BASE[:nb_n]
        t_ss_l.append(mesurer_temps(spline_sans_sympy, (xb, yb, 0.0), REPS))
        t_as_l.append(mesurer_temps(spline_avec_sympy, (xb, yb, 0),   REPS))

    ax2.plot(sizes, t_ss_l, color="#60a5fa", marker='o', linewidth=2, label="Sans SymPy")
    ax2.plot(sizes, t_as_l, color="#a78bfa", marker='s', linewidth=2, label="Avec SymPy")
    ax2.set_xlabel("Nombre de nœuds", fontsize=11)
    ax2.set_ylabel("Temps d'exécution moyen (s)", fontsize=11)
    ax2.set_title("Évolution du temps selon le nombre de nœuds", fontsize=11)
    ax2.legend(fontsize=10)
    ax2.grid(True, linestyle=':', alpha=0.5)

    plt.suptitle(
        "Comparaison de l'exécution de la Spline Quadratique C¹\nSans SymPy vs Avec SymPy",
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Tableau récapitulatif ─────────────────────────────
    st.subheader("📋 Tableau récapitulatif")
    df = pd.DataFrame({
        "Code"                          : ["Sans SymPy", "Avec SymPy"],
        "Fichier"                       : ["spline_sans_sympy.py", "spline_avec_sympy.py"],
        "Répétitions"                   : [nb_rep, nb_rep],
        "Temps moyen d'exécution (s)"   : [f"{t_sans:.6f}", f"{t_avec:.6f}"],
        "Type de calcul"                : ["Flottant (approché)", "Fraction exacte"],
    })
    st.dataframe(df, use_container_width=True)

    # ── Tableau : évolution selon nb nœuds ───────────────
    st.subheader("📋 Évolution selon le nombre de nœuds")
    df2 = pd.DataFrame({
        "Nœuds"              : sizes,
        "Sans SymPy (s)"     : [f"{v:.6f}" for v in t_ss_l],
        "Avec SymPy (s)"     : [f"{v:.6f}" for v in t_as_l],
        "Rapport (Avec/Sans)": [f"× {a/s:.1f}" for a, s in zip(t_as_l, t_ss_l)],
    })
    st.dataframe(df2, use_container_width=True)

    # ── Analyse ───────────────────────────────────────────
    st.subheader("📝 Analyse des résultats")
    st.markdown(f"""
**Résultats obtenus ({len(X_REF)} nœuds, {nb_rep} répétitions) :**

- Exécution **sans SymPy** : **{t_sans:.6f} s**
- Exécution **avec SymPy** : **{t_avec:.6f} s**
- Le code avec SymPy est **{ratio:.0f} fois plus lent**

**Explication :**

Le code **sans SymPy** effectue les calculs avec des nombres flottants (`float`) :
les opérations arithmétiques (+, −, ×, ÷) sont traitées directement par le processeur
→ **très rapide**.

Le code **avec SymPy** convertit chaque valeur en fraction rationnelle exacte (`sp.Rational`).
Chaque opération construit une nouvelle fraction symbolique en mémoire, ce qui est
beaucoup plus coûteux en temps de calcul → **beaucoup plus lent**.

**Conclusion :** pour un calcul numérique, le code sans SymPy est préférable.
Le code avec SymPy est utile quand on a besoin de résultats **exacts** (pas d'arrondi)
ou d'**expressions symboliques** (ex: affichage LaTeX des polynômes).
""")

else:
    st.info("Cliquez sur **▶ Lancer la comparaison** pour démarrer.")

st.markdown("---")
st.caption("M2 Génie Informatique 2025-2026 · Analyse Numérique et Applications")
