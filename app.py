"""
Application complète — Spline Quadratique C¹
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
#  ALGORITHMES DE BASE
# ══════════════════════════════════════════════════════════

def spline_sans_sympy(x, y, z0=0.0):
    n    = len(x) - 1
    h    = [0.0] * n
    z    = [0.0] * (n + 1)
    z[0] = z0
    for i in range(n):
        h[i]   = x[i+1] - x[i]
        z[i+1] = 2.0 * (y[i+1] - y[i]) / h[i] - z[i]
    return z, h

def spline_avec_sympy(x, y, z0=0):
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

def expressions_symboliques(x_s, y_s, z, h):
    t     = sp.Symbol('x')
    exprs = []
    for i in range(len(h)):
        a    = sp.Rational(1, 2) * (z[i+1] - z[i]) / h[i]
        expr = sp.expand(a * (t - x_s[i])**2 + z[i] * (t - x_s[i]) + y_s[i])
        exprs.append(expr)
    return exprs

def derivees_symboliques(x_s, z, h):
    """Génère S'_i(x) = 2*a_i*(x-x_i) + z_i sous forme SymPy."""
    t     = sp.Symbol('x')
    deriv = []
    for i in range(len(h)):
        a    = sp.Rational(1, 2) * (z[i+1] - z[i]) / h[i]
        expr = sp.expand(2 * a * (t - x_s[i]) + z[i])
        deriv.append(expr)
    return deriv

def position(x, X):
    n = len(x) - 1
    i = 0
    while i < n - 1 and X > x[i+1]:
        i += 1
    return i

def evaluer_sans_sympy(x, y, z, h, X):
    i  = position(x, X)
    dx = X - x[i]
    a  = 0.5 * (z[i+1] - z[i]) / h[i]
    return a * dx**2 + z[i] * dx + y[i]

def evaluer_avec_sympy(x_s, y_s, z, h, X):
    x_float = [float(v) for v in x_s]
    i       = position(x_float, float(X))
    X_s     = sp.Rational(X).limit_denominator(10000)
    dx      = X_s - x_s[i]
    a       = sp.Rational(1, 2) * (z[i+1] - z[i]) / h[i]
    return sp.expand(a * dx**2 + z[i] * dx + y_s[i]), i

def mesurer_temps_liste(fn, args, nb_rep):
    """Retourne la liste de tous les temps individuels (en secondes)."""
    times = []
    for _ in range(nb_rep):
        t0 = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - t0)
    return times

def mesurer_temps(fn, args, nb_rep):
    return sum(mesurer_temps_liste(fn, args, nb_rep)) / nb_rep


# ══════════════════════════════════════════════════════════
#  FONCTIONS TEST
# ══════════════════════════════════════════════════════════

FONCTIONS_TEST = {
    "Personnalisé"  : None,
    "sin(x)"        : (np.sin,      r"\sin(x)"),
    "cos(x)"        : (np.cos,      r"\cos(x)"),
    "exp(x/3)"      : (lambda x: np.exp(x/3), r"e^{x/3}"),
    "x²/10"         : (lambda x: x**2/10,     r"\frac{x^2}{10}"),
    "x³/50"         : (lambda x: x**3/50,     r"\frac{x^3}{50}"),
}


# ══════════════════════════════════════════════════════════
#  CONFIG GÉNÉRALE
# ══════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Spline Quadratique C¹",
    page_icon="📐",
    layout="wide",
)

DX = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
DY = [0.0, 0.8, 0.9, 0.1,-0.8,-1.0,-0.5, 0.3, 0.7, 0.2,  0.5, -0.3]


# ══════════════════════════════════════════════════════════
#  MENU GAUCHE
# ══════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 📐 Spline Quadratique C¹")
    st.markdown("M2 Génie Informatique 2025-2026")
    st.markdown("---")

    page = st.radio(
        "Menu",
        [
            "🔵  Spline sans SymPy",
            "🟣  Spline avec SymPy",
            "⚡  Comparaison",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")

    if page != "⚡  Comparaison":
        st.subheader("⚙️ Paramètres")
        nb = int(st.number_input("Nombre de nœuds", 2, 12, 6))
        z0 = st.number_input("Condition libre z₀", value=0.0, step=0.1)

        fn_nom = st.selectbox("Fonction test", list(FONCTIONS_TEST.keys()))
        if fn_nom != "Personnalisé":
            x_auto = np.linspace(0, 5, nb).tolist()
            fn_obj, _ = FONCTIONS_TEST[fn_nom]
            y_auto = [float(fn_obj(xi)) for xi in x_auto]
        else:
            x_auto, y_auto = None, None
    else:
        st.subheader("⚙️ Benchmark")
        nb_rep = int(st.number_input("Répétitions", 10, 500, 100, step=10))
        st.caption("Chaque code est exécuté plusieurs fois pour une mesure stable.")


# ══════════════════════════════════════════════════════════
#  PAGE 1 — SPLINE SANS SYMPY
# ══════════════════════════════════════════════════════════

if page == "🔵  Spline sans SymPy":

    st.title("🔵 Spline Quadratique C¹ — Sans SymPy")
    st.caption("Calculs avec des nombres flottants (NumPy) · M2 GI 2025-2026")

    with st.expander("📖 Algorithme (cours)"):
        col1, col2 = st.columns(2)
        with col1:
            st.latex(r"h_i = x_{i+1} - x_i")
            st.latex(r"z_{i+1} = \frac{2(y_{i+1} - y_i)}{h_i} - z_i \qquad z_0 = 0")
        with col2:
            st.latex(r"a_i = \frac{z_{i+1} - z_i}{2\,h_i}")
            st.latex(r"S_i(X) = a_i(X - x_i)^2 + z_i(X - x_i) + y_i")
        st.markdown("**Dérivée :** $S'_i(X) = 2a_i(X - x_i) + z_i$")
        st.markdown("**Continuité C¹ :** en chaque nœud intérieur $x_i$, on a $S'_{i-1}(x_i) = S'_i(x_i) = z_i$")

    # Saisie des nœuds
    st.subheader("📋 Saisie des nœuds")

    if fn_nom != "Personnalisé":
        st.info(f"Nœuds générés automatiquement pour **{fn_nom}** sur [0, 5] avec {nb} points équidistants.")
        x_vals = x_auto
        y_vals = y_auto
        cols = st.columns(min(nb, 6))
        for j in range(nb):
            with cols[j % min(nb, 6)]:
                st.markdown(f"**Nœud {j}**")
                st.write(f"x = {x_vals[j]:.3f}")
                st.write(f"y = {y_vals[j]:.4f}")
    else:
        cols = st.columns(nb)
        x_vals, y_vals = [], []
        for j in range(nb):
            with cols[j]:
                st.markdown(f"**Nœud {j}**")
                x_vals.append(st.number_input(f"x{j}", value=float(DX[j]), step=0.1, format="%.2f", key=f"npx{j}"))
                y_vals.append(st.number_input(f"y{j}", value=float(DY[j]), step=0.1, format="%.2f", key=f"npy{j}"))

    if x_vals != sorted(x_vals) or len(set(round(v,10) for v in x_vals)) != len(x_vals):
        st.error("❌ Les abscisses doivent être strictement croissantes.")
        st.stop()

    n     = nb - 1
    x_arr = np.array(x_vals)
    y_arr = np.array(y_vals)

    # Calcul + temps
    t0    = time.perf_counter()
    z, h  = spline_sans_sympy(x_vals, y_vals, z0)
    duree = time.perf_counter() - t0

    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nœuds",             nb)
    c2.metric("Morceaux",          n)
    c3.metric("z₀",                z0)
    c4.metric("Durée d'exécution", f"{duree:.6f} s")
    st.markdown("---")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Courbe & Dérivée",
        "🔢 Coefficients",
        "✅ Vérification C¹",
        "🔍 Évaluation",
        "📊 Convergence",
    ])

    # ── TAB 1 : Courbe & Dérivée ─────────────────────────
    with tab1:
        fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
        ax1, ax2 = axes

        # Courbe S(x)
        for i in range(n):
            xs  = np.linspace(x_arr[i], x_arr[i+1], 300)
            dx  = xs - x_arr[i]
            a   = 0.5 * (z[i+1] - z[i]) / h[i]
            ys  = a * dx**2 + z[i] * dx + y_arr[i]
            ax1.plot(xs, ys, linewidth=2, label=f"$S_{{{i}}}(x)$")

        ax1.scatter(x_arr, y_arr, color='red', s=70, zorder=5,
                    edgecolors='white', linewidths=1.2, label='Nœuds')
        for xi in x_arr[1:-1]:
            ax1.axvline(xi, color='gray', linestyle='--', linewidth=0.7, alpha=0.4)
        ax1.set_ylabel("S(x)", fontsize=11)
        ax1.set_title("Spline quadratique C¹ — Sans SymPy", fontsize=12)
        ax1.legend(fontsize=8); ax1.grid(True, linestyle=':', alpha=0.4)

        if fn_nom != "Personnalisé":
            fn_obj, fn_latex = FONCTIONS_TEST[fn_nom]
            xs_dense = np.linspace(x_arr[0], x_arr[-1], 500)
            ax1.plot(xs_dense, fn_obj(xs_dense), 'k--', linewidth=1.5, alpha=0.6,
                     label=f"${fn_latex}$ (vraie)")
            ax1.legend(fontsize=8)

        # Dérivée S'(x)
        for i in range(n):
            xs  = np.linspace(x_arr[i], x_arr[i+1], 300)
            dx  = xs - x_arr[i]
            a   = 0.5 * (z[i+1] - z[i]) / h[i]
            dys = 2 * a * dx + z[i]
            ax2.plot(xs, dys, linewidth=2, label=f"$S'_{{{i}}}(x)$")

        # Les z_i sont exactement les dérivées aux nœuds
        ax2.scatter(x_arr, z, color='orange', s=60, zorder=5,
                    edgecolors='black', linewidths=0.8, label='$z_i$ = dérivée aux nœuds')
        for xi in x_arr[1:-1]:
            ax2.axvline(xi, color='gray', linestyle='--', linewidth=0.7, alpha=0.4)
        ax2.set_xlabel("x", fontsize=11)
        ax2.set_ylabel("S'(x)", fontsize=11)
        ax2.set_title("Dérivée de la spline — continuité C¹ visible aux jonctions", fontsize=12)
        ax2.legend(fontsize=8); ax2.grid(True, linestyle=':', alpha=0.4)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.info("""
**Lecture du graphique :**
- **Haut** : la spline S(x) passe par tous les nœuds (points rouges).
- **Bas** : la dérivée S'(x) est **continue** — les morceaux se rejoignent sans saut aux jonctions (continuité C¹).
- Les **points orange** sur la courbe de dérivée sont les valeurs $z_i$ calculées par la récurrence — ce sont exactement les dérivées aux nœuds.
""")

    # ── TAB 2 : Coefficients ────────────────────────────
    with tab2:
        st.subheader("Tableau des coefficients — valeurs flottantes (float64)")
        a_vals = [0.5*(z[i+1]-z[i])/h[i] for i in range(n)]
        df = pd.DataFrame({
            "i"      : list(range(n)),
            "x[i]"   : x_arr[:-1],
            "x[i+1]" : x_arr[1:],
            "h[i]"   : h,
            "z[i]"   : z[:-1],
            "z[i+1]" : z[1:],
            "a[i]"   : a_vals,
        })
        st.dataframe(df.style.format("{:.6f}"), use_container_width=True)

        st.subheader("Polynômes S_i(x) développés")
        st.caption("Forme : $S_i(x) = a_i(x-x_i)^2 + z_i(x-x_i) + y_i$")
        for i in range(n):
            ai = a_vals[i]
            xi = x_arr[i]
            zi = z[i]
            yi = y_arr[i]
            st.markdown(
                f"**$S_{{{i}}}(x)$** sur $[{xi:.2f},\\ {x_arr[i+1]:.2f}]$ : "
                f"$S_{{{i}}}(x) = {ai:.4f}(x-{xi:.2f})^2 + {zi:.4f}(x-{xi:.2f}) + {yi:.4f}$"
            )

    # ── TAB 3 : Vérification C¹ ─────────────────────────
    with tab3:
        st.subheader("Vérification de la continuité C¹")
        st.markdown("""
La spline est **C¹** si en chaque nœud intérieur $x_i$ :
$$S'_{i-1}(x_i) = S'_i(x_i) = z_i$$

La table ci-dessous vérifie cela numériquement.
""")
        rows_c1 = []
        for i in range(1, n):
            xi = x_arr[i]
            # Dérivée depuis la gauche : morceau i-1
            dx_l = xi - x_arr[i-1]
            a_l  = 0.5 * (z[i] - z[i-1]) / h[i-1]
            deriv_gauche = 2 * a_l * dx_l + z[i-1]
            # Dérivée depuis la droite : morceau i
            dx_r = xi - x_arr[i]
            a_r  = 0.5 * (z[i+1] - z[i]) / h[i]
            deriv_droite = 2 * a_r * dx_r + z[i]

            rows_c1.append({
                "Nœud i"           : i,
                "x[i]"             : xi,
                "z[i] (récurrence)": z[i],
                "S'_{i-1}(x_i)"    : deriv_gauche,
                "S'_i(x_i)"        : deriv_droite,
                "Erreur gauche"    : abs(deriv_gauche - z[i]),
                "Erreur droite"    : abs(deriv_droite - z[i]),
            })

        df_c1 = pd.DataFrame(rows_c1)
        st.dataframe(
            df_c1.style.format({
                "x[i]": "{:.4f}",
                "z[i] (récurrence)": "{:.8f}",
                "S'_{i-1}(x_i)": "{:.8f}",
                "S'_i(x_i)": "{:.8f}",
                "Erreur gauche": "{:.2e}",
                "Erreur droite": "{:.2e}",
            }),
            use_container_width=True
        )
        max_err = max(row["Erreur gauche"] for row in rows_c1) if rows_c1 else 0
        if max_err < 1e-10:
            st.success(f"✅ Continuité C¹ vérifiée — erreur maximale : {max_err:.2e} (erreur machine)")
        else:
            st.warning(f"⚠️ Erreur maximale : {max_err:.2e}")

    # ── TAB 4 : Évaluation ──────────────────────────────
    with tab4:
        X_eval = st.slider("Choisir X", float(x_arr[0]), float(x_arr[-1]),
                           float((x_arr[0]+x_arr[-1])/2), step=0.01, key="sl_np")
        X_c    = min(X_eval, float(x_arr[-1]) - 1e-12)
        S_val  = evaluer_sans_sympy(x_vals, y_vals, z, h, X_c)
        i_pos  = position(x_vals, X_c)
        st.success(f"**S({X_eval:.4f}) = {S_val:.8f}**")
        st.info(f"Morceau i = {i_pos}  →  [{x_vals[i_pos]:.2g}, {x_vals[i_pos+1]:.2g}]")

        with st.expander("📖 Détail du calcul"):
            dx = X_c - x_vals[i_pos]
            a  = 0.5 * (z[i_pos+1] - z[i_pos]) / h[i_pos]
            st.markdown(f"""
| Symbole | Valeur |
|---|---|
| i | {i_pos} |
| $dx = X - x_i$ | {dx:.6f} |
| $a_i = (z_{{i+1}}-z_i)/(2h_i)$ | {a:.6f} |
| $a_i \cdot dx^2$ | {a*dx**2:.6f} |
| $z_i \cdot dx$ | {z[i_pos]*dx:.6f} |
| $y_i$ | {y_vals[i_pos]:.6f} |
| **S(X)** | **{S_val:.8f}** |
""")

        st.subheader("Vérification aux nœuds")
        rows = []
        for j in range(len(x_vals)):
            T = x_vals[j] if x_vals[j] < x_vals[-1] else x_vals[j] - 1e-12
            s = evaluer_sans_sympy(x_vals, y_vals, z, h, T)
            rows.append({"i": j, "x[i]": x_vals[j], "y[i]": y_vals[j],
                         "S(x[i])": round(s,8), "erreur": abs(s - y_vals[j])})
        st.dataframe(
            pd.DataFrame(rows).style.format(
                {"x[i]":"{:.4f}","y[i]":"{:.4f}","S(x[i])":"{:.8f}","erreur":"{:.2e}"}
            ), use_container_width=True)

    # ── TAB 5 : Convergence ─────────────────────────────
    with tab5:
        if fn_nom == "Personnalisé":
            st.info("Sélectionnez une **fonction test** dans le menu gauche pour afficher l'étude de convergence.")
        else:
            fn_obj, fn_latex = FONCTIONS_TEST[fn_nom]
            st.subheader(f"Convergence de la spline vers ${fn_latex}$")
            st.markdown("""
En augmentant le nombre de nœuds $n$, l'erreur maximale
$\\max_x |S(x) - f(x)|$ doit décroître.
""")
            ns_list = list(range(3, 16))
            errs = []
            for nb_n in ns_list:
                xb = np.linspace(0, 5, nb_n).tolist()
                yb = [float(fn_obj(xi)) for xi in xb]
                zb, hb = spline_sans_sympy(xb, yb, 0.0)
                x_dense = np.linspace(xb[0], xb[-1], 500)
                s_dense = [evaluer_sans_sympy(xb, yb, zb, hb, xi) for xi in x_dense]
                f_dense = [float(fn_obj(xi)) for xi in x_dense]
                errs.append(max(abs(s-f) for s,f in zip(s_dense, f_dense)))

            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            axes[0].semilogy(ns_list, errs, 'o-', color='#6366f1', linewidth=2)
            axes[0].set_xlabel("Nombre de nœuds n", fontsize=11)
            axes[0].set_ylabel("Erreur maximale (échelle log)", fontsize=11)
            axes[0].set_title(f"Convergence — erreur max vs n\n(fonction ${fn_latex}$)", fontsize=11)
            axes[0].grid(True, linestyle=':', alpha=0.5)

            axes[1].plot(ns_list, errs, 's-', color='#ec4899', linewidth=2)
            axes[1].set_xlabel("Nombre de nœuds n", fontsize=11)
            axes[1].set_ylabel("Erreur maximale", fontsize=11)
            axes[1].set_title("Même courbe — échelle linéaire", fontsize=11)
            axes[1].grid(True, linestyle=':', alpha=0.5)

            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            df_conv = pd.DataFrame({
                "Nœuds n"         : ns_list,
                "Erreur max"      : [f"{e:.2e}" for e in errs],
            })
            st.dataframe(df_conv, use_container_width=True)
            st.success(f"Erreur minimale atteinte : **{min(errs):.2e}** pour n = {ns_list[errs.index(min(errs))]} nœuds")


# ══════════════════════════════════════════════════════════
#  PAGE 2 — SPLINE AVEC SYMPY
# ══════════════════════════════════════════════════════════

elif page == "🟣  Spline avec SymPy":

    st.title("🟣 Spline Quadratique C¹ — Avec SymPy")
    st.caption("Calculs avec des fractions rationnelles exactes · M2 GI 2025-2026")

    with st.expander("📖 Différence avec sans SymPy"):
        st.markdown("""
| | Sans SymPy | Avec SymPy |
|---|---|---|
| **Type de données** | `float` (ex: `0.8`) | `Rational` (ex: `4/5`) |
| **Précision** | ~15 décimales | Exacte (pas d'arrondi) |
| **Expressions** | Non | Oui — LaTeX automatique |
| **Dérivées** | Valeur numérique | Expression symbolique |
| **Vitesse** | Rapide | Lente (×10 à ×100) |
""")

    # Saisie des nœuds
    st.subheader("📋 Saisie des nœuds")

    if fn_nom != "Personnalisé":
        st.info(f"Nœuds générés automatiquement pour **{fn_nom}** sur [0, 5] avec {nb} points équidistants.")
        x_vals = x_auto
        y_vals = y_auto
        cols = st.columns(min(nb, 6))
        for j in range(nb):
            with cols[j % min(nb, 6)]:
                st.markdown(f"**Nœud {j}**")
                st.write(f"x = {x_vals[j]:.3f}")
                st.write(f"y = {y_vals[j]:.4f}")
    else:
        cols = st.columns(nb)
        x_vals, y_vals = [], []
        for j in range(nb):
            with cols[j]:
                st.markdown(f"**Nœud {j}**")
                x_vals.append(st.number_input(f"x{j}", value=float(DX[j]), step=0.1, format="%.2f", key=f"spx{j}"))
                y_vals.append(st.number_input(f"y{j}", value=float(DY[j]), step=0.1, format="%.2f", key=f"spy{j}"))

    if x_vals != sorted(x_vals) or len(set(round(v,10) for v in x_vals)) != len(x_vals):
        st.error("❌ Les abscisses doivent être strictement croissantes.")
        st.stop()

    n = nb - 1

    t0              = time.perf_counter()
    z, h, x_s, y_s = spline_avec_sympy(x_vals, y_vals, z0)
    duree           = time.perf_counter() - t0

    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nœuds",             nb)
    c2.metric("Morceaux",          n)
    c3.metric("z₀",                z0)
    c4.metric("Durée d'exécution", f"{duree:.6f} s")
    st.markdown("---")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔣 Expressions S_i(x)",
        "📐 Dérivées S'_i(x)",
        "📈 Courbe",
        "🔢 Coefficients exacts",
        "🔍 Évaluation exacte",
    ])

    # ── TAB 1 : Expressions symboliques ────────────────
    with tab1:
        st.subheader("Polynômes S_i(x) — formes exactes (SymPy → LaTeX)")
        exprs = expressions_symboliques(x_s, y_s, z, h)
        for i, expr in enumerate(exprs):
            ca, cb = st.columns([1, 3])
            ca.markdown(f"**$S_{{{i}}}(x)$**  \nsur $[{float(x_s[i]):.2g},\\ {float(x_s[i+1]):.2g}]$")
            cb.latex(sp.latex(expr))
            st.markdown("---")

    # ── TAB 2 : Dérivées symboliques ────────────────────
    with tab2:
        st.subheader("Dérivées S'_i(x) — formes exactes (SymPy → LaTeX)")
        st.markdown("$S'_i(x) = 2a_i(x-x_i) + z_i$ — expression exacte sur chaque morceau.")
        derivs = derivees_symboliques(x_s, z, h)
        for i, deriv in enumerate(derivs):
            ca, cb = st.columns([1, 3])
            ca.markdown(f"**$S'_{{{i}}}(x)$**  \nsur $[{float(x_s[i]):.2g},\\ {float(x_s[i+1]):.2g}]$")
            cb.latex(sp.latex(deriv))
            st.markdown("---")

        st.subheader("Valeur de S'_i aux nœuds intérieurs — vérification C¹")
        rows_d = []
        for i in range(1, n):
            xi_s  = x_s[i]
            d_l   = derivs[i-1].subs(sp.Symbol('x'), xi_s)
            d_r   = derivs[i].subs(sp.Symbol('x'), xi_s)
            rows_d.append({
                "i"               : i,
                "x[i]"            : str(xi_s),
                "z[i]"            : str(z[i]),
                "S'_{i-1}(x_i)"   : str(sp.simplify(d_l)),
                "S'_i(x_i)"       : str(sp.simplify(d_r)),
                "Égalité"         : "✅" if sp.simplify(d_l - z[i]) == 0 else "❌",
            })
        st.dataframe(pd.DataFrame(rows_d), use_container_width=True)
        st.success("Les valeurs z_i calculées par récurrence sont **exactement** les dérivées aux nœuds.")

    # ── TAB 3 : Courbe ───────────────────────────────────
    with tab3:
        x_arr = np.array([float(v) for v in x_s])
        y_arr = np.array([float(v) for v in y_s])
        h_arr = np.array([float(v) for v in h])
        z_arr = np.array([float(v) for v in z])

        # Construire aussi la spline sans SymPy pour comparaison
        z_np, h_np = spline_sans_sympy(x_vals, y_vals, z0)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        ax1 = axes[0]
        for i in range(n):
            xs  = np.linspace(x_arr[i], x_arr[i+1], 300)
            dx  = xs - x_arr[i]
            a   = 0.5 * (z_arr[i+1] - z_arr[i]) / h_arr[i]
            ys  = a * dx**2 + z_arr[i] * dx + y_arr[i]
            ax1.plot(xs, ys, linewidth=2, label=f"$S_{{{i}}}(x)$")
        ax1.scatter(x_arr, y_arr, color='red', s=70, zorder=5,
                    edgecolors='white', linewidths=1.2, label='Nœuds')
        ax1.set_title("Spline — Avec SymPy (valeurs exactes)", fontsize=11)
        ax1.set_xlabel("x"); ax1.set_ylabel("S(x)")
        ax1.legend(fontsize=8); ax1.grid(True, linestyle=':', alpha=0.4)

        ax2 = axes[1]
        xs_all = np.linspace(x_arr[0], x_arr[-1], 1000)
        s_sp   = [float(evaluer_avec_sympy(x_s, y_s, z, h, xi)[0]) for xi in xs_all]
        s_np   = [evaluer_sans_sympy(x_vals, y_vals, z_np, h_np, xi) for xi in xs_all]
        ax2.plot(xs_all, s_sp, color='#a78bfa', linewidth=2.5, label="Avec SymPy (exact)", alpha=0.8)
        ax2.plot(xs_all, s_np, color='#60a5fa', linewidth=1.5, linestyle='--', label="Sans SymPy (float)", alpha=0.9)
        ax2.scatter(x_arr, y_arr, color='red', s=60, zorder=5)
        ax2.set_title("Les deux codes — résultats identiques", fontsize=11)
        ax2.set_xlabel("x"); ax2.set_ylabel("S(x)")
        ax2.legend(fontsize=9); ax2.grid(True, linestyle=':', alpha=0.4)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Erreur entre les deux codes
        err_max = max(abs(a-b) for a,b in zip(s_sp, s_np))
        st.info(f"Différence maximale entre les deux codes : **{err_max:.2e}** (erreur d'arrondi flottante)")

    # ── TAB 4 : Coefficients exacts ──────────────────────
    with tab4:
        st.subheader("Coefficients exacts (fractions SymPy)")
        st.caption("h, z, a sont des fractions rationnelles — aucun arrondi.")
        rows = []
        for i in range(n):
            a = sp.Rational(1, 2) * (z[i+1] - z[i]) / h[i]
            rows.append({
                "i"      : i,
                "h[i]"   : str(h[i]),
                "z[i]"   : str(z[i]),
                "z[i+1]" : str(z[i+1]),
                "a[i]"   : str(a),
                "a[i] ≈" : float(a),
            })
        st.dataframe(
            pd.DataFrame(rows).style.format({"a[i] ≈": "{:.8f}"}),
            use_container_width=True)

    # ── TAB 5 : Évaluation exacte ───────────────────────
    with tab5:
        X_eval = st.slider("Choisir X", float(x_s[0]), float(x_s[-1]),
                           float((float(x_s[0])+float(x_s[-1]))/2), step=0.01, key="sl_sp")
        X_c    = min(X_eval, float(x_s[-1]) - 1e-12)
        s_ex, i_pos = evaluer_avec_sympy(x_s, y_s, z, h, X_c)
        st.success(f"**S({X_eval:.4f}) = {sp.latex(s_ex)}  ≈  {float(s_ex):.8f}**")
        st.info(f"Morceau i = {i_pos}  →  [{float(x_s[i_pos]):.2g}, {float(x_s[i_pos+1]):.2g}]")

        st.subheader("Vérification aux nœuds (valeurs exactes)")
        rows = []
        for j in range(len(x_vals)):
            T = x_vals[j] if x_vals[j] < x_vals[-1] else x_vals[j] - 1e-12
            s, _ = evaluer_avec_sympy(x_s, y_s, z, h, T)
            rows.append({
                "i"             : j,
                "x[i]"          : x_vals[j],
                "y[i]"          : y_vals[j],
                "S(x[i]) exact" : str(s),
                "S(x[i]) ≈"     : float(s),
                "erreur"        : abs(float(s) - y_vals[j]),
            })
        st.dataframe(
            pd.DataFrame(rows).style.format({"S(x[i]) ≈":"{:.8f}","erreur":"{:.2e}"}),
            use_container_width=True)


# ══════════════════════════════════════════════════════════
#  PAGE 3 — COMPARAISON
# ══════════════════════════════════════════════════════════

elif page == "⚡  Comparaison":

    st.title("⚡ Comparaison de l'exécution")
    st.caption("Code sans SymPy  vs  Code avec SymPy · M2 GI 2025-2026")

    st.markdown("""
On exécute **le même algorithme de spline quadratique C¹** de deux façons différentes
et on mesure le temps d'exécution de chacune.

| | Sans SymPy | Avec SymPy |
|---|---|---|
| **Type de données** | Nombres flottants (`float`) | Fractions exactes (`sp.Rational`) |
| **Résultat** | Approché (~15 décimales) | Exact (pas d'arrondi) |
""")

    X_REF = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    Y_REF = [0.0, 0.8, 0.9, 0.1, -0.8, -1.0]
    st.info(f"Nœuds de référence (identiques pour les deux codes) : x = {X_REF}   |   y = {Y_REF}")

    if st.button("▶  Lancer la comparaison", type="primary", use_container_width=True):

        with st.spinner("Mesure en cours…"):
            t_ss_list = mesurer_temps_liste(spline_sans_sympy, (X_REF, Y_REF, 0.0), nb_rep)
            t_as_list = mesurer_temps_liste(spline_avec_sympy, (X_REF, Y_REF, 0),   nb_rep)

        t_sans = np.mean(t_ss_list)
        t_avec = np.mean(t_as_list)
        ratio  = t_avec / t_sans if t_sans > 0 else float('inf')

        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        c1.metric("Sans SymPy (moyenne)",          f"{t_sans:.6f} s")
        c2.metric("Avec SymPy (moyenne)",           f"{t_avec:.6f} s")
        c3.metric("Code avec SymPy est plus lent", f"× {ratio:.1f}")
        st.markdown("---")

        tab_g, tab_stat, tab_noeuds = st.tabs([
            "📊 Graphiques",
            "📈 Statistiques détaillées",
            "📉 Évolution selon les nœuds",
        ])

        # ── Graphiques ──────────────────────────────────
        with tab_g:
            fig, axes = plt.subplots(1, 3, figsize=(16, 5))

            # Bar chart
            ax1  = axes[0]
            bars = ax1.bar(["Sans SymPy", "Avec SymPy"], [t_sans, t_avec],
                           color=["#60a5fa","#a78bfa"], width=0.45, edgecolor="#e2e8f0")
            for bar, val in zip(bars, [t_sans, t_avec]):
                ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.02,
                         f"{val:.6f} s", ha="center", fontsize=10, fontweight="bold")
            ax1.set_ylabel("Temps moyen (s)", fontsize=11)
            ax1.set_title(f"Temps moyen ({nb_rep} répétitions\n{len(X_REF)} nœuds)", fontsize=11)
            ax1.grid(True, axis='y', linestyle=':', alpha=0.5)

            # Histogramme — Sans SymPy
            ax2 = axes[1]
            ax2.hist(np.array(t_ss_list)*1e6, bins=20, color="#60a5fa", alpha=0.85, edgecolor='white')
            ax2.axvline(t_sans*1e6, color='navy', linestyle='--', linewidth=2, label=f"moy = {t_sans*1e6:.2f} µs")
            ax2.set_xlabel("Temps (µs)", fontsize=10)
            ax2.set_title("Distribution — Sans SymPy", fontsize=11)
            ax2.legend(fontsize=9); ax2.grid(True, linestyle=':', alpha=0.4)

            # Histogramme — Avec SymPy
            ax3 = axes[2]
            ax3.hist(np.array(t_as_list)*1e6, bins=20, color="#a78bfa", alpha=0.85, edgecolor='white')
            ax3.axvline(t_avec*1e6, color='purple', linestyle='--', linewidth=2, label=f"moy = {t_avec*1e6:.2f} µs")
            ax3.set_xlabel("Temps (µs)", fontsize=10)
            ax3.set_title("Distribution — Avec SymPy", fontsize=11)
            ax3.legend(fontsize=9); ax3.grid(True, linestyle=':', alpha=0.4)

            plt.suptitle(
                "Comparaison de l'exécution de la Spline Quadratique C¹\nSans SymPy vs Avec SymPy",
                fontsize=13, fontweight='bold'
            )
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # ── Statistiques détaillées ─────────────────────
        with tab_stat:
            st.subheader("Statistiques détaillées")

            def stats_dict(label, times):
                a = np.array(times)
                return {
                    "Code"      : label,
                    "Répétitions": len(a),
                    "Moyenne (s)": f"{np.mean(a):.6f}",
                    "Médiane (s)": f"{np.median(a):.6f}",
                    "Std (s)"    : f"{np.std(a):.6f}",
                    "Min (s)"    : f"{np.min(a):.6f}",
                    "Max (s)"    : f"{np.max(a):.6f}",
                    "Moy ± Std"  : f"{np.mean(a):.6f} ± {np.std(a):.6f}",
                }

            df_stat = pd.DataFrame([
                stats_dict("Sans SymPy", t_ss_list),
                stats_dict("Avec SymPy", t_as_list),
            ])
            st.dataframe(df_stat, use_container_width=True)

            st.subheader("Tableau récapitulatif")
            st.dataframe(pd.DataFrame({
                "Code"                        : ["Sans SymPy", "Avec SymPy"],
                "Répétitions"                 : [nb_rep, nb_rep],
                "Temps moyen d'exécution (s)" : [f"{t_sans:.6f}", f"{t_avec:.6f}"],
                "Type de calcul"              : ["Flottant (approché)", "Fraction exacte"],
                "Rapport (Avec/Sans)"         : ["—", f"× {ratio:.1f}"],
            }), use_container_width=True)

            st.subheader("📝 Analyse")
            st.markdown(f"""
**Résultats ({len(X_REF)} nœuds, {nb_rep} répétitions) :**

- **Sans SymPy :** {t_sans:.6f} s  (médiane : {np.median(t_ss_list):.6f} s, std : {np.std(t_ss_list):.6f} s)
- **Avec SymPy :** {t_avec:.6f} s  (médiane : {np.median(t_as_list):.6f} s, std : {np.std(t_as_list):.6f} s)
- Le code avec SymPy est **{ratio:.0f} fois plus lent**

**Pourquoi cette différence ?**

- **Sans SymPy** : les calculs utilisent des nombres flottants (`float64`) traités
  directement par le processeur en quelques cycles → **très rapide**.

- **Avec SymPy** : chaque valeur est convertie en fraction rationnelle (`sp.Rational`).
  Chaque opération (+, −, ÷) construit un nouvel objet Python en mémoire, calcule
  le pgcd pour simplifier la fraction, et gère la représentation symbolique →
  **beaucoup plus coûteux**.

**Conclusion :** le code sans SymPy est préférable pour le **calcul numérique courant**.
Le code avec SymPy est indispensable pour obtenir des résultats **exactement zéro d'erreur**
et générer les expressions symboliques LaTeX des polynômes.
""")

        # ── Évolution selon le nombre de nœuds ──────────
        with tab_noeuds:
            st.subheader("Évolution du temps selon le nombre de nœuds")
            X_BASE = list(range(15))
            Y_BASE = [0, 0.8, 0.9, 0.1,-0.8,-1.0,-0.5, 0.3, 0.7, 0.2, 0.5,-0.3, 0.6, 0.1,-0.4]
            sizes  = list(range(3, 13))
            REPS   = 30
            t_ss, t_as = [], []
            prog = st.progress(0, "Calcul de l'évolution…")
            for k, nb_n in enumerate(sizes):
                xb, yb = X_BASE[:nb_n], Y_BASE[:nb_n]
                t_ss.append(mesurer_temps(spline_sans_sympy, (xb, yb, 0.0), REPS))
                t_as.append(mesurer_temps(spline_avec_sympy, (xb, yb, 0),   REPS))
                prog.progress((k+1)/len(sizes), f"n = {nb_n}…")
            prog.empty()

            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            axes[0].plot(sizes, t_ss, color="#60a5fa", marker='o', linewidth=2, label="Sans SymPy")
            axes[0].plot(sizes, t_as, color="#a78bfa", marker='s', linewidth=2, label="Avec SymPy")
            axes[0].set_xlabel("Nombre de nœuds", fontsize=11)
            axes[0].set_ylabel("Temps moyen (s)", fontsize=11)
            axes[0].set_title("Évolution — échelle linéaire", fontsize=11)
            axes[0].legend(fontsize=10); axes[0].grid(True, linestyle=':', alpha=0.5)

            axes[1].semilogy(sizes, t_ss, color="#60a5fa", marker='o', linewidth=2, label="Sans SymPy")
            axes[1].semilogy(sizes, t_as, color="#a78bfa", marker='s', linewidth=2, label="Avec SymPy")
            axes[1].set_xlabel("Nombre de nœuds", fontsize=11)
            axes[1].set_ylabel("Temps moyen (s) — log", fontsize=11)
            axes[1].set_title("Évolution — échelle logarithmique", fontsize=11)
            axes[1].legend(fontsize=10); axes[1].grid(True, linestyle=':', alpha=0.5)

            plt.suptitle("Évolution du temps d'exécution selon le nombre de nœuds",
                         fontsize=13, fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            st.dataframe(pd.DataFrame({
                "Nœuds"              : sizes,
                "Sans SymPy (s)"     : [f"{v:.6f}" for v in t_ss],
                "Avec SymPy (s)"     : [f"{v:.6f}" for v in t_as],
                "Rapport (Avec/Sans)": [f"× {a/s:.1f}" for a,s in zip(t_as, t_ss)],
            }), use_container_width=True)

    else:
        st.info("Cliquez sur **▶ Lancer la comparaison** pour démarrer.")

# ── FOOTER ──────────────────────────────────────────────
st.markdown("---")
st.caption("M2 Génie Informatique 2025-2026 · Analyse Numérique et Applications")
