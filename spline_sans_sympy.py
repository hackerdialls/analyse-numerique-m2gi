"""
Spline Quadratique C1 — Sans SymPy (NumPy)
M2 Génie Informatique 2025-2026 | Analyse Numérique et Applications
"""

import streamlit as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import time

# ══════════════════════════════════════════════════════════
#  ALGORITHME  (cours)
# ══════════════════════════════════════════════════════════

def construire_spline(x, y, z0=0.0):
    """
    Construction de la spline quadratique C1.

    Récurrence :
        h[i]   = x[i+1] - x[i]
        z[i+1] = 2*(y[i+1] - y[i]) / h[i] - z[i]

    Entrées : x, y  (listes), z0 condition libre
    Sorties : z[0..n], h[0..n-1]  (np.array)
    """
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    n = len(x) - 1

    h    = np.zeros(n)
    z    = np.zeros(n + 1)
    z[0] = z0

    for i in range(n):
        h[i]   = x[i + 1] - x[i]
        z[i+1] = 2.0 * (y[i+1] - y[i]) / h[i] - z[i]

    return z, h


def position(x, X):
    """
    Trouve i tel que x[i] <= X < x[i+1]  (boucle while — cours).
    """
    n = len(x) - 1
    i = 0
    while i < n - 1 and X > x[i + 1]:
        i += 1
    return i


def evaluer(x, y, z, h, X):
    """
    S_i(X) = a[i]*dx² + z[i]*dx + y[i]
    avec  dx = X - x[i],  a[i] = (z[i+1]-z[i]) / (2*h[i])
    """
    i  = position(x, X)
    dx = X - x[i]
    a  = 0.5 * (z[i+1] - z[i]) / h[i]
    return a * dx**2 + z[i] * dx + y[i]


# ══════════════════════════════════════════════════════════
#  INTERFACE
# ══════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Spline — Sans SymPy",
    page_icon="🔵",
    layout="wide"
)

st.title("🔵 Spline Quadratique C¹ — Sans SymPy")
st.caption("Implémentation NumPy · M2 Génie Informatique 2025-2026")

# ── Formules ─────────────────────────────────────────────
with st.expander("📖 Algorithme (cours)"):
    st.latex(r"h_i = x_{i+1} - x_i")
    st.latex(r"z_{i+1} = \frac{2(y_{i+1} - y_i)}{h_i} - z_i \qquad z_0 = 0")
    st.latex(r"a_i = \frac{z_{i+1} - z_i}{2\,h_i}")
    st.latex(r"S_i(x) = a_i(x - x_i)^2 + z_i(x - x_i) + y_i")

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

# Validation
if x_vals != sorted(x_vals) or len(set(round(v, 10) for v in x_vals)) != len(x_vals):
    st.error("❌ Les abscisses doivent être strictement croissantes.")
    st.stop()

# ── Calcul ────────────────────────────────────────────────
t_debut = time.perf_counter()
z, h    = construire_spline(x_vals, y_vals, z0)
t_fin   = time.perf_counter()
duree   = (t_fin - t_debut) * 1e6   # µs

n     = len(x_vals) - 1
x_arr = np.array(x_vals)
y_arr = np.array(y_vals)

# ── Métriques ─────────────────────────────────────────────
st.markdown("---")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Nœuds",             nb)
c2.metric("Morceaux",          n)
c3.metric("z₀",                z0)
c4.metric("Durée de calcul",   f"{duree:.4f} µs")
st.markdown("---")

# ── Onglets ───────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📈 Courbe", "🔢 Coefficients", "🔍 Évaluation"])

# ── Courbe ────────────────────────────────────────────────
with tab1:
    fig, ax = plt.subplots(figsize=(10, 5))
    for i in range(n):
        xs  = np.linspace(x_arr[i], x_arr[i+1], 300)
        dx  = xs - x_arr[i]
        a   = 0.5 * (z[i+1] - z[i]) / h[i]
        ys  = a * dx**2 + z[i] * dx + y_arr[i]
        ax.plot(xs, ys, linewidth=2, label=f"$S_{{{i}}}(x)$")
    ax.scatter(x_arr, y_arr, color='red', s=70, zorder=5,
               edgecolors='white', linewidths=1.2, label='Nœuds')
    for xi in x_arr[1:-1]:
        ax.axvline(xi, color='gray', linestyle='--', linewidth=0.7, alpha=0.5)
    ax.set_xlabel("x"); ax.set_ylabel("S(x)")
    ax.set_title("Spline Quadratique C¹ — NumPy (sans SymPy)")
    ax.legend(fontsize=8); ax.grid(True, linestyle=':', alpha=0.4)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ── Coefficients ──────────────────────────────────────────
with tab2:
    st.subheader("Tableau des coefficients")
    st.caption("Calculés avec NumPy (valeurs flottantes float64)")
    df = pd.DataFrame({
        "i"      : list(range(n)),
        "x[i]"   : x_arr[:-1],
        "x[i+1]" : x_arr[1:],
        "h[i]"   : h,
        "z[i]"   : z[:-1],
        "z[i+1]" : z[1:],
        "a[i]"   : 0.5 * (z[1:] - z[:-1]) / h,
    })
    st.dataframe(df.style.format("{:.6f}"), use_container_width=True)

# ── Évaluation ────────────────────────────────────────────
with tab3:
    st.subheader("Évaluation en un point X")
    X_eval = st.slider("Choisir X", float(x_arr[0]), float(x_arr[-1]),
                       float((x_arr[0] + x_arr[-1]) / 2), step=0.01)
    X_c    = min(X_eval, float(x_arr[-1]) - 1e-12)
    S_val  = evaluer(x_vals, y_vals, z.tolist(), h.tolist(), X_c)
    i_pos  = position(x_vals, X_c)

    st.success(f"**S({X_eval:.4f}) = {S_val:.8f}**")
    st.info(f"Morceau i = {i_pos}  →  intervalle [{x_vals[i_pos]:.2g}, {x_vals[i_pos+1]:.2g}]")

    with st.expander("📖 Détail du calcul"):
        dx = X_c - x_vals[i_pos]
        a  = 0.5 * (z[i_pos+1] - z[i_pos]) / h[i_pos]
        st.markdown(f"""
| | Valeur |
|---|---|
| i | {i_pos} |
| dx = X − x[i] | {dx:.6f} |
| a[i] = (z[i+1]−z[i])/(2h[i]) | {a:.6f} |
| a[i] · dx² | {a*dx**2:.6f} |
| z[i] · dx | {z[i_pos]*dx:.6f} |
| y[i] | {y_vals[i_pos]:.6f} |
| **S(X)** | **{S_val:.8f}** |
""")

    st.subheader("Vérification aux nœuds")
    rows = []
    for j in range(len(x_vals)):
        T = x_vals[j] if x_vals[j] < x_vals[-1] else x_vals[j] - 1e-12
        s = evaluer(x_vals, y_vals, z.tolist(), h.tolist(), T)
        rows.append({
            "i"       : j,
            "x[i]"    : x_vals[j],
            "y[i]"    : y_vals[j],
            "S(x[i])" : round(s, 8),
            "erreur"  : abs(s - y_vals[j]),
        })
    st.dataframe(
        pd.DataFrame(rows).style.format({
            "x[i]": "{:.4f}", "y[i]": "{:.4f}",
            "S(x[i])": "{:.8f}", "erreur": "{:.2e}"
        }),
        use_container_width=True,
    )

st.markdown("---")
st.caption("M2 Génie Informatique 2025-2026 · Analyse Numérique et Applications")
