# Projet — Spline Quadratique C¹
**M2 Génie Informatique 2025-2026 · Analyse Numérique et Applications**

---

## Objectif

Implémenter la **spline quadratique C¹ par morceaux** de deux façons :
1. **Sans SymPy** — calculs avec des nombres flottants (Python / NumPy)
2. **Avec SymPy** — calculs avec des fractions rationnelles exactes

Puis **comparer le temps d'exécution** des deux codes.

---

## Algorithme (cours)

La spline quadratique C¹ est définie sur chaque intervalle $[x_i, x_{i+1}]$ par un polynôme du second degré $S_i(x)$.

### Construction

Étant donné les nœuds $(x_0, y_0), (x_1, y_1), \ldots, (x_n, y_n)$ et la condition libre $z_0 = 0$ :

$$h_i = x_{i+1} - x_i$$

$$z_{i+1} = \frac{2(y_{i+1} - y_i)}{h_i} - z_i \qquad \text{(récurrence)}$$

$$a_i = \frac{z_{i+1} - z_i}{2\,h_i}$$

### Évaluation

Pour un point $X \in [x_i, x_{i+1}]$ :

$$S_i(X) = a_i(X - x_i)^2 + z_i(X - x_i) + y_i$$

---

## Structure du projet

```
Projet/
│
├── spline_sans_sympy.py   # App 1 — Spline codée SANS SymPy (float)
├── spline_avec_sympy.py   # App 2 — Spline codée AVEC SymPy (exact)
├── comparaison.py         # App 3 — Comparaison des temps d'exécution
│
├── requirements.txt       # Dépendances Python
└── README.md              # Ce fichier
```

---

## Description des fichiers

### `spline_sans_sympy.py`
Implémentation de la spline quadratique **sans SymPy**.
- Les calculs utilisent des **nombres flottants** (`float`, NumPy)
- Affiche : courbe, tableau des coefficients, évaluation en un point, vérification aux nœuds
- Mesure le temps d'exécution de la construction

### `spline_avec_sympy.py`
Implémentation de la spline quadratique **avec SymPy**.
- Les calculs utilisent des **fractions rationnelles exactes** (`sp.Rational`)
- Affiche : expressions symboliques (LaTeX), coefficients exacts, évaluation exacte
- Mesure le temps d'exécution de la construction

### `comparaison.py`
Compare le **temps d'exécution** des deux codes.
- Exécute chaque code plusieurs fois (répétitions configurables)
- Affiche un graphique de comparaison
- Analyse l'évolution du temps selon le nombre de nœuds
- Fournit une interprétation des résultats

---

## Lancer les applications

Installer les dépendances :
```bash
pip install -r requirements.txt
```

Lancer chaque application :
```bash
streamlit run spline_sans_sympy.py
streamlit run spline_avec_sympy.py
streamlit run comparaison.py
```

---

## Dépendances

| Bibliothèque | Rôle |
|---|---|
| `streamlit` | Interface web interactive |
| `numpy` | Calculs numériques (tableaux, opérations flottantes) |
| `sympy` | Calcul symbolique exact (fractions, expressions LaTeX) |
| `matplotlib` | Tracé des courbes |
| `pandas` | Affichage des tableaux |

---

## Résultats attendus

| | Sans SymPy | Avec SymPy |
|---|---|---|
| Type de valeur | `float64` (approché, ~15 décimales) | `Rational` (exact) |
| Vitesse | Rapide | Lente (×10 à ×100) |
| Expressions LaTeX | Non | Oui |
| Usage recommandé | Calcul numérique courant | Vérification formelle |

---

## Auteur

**Projet réalisé dans le cadre du cours d'Analyse Numérique et Applications**
M2 Génie Informatique · 2025-2026
