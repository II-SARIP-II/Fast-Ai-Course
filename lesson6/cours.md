# Leçon 6 — Régression sur Images (`PointBlock`, `RegressionBlock`, RMSE / MAE)

## Objectifs de la leçon
1. Transformer un CNN de classification en modèle de régression continue.
2. Maîtriser la différence entre **`PointBlock`** (coordonnées spatiales 2D synchronisées avec les augmentations) et **`RegressionBlock`** (valeurs scalaires/continues génériques).
3. Utiliser `y_range`, `MSELossFlat` / `L1LossFlat` et les métriques **RMSE** / **MAE**.
4. Éviter le piège classique de *broadcasting* de forme `(B, 2)` vs `(B, 1, 2)`.

---

## 1. Pourquoi la régression sur images en production ?

Toutes les tâches de vision ne consistent pas à choisir une catégorie :
- **Localisation de points clés (*Keypoints*)** : détecter la position `(x, y)` d'un visage, des articulations humaines ou d'un défaut sur une pièce mécanique (`PointBlock`).
- **Estimation continue (`RegressionBlock`)** : prédire l'âge d'une personne, le niveau de remplissage d'un réservoir (0 % à 100 %), l'angle d'un volant de conduite autonome ou la note qualité d'un produit.

---

## 2. Sous le capot : `PointBlock` vs `RegressionBlock`

### A. `PointBlock` : coordonnées spatiales intelligentes
Quand vous passez `blocks=(ImageBlock, PointBlock)` :
1. **`PointScaler()`** (ajouté automatiquement par `PointBlock`) convertit les coordonnées pixels `(x, y)` en coordonnées normalisées dans **`[-1, 1]`** par rapport à la largeur `W` et la hauteur `H` de l'image (`(-1, -1)` en haut à gauche, `(1, 1)` en bas à droite).
2. **`TensorPoint`** marque ces cibles comme géométriques : si `aug_transforms` effectue une rotation, un zoom ou un miroir horizontal sur l'image, **`fastai` applique exactement la même transformation matricielle aux points cibles !**
3. Sur un batch, la cible `yb` a pour forme `(B, n_points, 2)` (soit `(B, 1, 2)` pour un seul point).

### B. `RegressionBlock` : cibles continues non spatiales
Quand vous passez `blocks=(ImageBlock, RegressionBlock)` (ou `RegressionBlock(n_out=1)`) :
- La cible `yb` est convertie en `TensorBase` de flottants `float32` (ex. forme `(B,)` ou `(B, n_out)`).
- Les augmentations géométriques (`flip`, `rotate`, `crop`) **ne modifient pas** la cible (utile pour un prix, un âge ou un score).

### C. L'astuce `y_range=(low, high)` et `SigmoidRange`
Par défaut, la dernière couche `Linear` d'un régresseur peut prédire `[-inf, +inf]`. Si vous savez que vos cibles normalisées sont bornées dans `[-1, 1]` (cas de `PointBlock`), passez `y_range=(-1, 1)` à `vision_learner`.
Sous le capot, `fastai` ajoute une couche **`SigmoidRange(low, high)`** en fin de tête :
$$\hat{y} = \text{low} + (\text{high} - \text{low}) \cdot \sigma(z)$$
Le réseau n'a plus à perdre des époques pour apprendre à rester dans `[-1, 1]`, ce qui stabilise et accélère nettement la convergence.

### D. Pertes et métriques : `MSELossFlat`, `rmse` et `mae`
- **`MSELossFlat()`** : calcule la moyenne des erreurs au carré (`(ŷ - y)²`). Elle pénalise fortement les grosses erreurs aberrantes (*outliers*). Le suffixe `Flat` aplatit les tenseurs pour aligner `(B, 2)` (sortie du modèle) avec `(B, 1, 2)` (cible `TensorPoint`).
- **`L1LossFlat()`** : calcule la valeur absolue (`|ŷ - y|`), plus robuste aux *outliers*.
- **`rmse`** (Root Mean Squared Error, $\sqrt{\text{MSE}}$) et **`mae`** (Mean Absolute Error) : exprimées dans la même unité que la cible.

---

## 3. Pièges classiques à éviter

1. **Le piège du *broadcasting* entre `(B, 2)` et `(B, 1, 2)`** : `MSELossFlat` aplatit les tenseurs, donc `loss(pred, yb)` fonctionne. Mais si vous utilisez naïvement `rmse(pred, yb)` sur un `PointBlock`, `pred` est `(B, 2)` et `yb` est `(B, 1, 2)` : PyTorch tente de *broadcaster* `(B, 2) - (B, 1, 2)` en `(B, B, 2)`, ce qui fausse le calcul ou plante ! Utilisez une fonction wrapper qui fait `.reshape(-1)` sur `inp` et `targ` (ou `MSELossFlat` / métrique aplatie) pour `PointBlock`.
2. **Ordre `(x, y)` vs `(row, col)`** : en Python/NumPy/fastai v1, les coordonnées sont parfois stockées en `(ligne, colonne)` = `(y, x)`. En fastai v2, `PointBlock` attend **`(x, y)`** = `(largeur, hauteur)` !
3. **Régresser une variable non spatiale avec `PointBlock`** : si vous mettez une note ou un angle dans `PointBlock`, les flips aléatoires le corrompront. Utilisez `RegressionBlock`.

---

## Exercice pratique
Dans `exercice.py` :
1. **Partie A (`PointBlock`)** : vous utilisez `URLs.BIWI_SAMPLE` pour prédire le centre `(x, y)` du visage avec `y_range=(-1, 1)` et `MSELossFlat()`, tout en mesurant RMSE et MAE aplatis.
2. **Partie B (`RegressionBlock`)** : vous entraînez un régresseur scalaire (`RegressionBlock(n_out=1)`) à prédire une valeur continue normalisée (la coordonnée horizontale `x_norm`) avec les métriques natives `rmse` et `mae`.
