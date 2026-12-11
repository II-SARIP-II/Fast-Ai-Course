# Leçon 6 — Régression sur Images (`PointBlock`, `RegressionBlock`, RMSE / MAE)

## Objectifs de la leçon
1. Comprendre la différence entre **classification** (choisir une étiquette) et **régression** (prédire un nombre continu).
2. Maîtriser la différence cruciale entre **`PointBlock`** (coordonnées `(x, y)` qui bougent avec l'image) et **`RegressionBlock`** (valeurs scalaires qui ne bougent pas).
3. Comprendre comment `y_range=(-1, 1)` aide le modèle grâce à `SigmoidRange`.
4. Comprendre intuitivement les pertes et métriques de régression : **MSE**, **RMSE** et **MAE**.
5. Éviter le piège du **broadcasting** `(B, 2)` vs `(B, 1, 2)` et l'inversion `(x, y)` vs `(row, col)`.
6. Connaître chaque fonction et classe de la leçon : paramètres, retour et exemple concret.

---

## 1. Les notions clés expliquées simplement

### A. Classification vs Régression
- **En classification** (Leçons 0 à 5), la réponse fait partie d'une liste finie : `['3', '7']` ou `['beagle', 'pug']`. Il n'y a pas de « moitié de beagle ».
- **En régression** (cette leçon), on veut prédire **un ou plusieurs nombres continus** :
  - l'âge d'une personne (`34.5` ans),
  - le niveau de remplissage d'une cuve (`72.4 %`),
  - l'angle d'un volant (`-12.3°`),
  - ou la **position `(x, y)`** du nez sur une photo de visage !

La bonne nouvelle, c'est qu'un réseau comme `resnet18` sait faire cela sans presque rien changer : il suffit de remplacer la tête de sortie par `1` neurone (pour prédire 1 nombre) ou `2` neurones (pour prédire `x` et `y`), sans Softmax ni Sigmoid de classification !

### B. `PointBlock` vs `RegressionBlock` : pourquoi deux blocs différents ?
Imaginez que vous vouliez prédire la position du centre d'un visage sur une photo, et que vous appliquiez un **effet miroir horizontal** (`do_flip=True`) pendant la Data Augmentation :
- Le visage qui était à gauche passe à droite !
- Si la cible est déclarée avec **`PointBlock`**, `fastai` sait que `(x, y)` est un **point géométrique sur l'image**. Quand il tourne, zoome ou retourne l'image, il **déplace automatiquement le point cible au bon endroit** !
- En plus, `PointBlock` convertit automatiquement les coordonnées en pixels (ex. `x=80` sur une image de `160` de large) vers l'intervalle **`[-1, 1]`** (où `(-1, -1)` est le coin en haut à gauche, `(0, 0)` le centre exact, et `(1, 1)` le coin en bas à droite).

À l'inverse, imaginez maintenant que vous prédisez **un prix, une température ou un score** (ou ici, une valeur scalaire déjà calculée sans augmentation géométrique) :
- Si vous tournez ou zoomez la photo d'une maison, son prix ne doit *pas* être tourné comme un point !
- On utilise alors **`RegressionBlock`**, qui garde les nombres bruts (`float32`) sans leur appliquer les transformations géométriques.

### C. L'astuce `y_range=(-1, 1)` (`SigmoidRange`)
Par défaut, la dernière couche linéaire d'un modèle peut sortir n'importe quel nombre entre $-\infty$ et $+\infty$ (par exemple `+450.2` ou `-99.0` au tout début de l'entraînement).
Or avec `PointBlock`, toutes nos vraies cibles sont garanties d'être entre **`-1`** et **`+1`** !

Si on passe `y_range=(-1, 1)` à `vision_learner`, `fastai` ajoute automatiquement à la fin du modèle une fonction `SigmoidRange(-1, 1)` qui compresse toute sortie dans `(-1, 1)` :
$$\hat{y} = \text{low} + (\text{high} - \text{low}) \cdot \sigma(z)$$
Le réseau n'a plus besoin de perdre du temps à apprendre qu'il est interdit de sortir de `[-1, 1]` : il converge beaucoup plus vite et plus proprement.

### D. MSE, RMSE et MAE : comment mesure-t-on l'erreur d'un nombre ?
En régression, on ne peut pas utiliser `accuracy` (on ne tombe jamais pile sur `0.2418392` au dix-millionième près !). On mesure **la distance** entre la prédiction $\hat{y}$ et la vraie valeur $y$ :
1. **MAE (*Mean Absolute Error*)** : la moyenne des écarts absolus $|\hat{y} - y|$.
   - *Exemple :* si vous vous trompez de `0.1` sur une image et `0.3` sur une autre, MAE = `(0.1 + 0.3) / 2 = 0.2`. Facile à interpréter !
2. **MSE (*Mean Squared Error*)** : la moyenne des écarts **au carré** $(\hat{y} - y)^2$.
   - *Pourquoi au carré ?* Parce qu'une grosse erreur (ex. `0.8` au carré = `0.64`) est punie beaucoup plus sévèrement qu'une petite erreur (`0.1` au carré = `0.01`), et la courbe est bien lisse pour la descente de gradient.
3. **RMSE (*Root Mean Squared Error*)** : c'est la racine carrée de la MSE ($\sqrt{\text{MSE}}$). Prendre la racine carrée permet de revenir dans la **même unité** que la cible d'origine (comme MAE), tout en restant sensible aux grosses erreurs.

### E. Le piège du *Broadcasting* `(B, 2)` vs `(B, 1, 2)`
En PyTorch, quand deux tenseurs n'ont pas tout à fait la même forme, PyTorch essaie parfois de les « étirer » automatiquement (*broadcasting*) au lieu de lever une erreur :
- La sortie du modèle a pour forme `(B, 2)` (par ex. `16` images × `2` coordonnées `x, y`).
- La cible produite par `PointBlock` a pour forme `(B, 1, 2)` (`16` images × `1` point × `2` coordonnées).
- Si vous faites naïvement `pred - targ`, PyTorch aligne `(16, 2)` avec `(16, 1, 2)` en créant une grille géante **`(16, 16, 2)`** qui compare chaque image avec *toutes* les autres images du batch !
- **`MSELossFlat()`** évite ce piège car il aplatit les tenseurs. Mais pour nos métriques `points_rmse` et `points_mae`, nous devons aplatir manuellement avec `.reshape(-1)` avant de calculer l'erreur !

---

## 2. Fiches détaillées des fonctions et classes de la Leçon 6

---

### 1. `PointBlock()`
**À quoi elle sert ?** Indique au `DataBlock` que la cible est une liste de coordonnées spatiales 2D `(x, y)` (par ex. `tensor([x_px, y_px])`) attachées à l'image. `fastai` normalise automatiquement ces coordonnées dans `[-1, 1]` via `PointScaler` et leur applique les mêmes rotations/flips/crops que l'image.

```python
PointBlock()
```
- **Paramètres :** aucun (s'utilise directement comme classe ou instance dans `blocks=(ImageBlock, PointBlock)`).
- **Ce qu'elle retourne :** un `TransformBlock` qui produit des cibles `TensorPoint` de forme **`(B, n_points, 2)`** (ici `(B, 1, 2)`) en `torch.float32`, bornées dans `[-1, 1]`.
- **Exemple concret :**
```python
from fastai.vision.all import DataBlock, ImageBlock, PointBlock

biwi_db = DataBlock(
    blocks=(ImageBlock, PointBlock),
    ...
)
# Après dataloaders : yb.shape == (16, 1, 2) avec valeurs dans [-1.0, 1.0]
```

---

### 2. `RegressionBlock()`
**À quoi elle sert ?** Indique au `DataBlock` que la cible est un ou plusieurs **nombres continus non spatiaux** (qui ne doivent *pas* être modifiés si l'image subit des transformations).

```python
RegressionBlock(n_out=None)
```
- **Paramètres :**
  - `n_out` (`int | None`, défaut `None`) : nombre de valeurs continues à prédire par image (`n_out=1` pour prédire un seul scalaire, `n_out=3` pour prédire 3 valeurs). Si `None`, `fastai` essaie de le deviner depuis les données.
- **Ce qu'elle retourne :** un `TransformBlock` qui convertit les cibles en `float32` (`TensorBase`). Sur un batch avec `n_out=1`, `yb` a pour forme `(B,)` (ou `(B, 1)` selon le format retourné par `get_y`).
- **Exemple concret :**
```python
from fastai.vision.all import DataBlock, ImageBlock, RegressionBlock

scalar_db = DataBlock(
    blocks=(ImageBlock, RegressionBlock(n_out=1)),
    ...
)
```

---

### 3. `tensor()` *(utilitaire `fastai`)*
**À quoi elle sert ?** Version souple de `torch.tensor(...)` fournie par `fastai` : elle accepte facilement des listes Python, tuples, tableaux NumPy ou scalaires et les convertit proprement en `torch.Tensor`.

```python
tensor(x, *rest, dtype=None, device=None, requires_grad=False)
```
- **Paramètres :**
  - `x` (`Any`) : liste, tuple, tableau NumPy ou nombre à convertir.
  - `dtype` (`torch.dtype | None`) : type forcé si besoin (ex. `torch.float32`).
  - `device` (`torch.device | None`) : périphérique cible.
- **Ce qu'elle retourne :** un `torch.Tensor`.
- **Exemple concret :**
```python
from fastai.vision.all import tensor

# Conversion de coordonnées (row, col) -> (x, y) pour PointBlock
pt = (120, 85)  # row=120 (y), col=85 (x)
xy = tensor([float(pt[1]), float(pt[0])])
print(xy, xy.dtype)  # Sortie : tensor([ 85., 120.]) torch.float32
```

---

### 4. `vision_learner(..., y_range=...)` *(paramètre `y_range`)*
**À quoi il sert ?** En régression, quand on connaît d'avance les bornes minimale et maximale possibles de la cible (ici `[-1, 1]`), passer `y_range=(low, high)` empêche le réseau de prédire des valeurs aberrantes hors limites.

```python
vision_learner(dls, arch, y_range=None, loss_func=None, metrics=None, ...)
```
- **Paramètre `y_range` :**
  - `y_range` (`tuple[float, float] | None`, défaut `None`) : couple `(min, max)`, par exemple `y_range=(-1, 1)`. *(En pratique, `fastai` élargit très légèrement les bornes pour la sigmoïde afin que `-1` et `+1` exacts restent atteignables sans nécessiter un logit infini).*
- **Ce qu'elle retourne :** un `Learner` dont `learn.model[1]` se termine par une couche `SigmoidRange(low, high)`.
- **Exemple concret :**
```python
learn_pts = vision_learner(
    dls_pts,
    resnet18,
    y_range=(-1, 1),
    loss_func=MSELossFlat(),
    metrics=[points_rmse, points_mae],
)
```

---

### 5. `MSELossFlat()` et `L1LossFlat()`
**À quoi elles servent ?** Ce sont les deux fonctions de perte principales pour la régression en `fastai` :
- `MSELossFlat` minimise l'erreur quadratique moyenne (`(pred - targ)²`) : pénalise fort les grosses erreurs.
- `L1LossFlat` minimise l'erreur absolue moyenne (`|pred - targ|`) : plus tolérante aux données aberrantes (*outliers*).

Le suffixe **`Flat`** est fondamental : avant de calculer l'erreur, elles aplatissent `inp` (ex. `(B, 2)`) et `targ` (ex. `(B, 1, 2)`) en vecteurs 1D alignés de longueur `2*B` pour éviter le piège du *broadcasting* !

```python
MSELossFlat(*args, axis=-1, floatify=True, reduction='mean')
L1LossFlat(*args, axis=-1, floatify=True, reduction='mean')
```
- **Paramètres :**
  - `axis` (`int`, défaut `-1`) : axe des caractéristiques.
  - `floatify` (`bool`, défaut `True`) : convertit les cibles en `float32` si besoin.
  - `reduction` (`str`, défaut `'mean'`) : `'mean'` (moyenne), `'sum'` (somme) ou `'none'` (erreur par élément).
- **Ce qu'elles retournent :** une fonction de perte appelable `loss_fn(inp, targ)` qui renvoie un tenseur scalaire.
- **Exemple concret :**
```python
import torch
from fastai.vision.all import MSELossFlat

loss_fn = MSELossFlat()
pred = torch.tensor([[0.0, 0.5], [0.2, -0.2]])          # forme (2, 2)
targ = torch.tensor([[[0.0, 0.0]], [[0.2, 0.2]]])       # forme (2, 1, 2)
print(loss_fn(pred, targ))  # Aplatit proprement et retourne tensor(0.1025)
```

---

### 6. `rmse()`, `mae()`, `F.mse_loss()` et `F.l1_loss()`
**À quoi elles servent ?** Mesurent la performance en régression dans la même unité que la cible :
- **`rmse(inp, targ)`** et **`mae(inp, targ)`** (fournies par `fastai`) fonctionnent directement quand `inp` et `targ` ont des formes compatibles (par exemple avec `RegressionBlock(n_out=1)`, où `inp` et `targ` s'alignent en 1D).
- **`F.mse_loss(inp, targ)`** et **`F.l1_loss(inp, targ)`** (fournies par `torch.nn.functional`) permettent d'écrire des métriques personnalisées sécurisées avec `.reshape(-1)` pour **`PointBlock`** (où `inp` est `(B, 2)` et `targ` est `(B, 1, 2)`).

```python
rmse(inp, targ)
mae(inp, targ)
F.mse_loss(input, target, reduction='mean')
F.l1_loss(input, target, reduction='mean')
```
- **Paramètres :**
  - `inp` / `input` (`Tensor`) : prédictions du modèle.
  - `targ` / `target` (`Tensor`) : vraies valeurs cibles.
- **Ce qu'elles retournent :** un tenseur scalaire (`float32`) >= `0.0` (plus c'est proche de `0.0`, plus les prédictions sont précises).
- **Exemple concret :**
```python
import torch
import torch.nn.functional as F

def points_rmse(inp: torch.Tensor, targ: torch.Tensor) -> torch.Tensor:
    # .reshape(-1) garantit que (B, 2) et (B, 1, 2) deviennent deux vecteurs 1D de taille 2*B
    return F.mse_loss(inp.reshape(-1), targ.reshape(-1)).sqrt()

def points_mae(inp: torch.Tensor, targ: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(inp.reshape(-1), targ.reshape(-1))
```

---

## 3. Pièges classiques à éviter

1. **Inverser `(x, y)` et `(row, col)`** : en Python/NumPy/OpenCV/fastai v1, les coordonnées sont parfois notées `(ligne, colonne)` = `(y, x)`. En `fastai v2`, **`PointBlock` attend `(x, y)` = `(largeur, hauteur)`**. Dans `centers.pkl` de `BIWI_SAMPLE`, les points sont en `(row, col)`, d'où `tensor([float(pt[1]), float(pt[0])])` !
2. **Utiliser `rmse` natif sur `PointBlock` sans aplatir** : entre `(B, 2)` et `(B, 1, 2)`, PyTorch fait du *broadcasting* en `(B, B, 2)` et calcule un score faux. Utilisez `points_rmse` / `points_mae` avec `.reshape(-1)`.
3. **Mettre des rotations ou flips sur `RegressionBlock`** : si vous mettez `aug_transforms()` avec `do_flip=True` sur une cible de `RegressionBlock` qui dépend de la position gauche/droite (comme `x_norm`), l'image sera retournée mais pas le nombre `x_norm` ! C'est pour cela que la Partie B de l'exercice désactive les augmentations géométriques.

---

## Exercice pratique
Ouvrez [exercice.py](file:///home/pgougne/Documents/fastAI_lesson/lesson6/exercice.py). L'exercice comporte deux parties sur le jeu de données `URLs.BIWI_SAMPLE` (visages avec centre connu dans `centers.pkl`) :
1. **Partie A (`PointBlock`)** : prédire le point 2D `(x, y)` du centre du visage avec des augmentations synchronisées, `y_range=(-1, 1)`, `MSELossFlat()` et les métriques sécurisées `points_rmse` / `points_mae`.
2. **Partie B (`RegressionBlock`)** : prédire uniquement la coordonnée horizontale normalisée `x_norm` (un seul nombre scalaire dans `[-1, 1]`) avec `RegressionBlock(n_out=1)`, `MSELossFlat()` et les métriques natives `rmse` / `mae`.
