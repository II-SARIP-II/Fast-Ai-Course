# Leçon 5 — Classification Multi-Label (`MultiCategoryBlock`, `BCEWithLogitsLossFlat`)

## Objectifs de la leçon
1. Comprendre la différence fondamentale entre **classification multi-classe** (1 seule étiquette possible) et **classification multi-label** (0, 1 ou plusieurs étiquettes simultanées).
2. Comprendre l'encodage **multi-hot** (`[0., 1., 1., 0., 0.]`) et la différence entre **Softmax** et **Sigmoid**.
3. Construire un `DataBlock` à partir d'un tableau `pandas.DataFrame` avec `MultiCategoryBlock`, `ColSplitter` et `ColReader(..., label_delim=' ')`.
4. Comprendre `BCEWithLogitsLossFlat` et comment ajuster le seuil de décision (`thresh`) avec `accuracy_multi` et `learn.get_preds()`.
5. Connaître chaque fonction et classe de la leçon : paramètres, retour et exemple concret.

---

## 1. Les notions clés expliquées simplement

### A. Multi-classe vs Multi-label : QCM à choix unique vs cases à cocher
C'est l'une des distinctions les plus importantes en Machine Learning :
- **Classification multi-classe (`CategoryBlock`, Leçons 0 à 4)** : c'est un **QCM à une seule réponse**. Une photo de PETS est *soit* un `beagle`, *soit* un `pug`, *soit* un `Bengal`, jamais deux à la fois. Les probabilités doivent donc sommer à `100 %` (grâce à la fonction **Softmax** : si la probabilité de `beagle` monte, celle des autres baisse obligatoirement).
- **Classification multi-label (`MultiCategoryBlock`, cette leçon)** : ce sont des **cases à cocher indépendantes**. Sur une photo, il peut y avoir :
  - un cercle **ET** un carré, en **rouge** -> `['circle', 'red', 'square']`,
  - ou un seul objet,
  - ou même **aucune** des étiquettes connues !

Ici, on ne veut surtout pas que les probabilités somment à `100 %` ! On veut une probabilité **indépendante entre 0 % et 100 %** pour chaque étiquette (ex. `circle: 98 %`, `square: 95 %`, `red: 99 %`, `blue: 2 %`, `triangle: 3 %`).

### B. Comment l'ordinateur code plusieurs étiquettes ? Le *Multi-Hot Encoding*
Si votre vocabulaire contient 5 étiquettes : `['blue', 'circle', 'red', 'square', 'triangle']`, `MultiCategoryBlock` transforme la liste `['circle', 'red']` en un vecteur de `5` zéros et uns en `float32` :
```python
tensor([0., 1., 1., 0., 0.])
#       blue  circle  red   square  triangle
```
Sur un batch de `16` images, la cible `yb` devient donc une matrice de forme **`(16, 5)`** en **`torch.float32`** (alors qu'avec `CategoryBlock`, `yb` avait la forme `(16,)` avec un seul entier par image).

### C. Softmax vs Sigmoid et `BCEWithLogitsLossFlat`
- Pour obtenir des probabilités indépendantes entre `0` et `1` sur chaque sortie $z_k$ du réseau (appelée *logit*, un score brut entre $-\infty$ et $+\infty$), on applique la fonction **Sigmoïde** sur chaque neurone séparément :
  $$\hat{p}_k = \sigma(z_k) = \frac{1}{1 + e^{-z_k}}$$
  Si $z_k = 0$, $\hat{p}_k = 0.5$. Si $z_k$ est très positif (`+5`), $\hat{p}_k \approx 0.99$. Si $z_k$ est très négatif (`-5`), $\hat{p}_k \approx 0.01$.
- Ensuite, pour mesurer l'erreur de chaque case à cocher indépendamment, on utilise l'**Entropie Croisée Binaire** (*Binary Cross-Entropy*, ou **BCE**) : plus le modèle se trompe avec confiance (ex. prédit `0.99` alors que la vraie case vaut `0.`), plus la pénalité explose.

### D. Pourquoi optimiser le seuil (`thresh`) ?
Une fois que le modèle sort `5` probabilités pour une image, comment décider quelles cases sont cochées ?
Par défaut, on dit : *« Si la probabilité dépasse `0.5` (50 %), je coche la case. »*
Mais selon votre problème :
- Si manquer une maladie sur une radio coûte très cher, vous pouvez baisser le seuil à **`0.3`** (plus sensible, quitte à avoir quelques fausses alertes).
- Si vous voulez être ultra sûr avant d'afficher un tag sur un site e-commerce, vous pouvez monter le seuil à **`0.7`**.

On teste plusieurs seuils sur le jeu de **validation** (`preds, targs = learn.get_preds()`) pour voir lequel donne la meilleure performance !

---

## 2. Fiches détaillées des fonctions et classes de la Leçon 5

---

### 1. `MultiCategoryBlock()`
**À quoi elle sert ?** Indique au `DataBlock` que la cible (`y`) est une liste de **0, 1 ou plusieurs étiquettes**, et les convertit automatiquement en tenseurs *multi-hot* (`float32`) de taille `(C,)`.

```python
MultiCategoryBlock(encoded=False, vocab=None, add_na=False)
```
- **Paramètres :**
  - `encoded` (`bool`, défaut `False`) : mettre `True` uniquement si vos données sont déjà encodées en vecteurs de `0`/`1` avant d'entrer dans le `DataBlock`.
  - `vocab` (`list | None`, défaut `None`) : permet de fixer manuellement la liste des étiquettes possibles.
  - `add_na` (`bool`, défaut `False`) : ajoute une classe spéciale `#na#` pour les valeurs manquantes.
- **Ce qu'elle retourne :** un `TransformBlock` à placer dans `DataBlock(blocks=(ImageBlock, MultiCategoryBlock))`.
- **Exemple concret :**
```python
from fastai.vision.all import DataBlock, ImageBlock, MultiCategoryBlock

dblock = DataBlock(
    blocks=(ImageBlock, MultiCategoryBlock),
    ...
)
# yb aura pour forme (bs, nb_etiquettes) et dtype torch.float32
```

---

### 2. `ColSplitter()`
**À quoi elle sert ?** Sépare un `pandas.DataFrame` en `train` et `valid` en lisant simplement une colonne booléenne (`True` / `False`) déjà présente dans le tableau (ici la colonne `'is_valid'`).

```python
ColSplitter(col='is_valid')
```
- **Paramètres :**
  - `col` (`str | int`, défaut `'is_valid'`) : nom (ou indice) de la colonne du `DataFrame`. Les lignes où cette colonne vaut `True` (ou `1`) vont dans `valid` ; les lignes à `False` (ou `0`) vont dans `train`.
- **Ce qu'elle retourne :** une fonction de découpage `(train_idxs, valid_idxs)` utilisable dans `DataBlock(splitter=...)`.
- **Exemple concret :**
```python
from fastai.vision.all import ColSplitter

# Dans df : les lignes avec df['is_valid'] == True iront dans dls.valid
splitter = ColSplitter("is_valid")
```

---

### 3. `ColReader()`
**À quoi elle sert ?** Lit la valeur d'une colonne précise sur une ligne de `DataFrame`, et sait optionnellement lui ajouter un dossier préfixe (`pref`) ou découper une chaîne en plusieurs étiquettes (`label_delim`).

```python
ColReader(cols, pref='', suff='', label_delim=None)
```
- **Paramètres :**
  - `cols` (`str | int | list`) : nom de la colonne à lire (ex. `'fname'` pour l'image, `'labels'` pour les étiquettes).
  - `pref` (`str | Path`, défaut `''`) : préfixe ajouté devant la valeur lue. Indispensable quand le CSV contient `'images/img_000.png'` et qu'il faut reconstruire le chemin complet `'/.../lesson5_multilabel/images/img_000.png'`.
  - `suff` (`str`, défaut `''`) : suffixe ajouté à la fin (ex. `'.jpg'` si le CSV n'a pas mis l'extension).
  - `label_delim` (`str | None`, défaut `None`) : séparateur utilisé pour découper la chaîne en liste d'étiquettes ! Par exemple, avec `label_delim=' '`, `"circle red"` devient `['circle', 'red']`.
- **Ce qu'elle retourne :** une fonction qui extrait et transforme la colonne pour chaque ligne du `DataFrame`.
- **Exemple concret :**
```python
import os
from fastai.vision.all import ColReader

# Pour lire le chemin complet de l'image :
get_x = ColReader("fname", pref=str(work_dir) + os.sep)

# Pour lire "circle red" et obtenir ['circle', 'red'] :
get_y = ColReader("labels", label_delim=" ")
```

---

### 4. `BCEWithLogitsLossFlat()`
**À quoi elle sert ?** C'est la fonction de perte (*loss*) adaptée au multi-label. Elle applique mathématiquement **Sigmoid + Binary Cross-Entropy** de façon numériquement stable (en évitant $\log(0)$), aplatit les tenseurs si besoin, et indique à `learn.get_preds()` d'appliquer `torch.sigmoid` pour renvoyer de vraies probabilités entre `0` et `1`.

```python
BCEWithLogitsLossFlat(*args, axis=-1, floatify=True, thresh=0.5, reduction='mean', ...)
```
- **Paramètres :**
  - `axis` (`int`, défaut `-1`) : axe des classes.
  - `floatify` (`bool`, défaut `True`) : convertit automatiquement les cibles en `float32` si nécessaire.
  - `thresh` (`float`, défaut `0.5`) : seuil utilisé par `.decodes()` (lorsqu'on appelle `learn.predict(...)` pour décider quelles étiquettes afficher).
  - `reduction` (`str`, défaut `'mean'`) : comment agréger les erreurs (`'mean'`, `'sum'` ou `'none'`).
- **Ce qu'elle retourne :** une fonction de perte utilisable dans `vision_learner(..., loss_func=BCEWithLogitsLossFlat())`. *(Note : `fastai` la choisit aussi souvent par défaut avec `MultiCategoryBlock`, mais la passer explicitement garantit le comportement voulu).*
- **Exemple concret :**
```python
from fastai.vision.all import BCEWithLogitsLossFlat, vision_learner, resnet18

learn = vision_learner(
    dls,
    resnet18,
    loss_func=BCEWithLogitsLossFlat(),
    metrics=...,
)
```

---

### 5. `accuracy_multi()` et `functools.partial()`
**À quoi elle sert ?** Calcule le pourcentage de cases à cocher correctement prédites sur l'ensemble du batch (une image avec 5 classes compte 5 décisions binaires).

```python
accuracy_multi(inp, targ, thresh=0.5, sigmoid=True)
```
- **Paramètres :**
  - `inp` (`Tensor`) : prédictions du modèle de forme `(B, C)`.
  - `targ` (`Tensor`) : vraies cibles multi-hot de forme `(B, C)`.
  - `thresh` (`float`, défaut `0.5`) : seuil au-dessus duquel une probabilité est considérée comme `1` (présente).
  - `sigmoid` (`bool`, défaut `True`) :
    - Pendant l'entraînement, le modèle sort des **logits bruts** (non bornés) -> on laisse **`sigmoid=True`** pour qu'`accuracy_multi` applique d'abord `torch.sigmoid(inp)`.
    - Sur le résultat de **`learn.get_preds()`**, `BCEWithLogitsLossFlat` a **déjà** appliqué `sigmoid` ! Il faut donc passer **`sigmoid=False`** si vous appelez `accuracy_multi(preds, targs, thresh=t, sigmoid=False)` (sinon vous appliqueriez la sigmoïde deux fois !).
- **Ce qu'elle retourne :** un tenseur scalaire contenant la précision moyenne entre `0.0` et `1.0`.

**Pourquoi utilise-t-on `partial(accuracy_multi, thresh=0.5)` dans `vision_learner` ?**
`vision_learner` appelle chaque métrique sous la forme `metric(inp, targ)` (sans argument `thresh`). La fonction standard Python `functools.partial(accuracy_multi, thresh=0.5)` permet de créer une nouvelle fonction dont l'argument `thresh=0.5` est déjà « pré-rempli ».
- **Exemple concret :**
```python
from functools import partial
from fastai.vision.all import accuracy_multi

# 1. Pendant l'entraînement (inp = logits -> sigmoid=True par défaut) :
metric_fn = partial(accuracy_multi, thresh=0.5)

# 2. Après learn.get_preds() (preds = déjà des probabilités entre 0 et 1 -> sigmoid=False !) :
acc = float(accuracy_multi(preds, targs, thresh=0.6, sigmoid=False))
```

---

### 6. `learn.get_preds()`
**À quoi elle sert ?** Calcule les prédictions du modèle sur **tout** un jeu de données (par défaut le jeu de validation `ds_idx=1`), en une seule fois et sans calcul de gradient. Contrairement à `learn.predict(img)` qui ne traite qu'*une* image, `get_preds()` renvoie les tenseurs pour tout le dataset afin de pouvoir évaluer des seuils ou des métriques globales.

```python
learn.get_preds(ds_idx=1, dl=None, with_input=False, with_decoded=False, with_loss=False, act=None)
```
- **Paramètres :**
  - `ds_idx` (`int`, défaut `1`) : `0` pour `train`, `1` pour `valid` (défaut).
  - `dl` (`DataLoader | None`) : optionnel, pour prédire sur un `DataLoader` de test externe.
  - `with_input` / `with_decoded` / `with_loss` (`bool`, défaut `False`) : permettent de demander en plus les images d'entrée, les classes décodées ou la perte par exemple.
  - `act` (`Callable | None`) : fonction d'activation à appliquer. Si `None`, `fastai` utilise automatiquement `loss_func.activation` (donc `torch.sigmoid` avec `BCEWithLogitsLossFlat`).
- **Ce qu'elle retourne :** par défaut, un tuple `(preds, targs)` :
  - `preds` (`torch.Tensor`) : tenseur de forme `(N, C)` contenant les **probabilités** dans `[0.0, 1.0]` (ici `48` images de validation × `5` classes).
  - `targs` (`torch.Tensor`) : tenseur de forme `(N, C)` contenant les vraies cibles multi-hot (`0.` ou `1.`).
- **Exemple concret :**
```python
preds, targs = learn.get_preds()
print(preds.shape, preds.min(), preds.max())
# Exemple : torch.Size([48, 5]) tensor(0.0021) tensor(0.9984)

# Test de plusieurs seuils sur validation
for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
    acc = float(accuracy_multi(preds, targs, thresh=t, sigmoid=False))
    print(f"Seuil {t:.1f} -> {acc:.4f}")
```

---

## 3. Pièges classiques à éviter

1. **Passer `metrics=accuracy` au lieu de `accuracy_multi`** : `accuracy` attend une seule classe par image (`argmax`). En multi-label, cela plante ou donne des résultats absurdes. Utilisez `partial(accuracy_multi, thresh=0.5)`.
2. **Oublier `sigmoid=False` après `learn.get_preds()`** : `get_preds()` a *déjà* transformé les logits en probabilités `[0, 1]`. Si vous oubliez `sigmoid=False` dans `accuracy_multi(preds, targs, thresh=t, sigmoid=False)`, `sigmoid(0.0)` vaudra `0.5` et toutes vos probabilités seront comprimées entre `0.5` et `0.73` !
3. **Oublier `label_delim=' '` dans `ColReader`** : sans ce séparateur, `"circle red"` et `"circle blue"` sont considérés comme deux classes entières distinctes au lieu des 3 étiquettes `circle`, `red`, `blue`.
4. **Chercher le meilleur seuil sur le jeu de test final** : optimisez toujours `thresh` sur `valid` (ou par validation croisée), jamais sur vos données de test final.

---

## Exercice pratique
Ouvrez [exercice.py](file:///home/pgougne/Documents/fastAI_lesson/lesson5/exercice.py). Le script génère automatiquement 240 images de formes géométriques colorées (`circle`, `square`, `triangle`, `red`, `blue`) accompagnées d'un fichier `labels.csv`. À vous de construire le `DataBlock` multi-label avec `MultiCategoryBlock`, `ColSplitter` et `ColReader`, d'entraîner le modèle avec `BCEWithLogitsLossFlat()`, puis de balayer les seuils sur `learn.get_preds()` pour trouver le meilleur `thresh`.
