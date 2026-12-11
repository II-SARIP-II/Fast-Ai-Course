# Leçon 2 — Data Augmentation en Pratique (`aug_transforms`, `Resize` vs `RandomResizedCrop`)

## Objectifs de la leçon
1. Comprendre simplement ce qu'est le **surapprentissage** (*overfitting*) et comment la **Data Augmentation** le combat.
2. Faire la différence entre `item_tfms` (CPU, image par image) et `batch_tfms` (GPU, sur tout le paquet).
3. Maîtriser le **Presizing** (`Resize` + `aug_transforms`) et savoir choisir entre `Crop`, `Pad` et `Squish`.
4. Configurer `aug_transforms` sans casser la signification de vos images (attention à `do_flip` !).
5. Connaître les paramètres, retours et exemples de chaque fonction de la leçon.

---

## 1. Les notions clés expliquées simplement

### A. Qu'est-ce que le surapprentissage (*Overfitting*) ?
Imaginez un étudiant qui apprend les annales d'un examen **par cœur**, jusqu'à mémoriser l'emplacement d'une tache d'encre sur la feuille :
- Sur les exercices de révision (`train`), il a **100 % de bonnes réponses** (`train_loss` descend vers `0.01`).
- Le jour de l'examen (`valid`), dès qu'une photo est prise un peu plus à gauche, avec un peu moins de lumière ou légèrement penchée, il se trompe (`valid_loss` stagne ou remonte !).

En Deep Learning, un réseau comme `resnet18` contient **11 millions de paramètres**. Si vous n'avez que 120 ou 500 images pour l'entraîner, il est capable de **mémoriser chaque photo individuellement** au lieu d'apprendre ce qu'est vraiment un `3` ou un `7`.

### B. Qu'est-ce que la Data Augmentation ?
Plutôt que d'aller prendre 10 fois plus de photos, la **Data Augmentation** (augmentation de données) fabrique **à la volée**, à chaque nouvelle époque, des variantes légèrement modifiées des mêmes images :
- un peu tournées (`max_rotate`),
- un peu zoomées (`max_zoom`),
- un peu plus claires ou plus sombres (`max_lighting`),
- légèrement déformées en perspective (`max_warp`),
- éventuellement retournées en miroir (`do_flip`).

Résultat : le modèle ne voit jamais exactement deux fois la même image à l'identique. Il est obligé d'apprendre la **forme générale** de l'objet plutôt que les pixels exacts. *(Et aucun nouveau fichier n'est créé sur le disque dur : tout se passe en mémoire vive !)*

### C. `item_tfms` (CPU) vs `batch_tfms` (GPU) : pourquoi deux étapes ?
Un ordinateur traite les images en 2 temps :
1. **`item_tfms` (*Item Transforms*, sur CPU)** : avant de pouvoir empiler 16 ou 32 images dans un seul tenseur PyTorch `(B, 3, H, W)`, toutes ces images doivent **impérativement avoir exactement la même taille** (on ne peut pas empiler une image `800×600` avec une image `300×500`). `item_tfms` s'occupe donc de redimensionner chaque image individuellement juste après sa lecture.
2. **`batch_tfms` (*Batch Transforms*, sur GPU)** : une fois que les images forment un beau tenseur rectangulaire, `fastai` envoie tout le bloc d'un coup sur le GPU (ou le traite en vectorisé) pour appliquer rapidement les rotations, zooms, éclairages et la normalisation.

### D. L'astuce du *Presizing* (pour éviter les images floues et les bords noirs)
Si vous prenez une petite image `64×64`, que vous la tournez de 15°, puis la zoomez, puis la tordez :
- chaque opération recalcule les pixels (ce qui rend l'image **floue**),
- et les coins qui sortent du cadre deviennent des **triangles noirs** vides.

La technique du **Presizing** inventée par `fastai` règle ce double problème en 2 étapes :
1. **Étape 1 (`item_tfms`)** : on redimensionne d'abord à une taille **plus grande** que nécessaire (ex. `Resize(96)` alors qu'on veut du `64×64` à la fin).
2. **Étape 2 (`batch_tfms`)** : `aug_transforms(size=64)` combine mathématiquement toutes les déformations (rotation + zoom + warp) en **une seule opération** sur la grande image `96×96`, puis découpe proprement au format final `64×64` à l'intérieur. Résultat : **image nette** et **zéro bordure noire** !

### E. Est-ce que le jeu de validation est aussi augmenté ?
**Non !** Toutes les transformations aléatoires de `aug_transforms` possèdent en interne un marqueur `split_idx=0` : elles ne s'appliquent **que sur `train`**. Sur `valid`, `fastai` garde uniquement le redimensionnement propre (centré) et la normalisation, afin de mesurer les performances sur des images réelles non déformées.

---

## 2. Fiches détaillées des fonctions de la Leçon 2

---

### 1. `Resize()` et `ResizeMethod`
**À quoi elle sert ?** Redimensionne chaque image à une taille fixe dans `item_tfms`. Elle propose 3 méthodes différentes lorsque l'image d'origine n'a pas les mêmes proportions (ex. rectangulaire vs carrée).

```python
Resize(size, method=ResizeMethod.Crop, pad_mode=PadMode.Reflection, resamples=(Image.BILINEAR, Image.NEAREST))
```
- **Paramètres :**
  - `size` (`int | tuple[int, int]`) : taille visée en pixels (`96` pour `96×96`, ou `(hauteur, largeur)`).
  - `method` (`ResizeMethod`, défaut `ResizeMethod.Crop`) :
    - `ResizeMethod.Crop` : recadre au centre (ou aléatoirement en entraînement) ; garde les proportions mais coupe les bords qui dépassent.
    - `ResizeMethod.Pad` : garde 100 % de l'image sans la couper ni la déformer, en ajoutant des bandes sur les côtés.
    - `ResizeMethod.Squish` : écrase/étire l'image pour qu'elle rentre exactement dans la taille cible (idéal sur des chiffres ou des documents où couper un bord ferait disparaître un morceau important).
  - `pad_mode` (`PadMode`, défaut `PadMode.Reflection`) : si `method=ResizeMethod.Pad`, choisit comment remplir les bandes ajoutées (`Reflection` = effet miroir des bords, `Zeros` = bandes noires).
- **Ce qu'elle retourne :** une transformation `Resize` prête à être passée à `item_tfms=...`.
- **Exemple concret :**
```python
from fastai.vision.all import Resize, ResizeMethod

# Étire chaque image en 96x96 sans rien couper (étape 1 du Presizing)
item_tfm = Resize(96, method=ResizeMethod.Squish)
```

---

### 2. `RandomResizedCrop()`
**À quoi elle sert ?** Alternative à `Resize` pour `item_tfms` : à chaque époque, elle choisit une zone aléatoire de l'image (entre `min_scale` et 100 % de la surface), la découpe et la redimensionne à `size`. Très utile pour habituer le modèle à voir des objets de près ou partiellement cadrés.

```python
RandomResizedCrop(size, min_scale=0.08, ratio=(3/4, 4/3), resamples=(Image.BILINEAR, Image.NEAREST))
```
- **Paramètres :**
  - `size` (`int | tuple`) : taille finale de l'image recadrée (ex. `224`).
  - `min_scale` (`float`, défaut `0.08`) : fraction minimale de la surface d'origine qui peut être découpée. *(Attention : `0.08` est minuscule ! En pratique, gardez souvent `min_scale=0.35` ou `0.5` pour ne pas découper que de l'herbe sans l'animal).*
  - `ratio` (`tuple[float, float]`, défaut `(0.75, 1.33)`) : plage d'étirement largeur/hauteur autorisée lors du recadrage.
- **Ce qu'elle retourne :** une transformation `RandomResizedCrop` utilisable dans `item_tfms`. (En validation, elle effectue automatiquement un recadrage central déterministe).
- **Exemple concret :**
```python
from fastai.vision.all import RandomResizedCrop

# Découpe entre 50% et 100% de l'image puis ramène à 128x128
crop_tfm = RandomResizedCrop(128, min_scale=0.5)
```

---

### 3. `aug_transforms()`
**À quoi elle sert ?** Génère en une seule ligne toute une suite d'augmentations visuelles réalistes optimisées pour s'exécuter sur un batch entier.

```python
aug_transforms(
    mult=1.0,
    do_flip=True,
    flip_vert=False,
    max_rotate=10.0,
    min_zoom=1.0,
    max_zoom=1.1,
    max_lighting=0.2,
    max_warp=0.2,
    p_affine=0.75,
    p_lighting=0.75,
    size=None,
    mode='bilinear',
    pad_mode='reflection',
)
```
- **Paramètres principaux :**
  - `size` (`int | tuple | None`, défaut `None`) : si précisé (ex. `size=64`), ajoute l'étape finale de recadrage `RandomResizedCropGPU` à cette taille (c'est la clé du **Presizing** !).
  - `mult` (`float`, défaut `1.0`) : multiplicateur global d'intensité. Mettre `mult=2.0` double d'un coup la rotation, l'éclairage et le warp.
  - `do_flip` (`bool`, défaut `True`) : retourne horizontalement (effet miroir gauche-droite) avec 50 % de chance. **Passez `do_flip=False` pour les chiffres, lettres, panneaux ou radiographies !**
  - `flip_vert` (`bool`, défaut `False`) : retourne aussi de haut en bas (utile pour des vues satellites ou cellules au microscope, jamais pour des photos classiques).
  - `max_rotate` (`float`, défaut `10.0`) : angle maximal de rotation en degrés (ex. `15.0` tourne aléatoirement entre `-15°` et `+15°`).
  - `min_zoom` / `max_zoom` (`float`, défaut `1.0` / `1.1`) : plage de zoom (`1.15` zoome jusqu'à +15 %).
  - `max_lighting` (`float`, défaut `0.2`) : variation aléatoire de luminosité et de contraste (entre `0` et `1`).
  - `max_warp` (`float`, défaut `0.2`) : déformation de perspective (comme si on penchait la caméra). Mettre `0` si on ne veut aucune distorsion.
  - `p_affine` / `p_lighting` (`float`, défaut `0.75`) : probabilité d'appliquer les déformations géométriques / lumineuses sur une image donnée.
- **Ce qu'elle retourne :** une **liste Python** de transformations (`list[Transform]`). C'est pour cela qu'on utilise l'étoile `*aug_transforms(...)` quand on l'insère dans une liste `[ *aug_transforms(...), Normalize... ]`.
- **Exemple concret :**
```python
from fastai.vision.all import aug_transforms

tfms = aug_transforms(
    size=64,           # Taille finale après Presizing depuis 96x96
    do_flip=False,     # On ne retourne PAS un chiffre '3' en miroir !
    max_rotate=15.0,   # Rotation entre -15° et +15°
    max_zoom=1.15,     # Zoom jusqu'à 1.15x
    max_lighting=0.2,  # Légères variations d'éclairage
)
print(len(tfms), [type(t).__name__ for t in tfms])
# Sortie : liste de transforms dont RandomResizedCropGPU, Rotate, Zoom, Brightness, Contrast...
```

---

### 4. `Normalize.from_stats()` et `imagenet_stats`
**À quoi elle sert ?** Centre et réduit les valeurs des pixels (soustraction de la moyenne, division par l'écart-type) pour qu'elles correspondent exactement à l'échelle numérique vue par `resnet18` lors de son entraînement sur ImageNet.

```python
Normalize.from_stats(mean, std, dim=1, ndim=4, cuda=True)
```
- **Paramètres :**
  - `mean` (`list | tuple | Tensor`) : les 3 moyennes des canaux Rouge, Vert, Bleu.
  - `std` (`list | tuple | Tensor`) : les 3 écarts-types des canaux Rouge, Vert, Bleu.
  - `imagenet_stats` est une constante fournie par `fastai` valant `([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])`. Avec l'astérisque `*imagenet_stats`, Python passe automatiquement les deux éléments comme `mean` et `std`.
- **Ce qu'elle retourne :** une transformation `Normalize` à placer en fin de `batch_tfms`.
- **Exemple concret :**
```python
from fastai.vision.all import Normalize, imagenet_stats

norm_tfm = Normalize.from_stats(*imagenet_stats)
# Utilisé dans batch_tfms=[*aug_transforms(size=64), norm_tfm]
```

---

### 5. `dls.train.show_batch()` (avec `unique=True`)
**À quoi elle sert ?** Affiche une grille d'images exactement telles que le modèle les reçoit après augmentation (en inversant la normalisation pour que les couleurs restent naturelles à l'œil).

```python
dls.train.show_batch(max_n=9, nrows=None, ncols=None, unique=False, figsize=None)
```
- **Paramètres :**
  - `max_n` (`int`, défaut `9`) : nombre maximal d'images à afficher dans la grille.
  - `nrows` / `ncols` (`int | None`) : nombre de lignes / colonnes souhaité.
  - `unique` (`bool`, défaut `False`) : **astuce géniale !** Si `unique=True`, `fastai` prend **une seule image** et l'affiche `max_n` fois avec des augmentations différentes. C'est le meilleur moyen de vérifier d'un coup d'œil si votre rotation ou votre zoom ne défigurent pas l'image !
- **Ce qu'elle retourne :** `None`, mais dessine la grille dans `matplotlib` (sauvegardable avec `plt.savefig(...)`).
- **Exemple concret :**
```python
dls_aug.train.show_batch(max_n=9, unique=True)
plt.savefig("augmented_batch.png", bbox_inches="tight")
plt.close()
```

---

## 3. Sous le capot : inspecter `after_item` et `after_batch`

Dans un `DataLoaders`, vous pouvez toujours vérifier exactement quelles transformations sont exécutées :
- `dls.train.after_item` : affiche la chaîne exécutée sur **CPU** pour chaque image (ex. `Resize` -> `ToTensor`).
- `dls.train.after_batch` : affiche la chaîne exécutée sur le **batch complet** en entraînement (ex. `IntToFloatTensor` -> `RandomResizedCropGPU` -> `AffineCoordTfm` -> `LightingTfm` -> `Normalize`).
- `dls.valid.after_batch` : vous verrez que les transformations aléatoires (`AffineCoordTfm`, `LightingTfm`) ont **disparu** en validation : il ne reste que la conversion en flottants et `Normalize`.

---

## 4. Pièges classiques à éviter

1. **Laisser `do_flip=True` sur des données asymétriques** : sur des chats ou des voitures, un miroir horizontal reste un chat ou une voiture. Sur un chiffre `3`, du texte, une flèche directionnelle ou une radiographie (cœur à gauche vs droite), `do_flip=True` crée des images impossibles ou fausses ! Passez `do_flip=False`.
2. **Oublier `*` devant `aug_transforms(...)` dans une liste** : `aug_transforms(...)` retourne déjà une *liste*. Si vous écrivez `[aug_transforms(...), Normalize...]`, vous aurez une liste imbriquée dans une liste et cela plantera. Écrivez `[*aug_transforms(...), Normalize...]`.
3. **Mettre `min_scale` trop petit dans `RandomResizedCrop`** : avec `0.08`, un recadrage peut ne montrer qu'un coin de ciel bleu tout en gardant l'étiquette `"avion"`. Préférez `0.5` sur des objets centrés.

---

## Exercice pratique
Ouvrez [exercice.py](file:///home/pgougne/Documents/fastAI_lesson/lesson2/exercice.py). Vous allez préparer un petit dataset de `120` images d'entraînement, créer deux `DataLoaders` (un sans augmentation et un avec *Presizing* + `aug_transforms` sans retournement), inspecter `after_item` / `after_batch`, sauvegarder `augmented_batch.png` avec `unique=True`, puis comparer deux modèles `resnet18`.
