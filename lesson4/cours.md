# Leçon 4 — Construire un `DataBlock` de Zéro & Déboguer (`summary()`, `show_batch()`)

## Objectifs de la leçon
1. Comprendre pourquoi `ImageDataLoaders.from_folder()` ne suffit plus sur des données réelles.
2. Voir le **`DataBlock`** comme une simple **recette en 6 questions** pour transformer n'importe quel jeu de données en `DataLoaders`.
3. Comprendre ce qu'est une **fuite de données** (*data leakage*) et comment `RandomSplitter` l'évite.
4. Savoir extraire une étiquette depuis un nom de fichier grâce à une **expression régulière** (`RegexLabeller` + `using_attr`).
5. Savoir déboguer sa chaîne de données *avant* l'entraînement avec `dblock.summary()` et `dls.show_batch()`.
6. Connaître chaque fonction et classe de la leçon : paramètres, retour et exemple concret.

---

## 1. Les notions clés expliquées simplement

### A. Pourquoi a-t-on besoin du `DataBlock` ?
Jusqu'ici, nous avons utilisé `ImageDataLoaders.from_folder()`, qui suppose que vos images sont déjà bien rangées dans `train/classe/` et `valid/classe/`.
Dans la vraie vie, ce n'est presque jamais le cas :
- Toutes les images sont souvent en vrac dans un seul dossier, et le nom du fichier contient la réponse (ex. `Abyssinian_123.jpg`, `beagle_42.jpg`).
- Ou bien les étiquettes sont dans un tableau Excel/CSV (`pandas.DataFrame`) ou un fichier JSON.
- Ou encore il y a plusieurs étiquettes par image (Leçon 5), ou des coordonnées à prédire (Leçon 6).

Le **`DataBlock`** est l'outil universel de `fastai` : au lieu d'écrire une usine à gaz de boucles Python à la main, vous répondez simplement à **6 questions claires**, et `fastai` assemble automatiquement la chaîne complète jusqu'aux batches PyTorch.

### B. Les 6 questions d'un `DataBlock`
Imaginez une chaîne de montage d'usine :
1. **`blocks`** : *Quel est le type de l'entrée et le type de la sortie ?* (ex. entrée = une image `ImageBlock`, sortie = une catégorie `CategoryBlock`).
2. **`get_items`** : *Où et comment récupérer la liste brute de tous mes éléments ?* (ex. une fonction qui liste les chemins de fichiers).
3. **`splitter`** : *Comment séparer cette liste en `train` et `valid` ?* (ex. 80 % / 20 % au hasard avec `RandomSplitter`).
4. **`get_y`** (et optionnellement `get_x`) : *Comment lire la réponse (l'étiquette) à partir d'un élément ?* (ex. extraire le mot avant `_123.jpg` dans le nom du fichier).
5. **`item_tfms`** : *Quelle transformation appliquer à chaque élément individuellement sur CPU ?* (ex. `Resize(160)`).
6. **`batch_tfms`** : *Quelles transformations appliquer à un paquet entier sur GPU ?* (ex. `aug_transforms(size=128)` et `Normalize`).

### C. Qu'est-ce qu'une fuite de données (*Data Leakage*) ?
Il y a **fuite de données** quand des informations du jeu de validation (ou de test) « fuient » par erreur dans le jeu d'entraînement : le modèle triche sans le savoir et affiche un score fantastique en laboratoire, puis s'effondre en production.

Deux bonnes pratiques de `DataBlock` vous protègent automatiquement :
- `fastai` sépare d'abord `train` et `valid` via `splitter`, puis construit la liste des classes connues (`vocab`) **uniquement sur `train`**.
- Grâce à `seed=42` dans `RandomSplitter`, le découpage reste identique d'une exécution à l'autre (sinon, si vous comparez deux modèles avec deux découpages différents, l'un peut tomber par chance sur des images plus faciles).

### D. Qu'est-ce qu'une Expression Régulière (*Regex*) comme `r"^(.+)_\d+\.\w+$"` ?
Une **regex** est un petit motif de recherche dans du texte. Décortiquons `r"^(.+)_\d+\.\w+$"` caractère par caractère sur l'exemple `"Abyssinian_123.jpg"` :
- `^` : début du texte.
- `(.+)` : **groupe de capture** (entre parenthèses) qui attrape 1 ou plusieurs caractères quelconques -> ici `"Abyssinian"`. C'est **ce groupe** qui devient l'étiquette !
- `_` : un caractère souligné littéral.
- `\d+` : un ou plusieurs chiffres (`0` à `9`) -> ici `"123"`.
- `\.` : un vrai point (car le point seul signifie « n'importe quel caractère » en regex).
- `\w+` : une ou plusieurs lettres/chiffres (l'extension, ici `"jpg"`).
- `$` : fin du texte.

---

## 2. Fiches détaillées des fonctions et classes de la Leçon 4

---

### 1. `ImageBlock` et `CategoryBlock`
**À quoi ils servent ?** Ce sont des « briques de type » passées à `blocks=(...)` pour dire à `DataBlock` comment convertir les données brutes en tenseurs.
- `ImageBlock(cls=PILImage)` : indique que l'entrée est une image ; `fastai` sait qu'il doit l'ouvrir avec `PILImage.create(chemin)`.
- `CategoryBlock(vocab=None, sort=True, add_na=False)` : indique que la sortie est **une seule classe exclusive** (ex. `"beagle"`). `fastai` construit le dictionnaire `vocab` (ex. `['Abyssinian', 'Bengal', 'beagle', 'pug']`) et transforme chaque nom en entier (`0`, `1`, `2`, `3`) de type `TensorCategory`.
- **Paramètres :** la plupart du temps on écrit simplement `blocks=(ImageBlock, CategoryBlock)` sans paramètres.
  - `vocab` (`list | None`) dans `CategoryBlock` : permet d'imposer manuellement l'ordre et la liste des classes.
- **Ce qu'ils retournent :** des objets `TransformBlock` utilisés uniquement à l'intérieur de `DataBlock(blocks=...)`.
- **Exemple concret :**
```python
from fastai.vision.all import ImageBlock, CategoryBlock

# Entrée = image couleur, Sortie = 1 catégorie parmi N
blocks = (ImageBlock, CategoryBlock)
```

---

### 2. `RandomSplitter()`
**À quoi elle sert ?** Découpe aléatoirement (mais de façon reproductible grâce à `seed`) votre liste d'éléments en deux listes d'indices : entraînement et validation.

```python
RandomSplitter(valid_pct=0.2, seed=None)
```
- **Paramètres :**
  - `valid_pct` (`float`, défaut `0.2`) : proportion réservée à la validation (`0.2` = 20 % pour `valid`, 80 % pour `train`).
  - `seed` (`int | None`, défaut `None`) : graine du générateur aléatoire (ex. `42`). Indispensable pour obtenir exactement le même découpage à chaque lancement.
- **Ce qu'elle retourne :** une fonction de découpage (*splitter*). Quand `DataBlock` l'appelle sur `N` éléments, cette fonction retourne un tuple `(train_idxs, valid_idxs)` contenant deux listes d'indices entiers.
- **Exemple concret :**
```python
from fastai.vision.all import RandomSplitter

splitter = RandomSplitter(valid_pct=0.2, seed=42)
train_idx, valid_idx = splitter(["img0", "img1", "img2", "img3", "img4"])
print("Train:", train_idx, "| Valid:", valid_idx)
# Exemple : Train: [4, 1, 2, 0] | Valid: [3]
```

---

### 3. `RegexLabeller()`
**À quoi elle sert ?** Extrait automatiquement l'étiquette d'un texte (comme un nom de fichier) en utilisant le premier groupe entre parenthèses `(...)` d'une expression régulière.

```python
RegexLabeller(pat, match=False)
```
- **Paramètres :**
  - `pat` (`str`) : le motif regex contenant un groupe `(...)` qui capture l'étiquette.
  - `match` (`bool`, défaut `False`) : si `False`, cherche le motif n'importe où dans la chaîne (`re.search`) ; si `True`, impose que le motif corresponde dès le tout début (`re.match`).
- **Ce qu'elle retourne :** une fonction qui prend une chaîne de caractères (`str`) (ou un `Path` converti en texte) et renvoie la chaîne capturée (`str`).
- **Exemple concret :**
```python
from fastai.vision.all import RegexLabeller

labeller = RegexLabeller(r"^(.+)_\d+\.\w+$")
print(labeller("beagle_12.jpg"))      # Sortie : 'beagle'
print(labeller("Abyssinian_1.jpg"))   # Sortie : 'Abyssinian'
```

---

### 4. `using_attr()`
**À quoi elle sert ?** C'est un petit utilitaire très astucieux de `fastcore` : lorsque `get_items` renvoie des objets `Path` complets (comme `/home/user/data/images/beagle_12.jpg`), si vous donnez directement cet objet à `RegexLabeller`, il va chercher sur *tout le chemin* et pas seulement sur le nom du fichier !
`using_attr(f, 'name')` fabrique une nouvelle fonction qui lit d'abord `.name` sur l'objet (soit `"beagle_12.jpg"`), puis passe ce texte à `f`.

```python
using_attr(f, attr)
```
- **Paramètres :**
  - `f` (`Callable`) : la fonction à appliquer (ex. `RegexLabeller(...)`).
  - `attr` (`str`) : le nom de l'attribut à lire sur l'objet avant d'appeler `f` (sur un `pathlib.Path`, `'name'` donne le nom du fichier avec son extension).
- **Ce qu'elle retourne :** une nouvelle fonction `fn(x)` qui exécute `f(getattr(x, attr))`.
- **Exemple concret :**
```python
from pathlib import Path
from fastai.vision.all import RegexLabeller, using_attr

get_y = using_attr(RegexLabeller(r"^(.+)_\d+\.\w+$"), "name")
p = Path("/dossier/sous_dossier_99/pug_42.jpg")
print(get_y(p))  # Lit p.name ('pug_42.jpg') -> retourne 'pug' !
```

---

### 5. `DataBlock()`
**À quoi elle sert ?** Assemble les 6 pièces de la recette de préparation de données en un plan réutilisable (attention : `DataBlock(...)` ne charge pas encore les images en mémoire ; il décrit juste *comment* le faire).

```python
DataBlock(
    blocks=None,
    dl_type=None,
    getters=None,
    n_inp=None,
    item_tfms=None,
    batch_tfms=None,
    get_items=None,
    splitter=None,
    get_y=None,
    get_x=None,
)
```
- **Paramètres principaux :**
  - `blocks` (`tuple`) : types des entrées et cibles, ex. `(ImageBlock, CategoryBlock)`.
  - `get_items` (`Callable`) : fonction prenant `source` et retournant la liste des items (ex. `get_image_files` ou une fonction maison comme `get_pets_subset`).
  - `splitter` (`Callable`) : fonction qui coupe les items en train/valid (ex. `RandomSplitter(0.2, seed=42)`).
  - `get_x` (`Callable | None`) : comment extraire l'entrée depuis un item. Si `None`, l'item lui-même (ex. le `Path` de l'image) est utilisé directement comme entrée.
  - `get_y` (`Callable | None`) : comment extraire l'étiquette depuis un item.
  - `item_tfms` (`Transform | list | None`) : transformations sur chaque item sur CPU (ex. `Resize(160)`).
  - `batch_tfms` (`Transform | list | None`) : transformations sur chaque batch sur GPU (ex. `[*aug_transforms(size=128), Normalize.from_stats(*imagenet_stats)]`).
- **Ce qu'elle retourne :** un objet `DataBlock` sur lequel on peut ensuite appeler `.summary(source)` et `.dataloaders(source)`.
- **Exemple concret :**
```python
from fastai.vision.all import *

dblock = DataBlock(
    blocks=(ImageBlock, CategoryBlock),
    get_items=get_pets_subset,
    splitter=RandomSplitter(valid_pct=0.2, seed=42),
    get_y=using_attr(RegexLabeller(r"^(.+)_\d+\.\w+$"), "name"),
    item_tfms=Resize(160),
    batch_tfms=[*aug_transforms(size=128), Normalize.from_stats(*imagenet_stats)],
)
```

---

### 6. `dblock.summary()`
**À quoi elle sert ?** C'est le meilleur outil de débogage de `fastai` ! Avant même d'entraîner, il passe **un** exemple puis **un** batch complet dans toutes les étapes de votre `DataBlock` et affiche pas à pas ce qui entre, ce qui sort, et la forme exacte des tenseurs. S'il y a un bug (mauvaise regex, images pas redimensionnées, dossier vide), il vous dit *exactement* à quelle ligne ça casse.

*(Attention : `.summary(source)` s'appelle sur le **`DataBlock`**, pas sur `DataLoaders` !)*

```python
dblock.summary(source, bs=4, show_batch=False)
```
- **Paramètres :**
  - `source` (`Any`) : la source de données passée à `get_items` (ex. `images_dir` ou un `DataFrame`).
  - `bs` (`int`, défaut `4`) : petite taille de batch utilisée pour le test.
  - `show_batch` (`bool`, défaut `False`) : si `True`, appelle aussi `show_batch` à la fin du résumé.
- **Ce qu'elle retourne :** `None`, mais imprime tout le journal de traçage dans la console (`Setting-up type transforms`, `Building one batch`, formes `(4, 3, 128, 128)`, etc.).
- **Exemple concret :**
```python
dblock.summary(images_dir)
# Affiche étape par étape :
# Setting-up type transforms pipelines
# Collecting items from ... -> Found 200 items -> 2 datasets of sizes 160,40
# ...
# Building one batch -> Final sample: (TensorImage(..., shape=(3, 128, 128)), TensorCategory(2))
```

---

### 7. `dblock.dataloaders()`
**À quoi elle sert ?** Exécute concrètement la recette du `DataBlock` sur `source` pour fabriquer l'objet `DataLoaders` prêt à être donné à `vision_learner(...)`.

```python
dblock.dataloaders(source, path='.', bs=64, val_bs=None, shuffle=True, num_workers=..., device=None)
```
- **Paramètres :**
  - `source` (`Any`) : l'argument envoyé à `get_items(source)` (dossier `Path`, `DataFrame`, etc.).
  - `bs` (`int`, défaut `64`) : taille du batch d'entraînement.
  - `num_workers` (`int`) : mettre `0` sur petits scripts CPU pour éviter tout blocage.
  - `device` (`torch.device | None`) : périphérique cible (automatique par défaut).
- **Ce qu'elle retourne :** un objet `DataLoaders` contenant `dls.train`, `dls.valid`, `dls.vocab`, `dls.c`, etc.
- **Exemple concret :**
```python
dls = dblock.dataloaders(images_dir, bs=16, num_workers=0)
print(dls.vocab)  # Sortie : ['Abyssinian', 'Bengal', 'beagle', 'pug']
```

---

### 8. `dls.show_batch()`
**À quoi elle sert ?** Contrairement à `summary()` qui vérifie la *technique* (types et dimensions), `show_batch()` vérifie le **sens humain** : il affiche une grille d'images avec le nom de leur étiquette juste au-dessus. Cela permet de voir en 2 secondes si votre `RegexLabeller` a inversé les étiquettes ou si `Resize` a coupé la tête du chien !

```python
dls.show_batch(max_n=9, nrows=None, ncols=None, figsize=None)
```
- **Paramètres :**
  - `max_n` (`int`, défaut `9`) : nombre d'images à afficher.
  - `nrows` / `ncols` (`int | None`) : disposition en lignes et colonnes (ex. `max_n=8, nrows=2` affiche 2 lignes de 4 images).
- **Ce qu'elle retourne :** `None` (trace la figure dans `matplotlib`, que vous pouvez sauvegarder via `plt.savefig(...)`).
- **Exemple concret :**
```python
dls.show_batch(max_n=8, nrows=2)
plt.savefig("datablock_batch.png", bbox_inches="tight")
plt.close()
```

---

## 3. Sous le capot : l'ordre exact d'exécution dans `DataBlock`

Lorsque vous appelez `dblock.dataloaders(source)`, voici la séquence précise :
1. **`get_items(source)`** récupère la liste brute des items.
2. **`splitter(items)`** crée `(train_idxs, valid_idxs)`.
3. **`get_x` / `get_y`** extraient l'entrée brute (le `Path`) et l'étiquette brute (la chaîne `"Abyssinian"`).
4. **Type Transforms** (définis par `blocks`) :
   - `ImageBlock` -> `PILImage.create` ouvre l'image,
   - `CategoryBlock` -> `Categorize` apprend `vocab` uniquement sur `train`, puis convertit `"Abyssinian"` en `TensorCategory(0)`.
5. **`item_tfms`** (`after_item`) : `Resize(160)` puis `ToTensor` convertit chaque image PIL en tenseur `(3, 160, 160)`.
6. **Collation & `batch_tfms`** (`after_batch`) : `torch.stack` empile `B` images en `(B, 3, 160, 160)`, `IntToFloatTensor` divise les pixels par `255.0`, puis `aug_transforms(size=128)` et `Normalize` s'appliquent sur tout le batch.

---

## 4. Pièges classiques à éviter

1. **Utiliser `get_files` au lieu de `get_image_files`** sur `URLs.PETS` : le dossier `images/` contient aussi des fichiers `.mat` (pas des images !). `get_image_files` filtre automatiquement les vraies images.
2. **Oublier `using_attr(..., 'name')` avec `RegexLabeller`** : si le chemin complet contient des underscores ou des chiffres dans les noms de dossiers parents, la regex risque de capturer le mauvais bout de texte.
3. **Appeler `dls.summary(...)`** : en `fastai v2`, `.summary()` appartient à `DataBlock` (`dblock.summary(images_dir)`), pas à `DataLoaders`.

---

## Exercice pratique
Ouvrez [exercice.py](file:///home/pgougne/Documents/fastAI_lesson/lesson4/exercice.py). Vous allez construire un `DataBlock` complet sur 4 races de chiens et chats issues de `URLs.PETS`, extraire la race depuis le nom de fichier avec `RegexLabeller` + `using_attr`, inspecter le journal de `dblock.summary()`, sauvegarder `dls.show_batch()` et entraîner un classifieur avec `fine_tune`.
