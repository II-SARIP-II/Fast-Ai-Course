# Leçon 4 — Construire un `DataBlock` de Zéro & Déboguer (`summary()`, `show_batch()`)

## Objectifs de la leçon
1. Comprendre l'architecture modulaire du `DataBlock` (`blocks`, `get_items`, `splitter`, `get_y`, `item_tfms`, `batch_tfms`).
2. Écrire des extracteurs sur mesure (`RegexLabeller`, `using_attr`, fonctions personnalisées).
3. Déboguer une pipeline de données avant l'entraînement avec `DataBlock.summary(source)` et `dls.show_batch()`.

---

## 1. Pourquoi maîtriser le `DataBlock` en production ?

Les raccourcis comme `ImageDataLoaders.from_folder()` ne fonctionnent que si vos fichiers sont sagement rangés dans `train/classe/` et `valid/classe/`.
En entreprise, vos données ressemblent rarement à ça :
- Les images sont toutes dans un même dossier S3 et l'étiquette est dans le **nom de fichier** (`Abyssinian_123.jpg`), dans un **DataFrame pandas** ou dans un **fichier JSON**.
- Les données ont des **groupes** (patients médicaux, clients, caméras) : un `RandomSplitter` provoquerait une **fuite de données** (*data leakage*).
- Vous avez des tâches hybrides (image + masque, image + coordonnées, texte + tabulaire).

L'API `DataBlock` est le cœur déclaratif de `fastai` : vous décrivez **quoi** et **comment**, et `fastai` assemble automatiquement `Datasets` puis `DataLoaders`.

---

## 2. Sous le capot : comment un `DataBlock` devient un `DataLoaders`

Quand vous déclarez un `DataBlock(...)` :
```python
dblock = DataBlock(
    blocks=(ImageBlock, CategoryBlock),
    get_items=...,
    splitter=...,
    get_y=...,
    item_tfms=...,
    batch_tfms=...,
)
```
Voici la chaîne exacte exécutée lors de `dls = dblock.dataloaders(source)` :

1. **Collecte (`get_items(source)`)** : produit la liste brute des éléments (chemins `Path`, lignes d'un `DataFrame`, etc.).
2. **Découpage (`splitter(items)`)** : retourne deux listes d'indices `(train_idxs, valid_idxs)`.
   - *Crucial :* `fastai` ajuste le vocabulaire (`Categorize`) **uniquement** sur `train_idxs` pour garantir zéro fuite d'information depuis la validation.
3. **Extraction (`get_x` / `get_y`)** : pour chaque item, extrait l'entrée brute (ici le chemin image) et la cible brute (ici une chaîne de caractères comme `"Abyssinian"`).
4. **`TypeTransform` (défini par `blocks`)** :
   - `ImageBlock` -> `PILImage.create` (ouvre l'image avec PIL).
   - `CategoryBlock` -> `Categorize()` (construit `CategoryMap` = `vocab`, puis convertit `"Abyssinian"` en `TensorCategory(0)`).
5. **`item_tfms` (`after_item`)** : exécuté sur chaque paire `(x, y)` sur CPU (ex. `Resize(160)`, puis `ToTensor()` qui convertit `PILImage` en `TensorImage` `(3, H, W)`).
6. **Collation + `batch_tfms` (`after_batch`)** : empile `B` items avec `torch.stack` (`IntToFloatTensor` divise par `255.0`), puis applique `aug_transforms` et `Normalize` sur GPU.

---

## 3. Déboguer efficacement : `DataBlock.summary()` vs `dls.show_batch()`

> **Précision importante d'API :** dans `fastai v2`, `.summary(source)` est une méthode de **`DataBlock`** (ex. `dblock.summary(path)`), et non de `DataLoaders`, tandis que `.show_batch()` est une méthode de **`DataLoaders`** (`dls.show_batch()`).

### A. `dblock.summary(source)`
Avant même de créer un `Learner`, appelez `dblock.summary(source)` :
- Il trace pas à pas la transformation d'un item individuel (`Setting-up type transforms pipelines`, `Applying item_tfms`).
- Il tente ensuite de construire un **mini-batch complet** (`Building one batch`).
- Si une erreur survient (chemin introuvable, expression régulière qui retourne `None`, images de tailles incompatibles faute de `Resize`), `summary()` affiche exactement à quelle étape la pipeline casse.

### B. `dls.show_batch(max_n=9)`
`summary()` vérifie les **formes et types** ; `show_batch()` vérifie la **sémantique visuelle** en inversant les transformations (`decodes` : dénormalisation ImageNet, `vocab[idx]`). Il permet de repérer en 2 secondes des étiquettes inversées, un `RegexLabeller` mal écrit ou un recadrage trop agressif.

---

## 4. Pièges classiques à éviter

1. **Utiliser `get_files` sans filtrer les extensions sur un dossier mixte** : le dossier `images/` de `URLs.PETS` contient aussi des fichiers `.mat` ! Utilisez toujours `get_image_files` (qui filtre sur les extensions d'images valides).
2. **Oublier `using_attr(..., 'name')` avec `RegexLabeller`** : `get_y` reçoit un objet `pathlib.Path` complet (ex. `/home/.../data/oxford-iiit-pet/images/beagle_12.jpg`). Sans `using_attr(..., 'name')`, votre regex risque de matcher des chiffres présents dans les noms de dossiers parents !
3. **Oublier `seed` dans `RandomSplitter`** : sans `seed=42`, chaque ré-exécution mélange différemment `train` et `valid`, rendant vos comparaisons d'expériences impossibles.

---

## Exercice pratique
Dans `exercice.py`, vous allez construire un `DataBlock` complet sur un sous-ensemble de 4 races de `URLs.PETS` (chiens & chats), extraire la race depuis le nom du fichier via `RegexLabeller`, valider la pipeline avec `dblock.summary()`, sauvegarder `show_batch()` et entraîner un classifieur rapide.
