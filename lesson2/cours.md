# Leçon 2 — Data Augmentation en Pratique (`aug_transforms`, `Resize` vs `RandomResizedCrop`)

## Objectifs de la leçon
1. Comprendre la différence fondamentale entre `ItemTransform` (CPU) et `BatchTransform` (GPU).
2. Maîtriser le **Presizing** : `Resize` vs `RandomResizedCrop` (`Crop`, `Pad`, `Squish`).
3. Configurer `aug_transforms` selon les contraintes métier (attention à `do_flip` !).
4. Mesurer l'impact de la Data Augmentation sur le surapprentissage (*overfitting*).

---

## 1. Pourquoi la Data Augmentation est indispensable en production ?

En production, les données annotées coûtent cher. Avec 200 à 2 000 images par classe, un réseau de 11 millions de paramètres comme `resnet18` peut **mémoriser** le jeu d'entraînement par cœur (*overfitting*) :
- La `train_loss` s'effondre vers `0.01`,
- mais la `valid_loss` remonte dès que les images de test ont un angle, un éclairage ou un cadrage légèrement différent.

La Data Augmentation génère à chaque époque de nouvelles variantes plausibles de vos images d'entraînement **à la volée** (sans dupliquer de fichiers sur disque), forçant le modèle à apprendre les invariants géométriques et colorimétriques du problème.

---

## 2. Sous le capot : `ItemTransform` vs `BatchTransform` et Presizing

### A. `item_tfms` (sur CPU, image par image)
Les images d'un dataset réel ont des résolutions variées (ex. `800x600`, `1200x900`). Or `torch.stack` ne peut empiler dans un tenseur `(B, C, H, W)` que des images de dimensions **identiques**.
- **`item_tfms`** s'exécute sur **CPU**, sur chaque objet `PILImage` avant la constitution du batch (`after_item`).
- C'est ici qu'on utilise `Resize(size, method=...)` :
  - `ResizeMethod.Crop` (défaut) : recadre au centre (ou aléatoirement en `train` si `Resize` est utilisé seul).
  - `ResizeMethod.Pad` : ajoute des bordures (noir ou réflexion) pour conserver 100 % du contenu sans déformation.
  - `ResizeMethod.Squish` : étire l'image à la taille cible (utile quand l'objet occupe toute l'image, comme sur des chiffres ou des documents).
- **`RandomResizedCrop(size, min_scale=0.35)`** : découpe à chaque époque une zone aléatoire couvrant entre `min_scale` et 100 % de l'image, puis la redimensionne.

### B. `batch_tfms` (sur GPU, sur tout le batch)
Une fois les images empilées en un tenseur `(B, 3, H, W)`, `batch_tfms` s'exécute directement sur **GPU** (via PyTorch `F.grid_sample`).

**Pourquoi le "Presizing" de `fastai` est génial :**
Si vous appliquez une rotation puis un zoom puis une distorsion (*warp*) séquentiellement, chaque interpolation bilinéaire floute un peu plus l'image et crée des coins noirs vides.
La stratégie **Presizing** de `fastai` procède en 2 temps :
1. **`item_tfms=Resize(large_size)`** (ex. `Resize(96)` ou `460`) sur CPU : amène toutes les images à une taille plus grande que la cible finale.
2. **`batch_tfms=aug_transforms(size=target_size)`** (ex. `size=64` ou `224`) sur GPU : compose mathématiquement toutes les matrices affines (rotation, zoom, symétrie, warp) en **une seule transformation de grille** (`AffineCoordTfm`), puis recadre à `size` en une seule interpolation ! Résultat : zéro bord noir et netteté préservée.

### C. Ce qui se passe sur le jeu de validation
Toutes les transformations aléatoires de `aug_transforms` ont `split_idx=0` : elles sont **automatiquement désactivées** sur `dls.valid` ! En validation, seul le redimensionnement déterministe (crop central) et la normalisation `Normalize` sont appliqués.

---

## 3. Pièges classiques à éviter

1. **Laisser `do_flip=True` sur des données asymétriques** : par défaut, `aug_transforms()` active le retournement horizontal (`do_flip=True`). Sur des chats ou des voitures, c'est parfait. Sur des **chiffres** (`3` retourné devient illisible), du **texte**, des **radiographies thoraciques** (cœur à gauche vs droite) ou des panneaux de signalisation (flèche gauche vs droite), `do_flip=True` détruit la sémantique ! Passez explicitement `do_flip=False`.
2. **`min_scale` trop petit dans `RandomResizedCrop`** : avec `min_scale=0.08`, un crop peut ne contenir que l'arrière-plan (pelouse) tout en conservant l'étiquette `"chien"`. En pratique, gardez `min_scale >= 0.5` sur des objets centrés.
3. **Oublier `Normalize.from_stats(*imagenet_stats)` quand on passe une liste manuelle** : si vous écrivez `batch_tfms=aug_transforms(size=64)`, `vision_learner` ajoutera `Normalize` s'il n'est pas là, mais si vous construisez un `DataBlock` destiné à un modèle PyTorch brut, ajoutez explicitement `Normalize.from_stats(*imagenet_stats)`.

---

## Exercice pratique
Dans `exercice.py`, vous allez entraîner deux modèles sur un petit sous-ensemble de `MNIST_SAMPLE` : un sans augmentation (`Resize` simple) et un avec *Presizing* (`Resize(96)` + `aug_transforms(size=64, do_flip=False, ...)`), inspecter les pipelines `after_item` et `after_batch`, sauvegarder une grille d'images augmentées et comparer leurs courbes.
