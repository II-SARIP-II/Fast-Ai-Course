# Leçon 0 — Installation, Matériel & Premier Classifieur (`vision_learner`)

## Objectifs de la leçon
1. Vérifier votre environnement Python, PyTorch et la disponibilité GPU/CPU.
2. Charger un jeu de données d'images avec `ImageDataLoaders.from_folder`.
3. Entraîner un premier classifieur par *Transfer Learning* avec `vision_learner` et `resnet18`.
4. Comprendre l'anatomie exacte d'un `Learner` `fastai` et ce qui se passe au niveau des tenseurs PyTorch.

---

## 1. Pourquoi utiliser `vision_learner` en production ?

Dans l'industrie, on entraîne rarement un réseau de neurones convolutif (CNN) *from scratch* (à partir de poids aléatoires), sauf si l'on dispose de millions d'images très spécifiques (ex. imagerie satellitaire multi-spectrale ou médicale brute).

En production, on démarre presque toujours par une **baseline par Transfer Learning** :
- **Rapidité de mise en production** : en quelques minutes, on obtient une référence solide sur laquelle itérer.
- **Efficacité sur petits datasets** : un modèle pré-entraîné sur ImageNet (1,2 million d'images) sait déjà détecter des bords, textures, formes géométriques et objets complexes.
- **Moins de coût énergétique et matériel** : pas besoin d'un cluster de GPU pour obtenir 95 %+ de précision sur un problème métier ciblé.

---

## 2. Sous le capot : que fait `fastai` réellement ?

### A. Le chargement des données (`ImageDataLoaders`)
Quand vous appelez :
```python
dls = ImageDataLoaders.from_folder(path, train="train", valid="valid", item_tfms=Resize(64), bs=32)
```
Voici ce qui se passe en coulisses :
1. `fastai` scanne les sous-dossiers `train/` et `valid/`. Le nom du dossier parent devient l'étiquette (`parent_label`).
2. Chaque image est ouverte via **PIL**, convertie en RGB (3 canaux), redimensionnée en `64x64` (`ItemTransform` sur CPU), puis convertie en tenseur `TensorImage` de forme `(3, 64, 64)` et normalisée en flottants `[0, 1]`.
3. `DataLoader` regroupe 32 images ensemble via `torch.stack` pour former un **batch** :
   - `xb` : tenseur `torch.Tensor` de forme `(B, C, H, W)` = `(32, 3, 64, 64)` en `float32`.
   - `yb` : tenseur `torch.Tensor` de forme `(32,)` en `int64` contenant les indices de classe (par ex. `0` pour `'3'`, `1` pour `'7'`).
4. Les statistiques ImageNet (`Normalize.from_stats(*imagenet_stats)`) sont automatiquement appliquées sur le batch pour centrer-réduire les pixels selon la distribution vue par `resnet18` lors de son pré-entraînement.

### B. La séparation Body / Head dans `vision_learner`
Quand vous appelez :
```python
learn = vision_learner(dls, resnet18, metrics=accuracy)
```
`fastai` ne se contente pas d'instancier `torchvision.models.resnet18(weights=...)` :
1. **Coupe du modèle (*Body*)** : il supprime la dernière couche `fc` de ResNet18 (qui classait 1000 classes ImageNet) et garde le extracteur de caractéristiques convolutif (`learn.model[0]`).
2. **Création d'une nouvelle tête (*Head*)** (`learn.model[1]`) adaptée à votre problème (`dls.c` classes) :
   - `AdaptiveConcatPool2d(1)` : concatène un *Average Pooling* et un *Max Pooling* globaux (ce qui permet au modèle d'accepter n'importe quelle résolution d'entrée et double le nombre de canaux : `512 -> 1024`).
   - `Flatten()`
   - `BatchNorm1d` -> `Dropout` -> `Linear(1024, 512)` -> `ReLU` -> `BatchNorm1d` -> `Dropout` -> `Linear(512, dls.c)`.
3. **Gel du *Body* (`freeze()`)** : par défaut, seuls les poids de la nouvelle tête (`learn.model[1]`) et les couches de `BatchNorm` ont `requires_grad = True`. Ainsi, lors de la première passe d'entraînement, les poids pré-entraînés du *body* ne sont pas détruits par des gradients aléatoires venant de la tête fraîchement initialisée.

### C. L'anatomie d'un `Learner`
Un objet `Learner` encapsule tout le cycle d'entraînement PyTorch :
- `learn.dls` : les `DataLoaders` (`train` et `valid`).
- `learn.model` : le `nn.Module` PyTorch (`Sequential(body, head)`).
- `learn.loss_func` : la fonction de perte choisie automatiquement selon le type de cible (ici `CrossEntropyLossFlat()`, qui applique `LogSoftmax` + `NLLLoss` sur les logits bruts).
- `learn.opt_func` : l'optimiseur (`Adam` découplé par défaut dans fastai).
- `learn.metrics` : les métriques suivies en validation (ex. `accuracy`).
- `learn.cbs` : la liste des *Callbacks* actifs (`TrainEvalCallback`, `Recorder`, `ProgressCallback`, etc.).

---

## 3. Pièges classiques à éviter

1. **Oublier la normalisation ImageNet** : si vous utilisez un modèle pré-entraîné sans `vision_learner` (en PyTorch pur) et que vous oubliez de normaliser vos images avec `imagenet_stats`, les activations initiales seront décalées et le modèle convergera mal. `vision_learner` l'ajoute automatiquement si aucune transformation `Normalize` n'est présente.
2. **Confondre `loss` et `metric`** : la *loss* doit être différentiable (pour la rétropropagation du gradient), tandis que la *metric* (`accuracy`) est uniquement destinée à l'évaluation humaine sur le jeu de validation.
3. **Problèmes de multiprocessing (`num_workers`)** : dans certains environnements (scripts Windows, conteneurs restreints), `num_workers > 0` peut lever des erreurs de *fork* ou de mémoire partagée. En cas de doute dans un petit script CPU, `num_workers=0` est sûr et déterministe.
4. **Utiliser `.predict()` avec un chemin vs un tenseur** : `learn.predict(img_path)` retourne un triplet `(classe_prédite, indice_classe, tenseur_probabilités)`.

---

## Exercice pratique
Ouvrez `exercice.py` et complétez les zones `# TODO: À toi de jouer` pour inspecter votre matériel, charger `URLs.MNIST_SAMPLE`, examiner les tenseurs et la structure `body`/`head` du modèle, entraîner 1 époque et faire une prédiction.
