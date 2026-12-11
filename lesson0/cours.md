# Leçon 0 — Installation, Matériel & Premier Classifieur (`vision_learner`)

## Objectifs de la leçon
1. Comprendre simplement ce qu'est le *Machine Learning*, un *tenseur*, un *batch*, une *époque* et le *Transfer Learning*.
2. Vérifier votre environnement Python, PyTorch et savoir si votre machine utilise un CPU ou un GPU.
3. Charger un jeu de données d'images avec `ImageDataLoaders.from_folder`.
4. Entraîner votre tout premier classifieur d'images avec `vision_learner` et `resnet18`, puis faire une prédiction.
5. Maîtriser les paramètres et les valeurs de retour de chaque fonction utilisée dans la leçon.

---

## 1. Les bases du Machine Learning expliquées simplement

Avant de plonger dans `fastai`, posons calmement les 5 notions fondamentales que vous allez croiser partout :

### A. Programmation classique vs Machine Learning
- **En programmation classique**, vous écrivez des règles explicites :
  *« Si le pixel en haut est noir et qu'il y a une boucle au milieu, c'est un 3. »*
  Pour des images réelles (un chat, un chiffre manuscrit), c'est impossible : il existe trop de variations d'angle, d'écriture ou de lumière.
- **En Machine Learning (apprentissage automatique)**, vous inversez la logique :
  Vous donnez à l'ordinateur **des milliers d'exemples déjà étiquetés** (*« ceci est un 3, ceci est un 7 »*), et un programme mathématique — ici un **réseau de neurones** — ajuste tout seul ses réglages internes (ses **poids**, souvent plusieurs millions de nombres) jusqu'à réussir à reconnaître les images.

### B. Qu'est-ce qu'un Tenseur (`torch.Tensor`) ?
Un ordinateur ne voit pas une image comme vous : il ne voit qu'un tableau de nombres (l'intensité lumineuse de chaque pixel).
En PyTorch et `fastai`, ce tableau multidimensionnel s'appelle un **tenseur** :
- **1D** : une simple liste de nombres, par exemple `[0.2, 0.8]` (2 probabilités).
- **2D** : un tableau à lignes et colonnes (ex. une image en noir et blanc de `64 × 64` pixels).
- **3D** : une image en couleur RGB. Elle possède **3 couches** (Rouge, Vert, Bleu), donc sa forme (*shape*) est **`(3, 64, 64)`** : `3` canaux, `64` pixels de haut, `64` pixels de large.
- **4D** : un **paquet d'images** (*batch*) traité d'un coup, de forme **`(32, 3, 64, 64)`** = `32` images couleur de taille `64 × 64`.

### C. Qu'est-ce qu'un Batch, une Itération et une Époque ?
Imaginez que vous révisiez un paquet de **320 cartes mémoire** (*flashcards*) :
- **Batch (`bs`, *batch size*)** : au lieu d'essayer de mémoriser les 320 cartes d'un seul coup (ce qui saturerait la mémoire du PC) ou 1 par 1 (trop lent), vous les prenez par petits paquets de **32 cartes** (`bs=32`).
- **Itération** : l'étude d'un paquet de 32 cartes, suivie d'une correction des poids du modèle. Avec 320 images et `bs=32`, il y a `320 / 32 = 10` itérations.
- **Époque (*epoch*)** : le fait d'avoir parcouru **tout** le jeu d'entraînement une fois complète (les 10 paquets, donc les 320 images). Faire `3` époques signifie passer 3 fois sur l'ensemble des données.

### D. Jeu d'entraînement (`train`) vs Jeu de validation (`valid`)
Si un élève révise exactement les 100 questions de l'examen avant le jour J, une bonne note prouve juste qu'il a bonne mémoire, pas qu'il a compris.
On sépare donc toujours les données en deux :
- **`train` (entraînement)** : les images que le modèle a le droit de voir pour ajuster ses poids.
- **`valid` (validation)** : des images **mises de côté** que le modèle ne voit jamais pour apprendre ; on s'en sert à la fin de chaque époque pour mesurer s'il sait vraiment généraliser sur du neuf.

### E. Pourquoi le *Transfer Learning* (`vision_learner` + `resnet18`) ?
Entraîner un réseau de neurones à partir de zéro (*from scratch*) demande des millions d'images et des jours de calcul sur de gros GPU.

Avec le **Transfer Learning** (apprentissage par transfert), on triche intelligemment :
1. On prend un modèle déjà entraîné pendant des semaines par des chercheurs sur **ImageNet** (1,2 million d'images de 1000 catégories : chiens, voitures, panneaux, textures…). Ce modèle s'appelle ici **`resnet18`** (un réseau convolutif à 18 couches).
2. Ce modèle sait *déjà* voir les traits, les courbes, les angles et les textures. C'est un peu comme quelqu'un qui sait déjà lire et reconnaître les formes, et à qui l'on apprend simplement une nouvelle police d'écriture (par exemple distinguer le chiffre `3` du chiffre `7`).
3. En quelques minutes (voire secondes) et avec peu d'images, on obtient d'excellents résultats.

---

## 2. Fiches détaillées des fonctions de la Leçon 0

Voici chaque fonction et méthode utilisée dans cette leçon, avec ses paramètres, ce qu'elle retourne et un exemple concret.

---

### 1. `torch.cuda.is_available()`
**À quoi elle sert ?** Vérifie si votre ordinateur dispose d'une carte graphique NVIDIA compatible CUDA utilisable par PyTorch pour accélérer les calculs (souvent 10× à 50× plus rapide que le processeur CPU).

```python
torch.cuda.is_available()
```
- **Paramètres :** aucun.
- **Ce qu'elle retourne :** un booléen (`bool`) :
  - `True` si un GPU NVIDIA avec pilotes CUDA est prêt à l'emploi.
  - `False` sinon (les calculs tourneront alors sur le processeur CPU classique).
- **Exemple concret :**
```python
import torch

has_gpu = torch.cuda.is_available()
print(has_gpu)  # Exemple de sortie : False (sur un PC portable sans GPU NVIDIA)
```

---

### 2. `default_device()`
**À quoi elle sert ?** Demande à `fastai` quel périphérique de calcul (`CPU` ou `GPU`) il va choisir automatiquement par défaut pour vos données et votre modèle.

```python
default_device(use=None)
```
- **Paramètres :**
  - `use` (`bool | None`, défaut `None`) : si `None`, choisit automatiquement le GPU s'il existe, sinon le CPU. Vous pouvez forcer `use=False` pour imposer le CPU même si un GPU est présent.
- **Ce qu'elle retourne :** un objet `torch.device`, par exemple `device(type='cpu')` ou `device(type='cuda', index=0)`.
- **Exemple concret :**
```python
from fastai.vision.all import default_device

dev = default_device()
print(dev)  # Sortie sur machine CPU : cpu | Sortie sur machine GPU : cuda:0
```

---

### 3. `untar_data()`
**À quoi elle sert ?** Télécharge un jeu de données d'exemple officiel de `fastai` (une seule fois, puis le garde en cache) et décompresse son archive `.tgz`.

```python
untar_data(url, archive=None, data=None, c_key='data', force_download=False, base=None)
# Note : fastai accepte aussi dest=... dans les versions récentes via Path/Config,
# vérifions l'usage recommandé avec dest=DATA_DIR !
```
En pratique dans `fastai`, les arguments utiles sont :
```python
untar_data(url, force_download=False, dest=None)
```
- **Paramètres :**
  - `url` (`str`) : l'adresse du dataset. On utilise presque toujours une constante de `URLs`, comme `URLs.MNIST_SAMPLE` (un petit sous-ensemble de chiffres `3` et `7`).
  - `dest` (`Path | str | None`, défaut `None`) : le dossier où vous voulez ranger les données décompressées (ex. `DATA_DIR`). Si `None`, `fastai` utilise `~/.fastai/data`. *(Attention : le paramètre s'appelle bien `dest`, et non `data` si vous voulez pointer vers votre dossier local).*
  - `force_download` (`bool`, défaut `False`) : si `True`, retélécharge l'archive même si elle est déjà présente sur le disque.
- **Ce qu'elle retourne :** un objet `pathlib.Path` pointant vers le dossier extrait sur votre disque (ex. `Path('/.../data/mnist_sample')`).
- **Exemple concret :**
```python
from pathlib import Path
from fastai.vision.all import untar_data, URLs

DATA_DIR = Path("./data")
path = untar_data(URLs.MNIST_SAMPLE, dest=DATA_DIR)
print(type(path), path)
# Sortie : <class 'pathlib.PosixPath'> data/mnist_sample
```

---

### 4. `ImageDataLoaders.from_folder()`
**À quoi elle sert ?** Lit automatiquement un dossier d'images déjà rangées par sous-dossiers de classes (`train/3/`, `train/7/`, `valid/3/`, `valid/7/`), les redimensionne, les transforme en tenseurs et les regroupe par paquets (*batches*) prêts pour l'entraînement.

```python
ImageDataLoaders.from_folder(
    path,
    train='train',
    valid='valid',
    valid_pct=None,
    seed=None,
    vocab=None,
    item_tfms=None,
    batch_tfms=None,
    bs=64,
    val_bs=None,
    shuffle=True,
    num_workers=...,
)
```
- **Paramètres :**
  - `path` (`Path | str`) : dossier racine contenant les sous-dossiers d'images.
  - `train` (`str`, défaut `'train'`) : nom du sous-dossier contenant les images d'entraînement.
  - `valid` (`str`, défaut `'valid'`) : nom du sous-dossier contenant les images de validation.
  - `valid_pct` (`float | None`, défaut `None`) : si vous n'avez *pas* de dossiers `train`/`valid` séparés, mettez par exemple `0.2` pour que `fastai` prenne aléatoirement 20 % des images pour la validation (il ignore alors `train` et `valid`).
  - `seed` (`int | None`, défaut `None`) : graine aléatoire (ex. `42`) pour rendre le découpage `valid_pct` reproductible.
  - `item_tfms` (`Transform | list | None`) : transformations appliquées **image par image sur CPU** *avant* de créer le batch (ex. `Resize(64)` pour que toutes les images aient la même taille).
  - `batch_tfms` (`Transform | list | None`) : transformations appliquées **sur un batch complet sur GPU** (ex. augmentations d'images ou normalisation).
  - `bs` (`int`, défaut `64`) : taille du batch (*batch size*), c'est-à-dire le nombre d'images traitées simultanément.
  - `num_workers` (`int`) : nombre de sous-processus utilisés pour lire les images sur le disque. Mettre `num_workers=0` dans les petits scripts CPU évite les bugs de *multiprocessing*.
- **Ce qu'elle retourne :** un objet `DataLoaders` contenant deux chargeurs : `dls.train` et `dls.valid`, ainsi que des informations utiles comme `dls.vocab` (la liste des noms de classes, ex. `['3', '7']`) et `dls.c` (le nombre de classes, ici `2`).
- **Exemple concret :**
```python
dls = ImageDataLoaders.from_folder(
    path,
    train="train",
    valid="valid",
    item_tfms=Resize(64),
    bs=32,
    num_workers=0,
)
print(dls.vocab, dls.c)  # Sortie : ['3', '7'] 2
```

---

### 5. `Resize()`
**À quoi elle sert ?** Redimensionne chaque image à une taille uniforme pour qu'elles puissent être empilées dans un même tenseur PyTorch (toutes les images d'un batch doivent obligatoirement avoir la même hauteur et la même largeur).

```python
Resize(size, method=ResizeMethod.Crop, pad_mode=PadMode.Reflection)
```
- **Paramètres :**
  - `size` (`int | tuple[int, int]`) : taille cible. Un entier comme `64` signifie un carré `64 × 64`. Un tuple `(120, 160)` signifie `hauteur=120, largeur=160`.
  - `method` (`ResizeMethod`, défaut `ResizeMethod.Crop`) : comment adapter les proportions (`Crop` = recadre, `Pad` = ajoute des bordures, `Squish` = étire). Nous détaillerons cela dans la Leçon 2.
- **Ce qu'elle retourne :** un objet de transformation (`ItemTransform`) passé dans `item_tfms=...`.
- **Exemple concret :**
```python
tfm = Resize(64)  # Prépare une transformation qui sortira des images 64x64 pixels
```

---

### 6. `dls.one_batch()`
**À quoi elle sert ?** Extrait un seul paquet (batch) de données prêt à entrer dans le modèle, pour vous permettre d'inspecter les formes (`shape`) et les types (`dtype`) des tenseurs.

```python
dls.one_batch()
```
- **Paramètres :** aucun.
- **Ce qu'elle retourne :** un couple `(xb, yb)` de deux tenseurs :
  - `xb` (`TensorImage`) : les images d'entrée, de forme `(bs, 3, H, W)` en `torch.float32` (ex. `(32, 3, 64, 64)`).
  - `yb` (`TensorCategory`) : les vraies étiquettes correspondantes, de forme `(bs,)` en `torch.int64` contenant l'indice de chaque classe (`0` pour `'3'`, `1` pour `'7'`).
- **Exemple concret :**
```python
xb, yb = dls.one_batch()
print(xb.shape, xb.dtype)  # torch.Size([32, 3, 64, 64]) torch.float32
print(yb.shape, yb[:5])    # torch.Size([32]) TensorCategory([0, 1, 0, 0, 1])
```

---

### 7. `vision_learner()`
**À quoi elle sert ?** Assemble automatiquement tout ce qu'il faut pour entraîner un modèle de vision par *Transfer Learning* : le chargeur de données (`dls`), le réseau pré-entraîné (`arch`), une nouvelle couche de sortie adaptée à vos classes, la fonction d'erreur (`loss_func`), l'optimiseur et les métriques.

```python
vision_learner(dls, arch, normalize=True, pretrained=True, loss_func=None, metrics=None, y_range=None, ...)
```
- **Paramètres :**
  - `dls` (`DataLoaders`) : vos données préparées à l'étape précédente.
  - `arch` (`Callable`) : l'architecture du modèle à utiliser, par exemple `resnet18` (rapide et léger) ou `resnet34` (plus grand).
  - `pretrained` (`bool`, défaut `True`) : télécharge les poids déjà entraînés sur ImageNet. Mettre `False` partirait de poids aléatoires (déconseillé sur de petits datasets).
  - `normalize` (`bool`, défaut `True`) : ajoute automatiquement la normalisation ImageNet si vous ne l'avez pas mise dans `batch_tfms`.
  - `loss_func` (`Callable | None`, défaut `None`) : la fonction d'erreur que le modèle essaie de minimiser. Si `None`, `fastai` choisit tout seul la plus adaptée (pour la classification : `CrossEntropyLossFlat()`).
  - `metrics` (`Callable | list | None`, défaut `None`) : la ou les métriques affichées pour l'humain pendant la validation, par ex. `accuracy` (pourcentage de bonnes réponses).
  - `y_range` (`tuple | None`, défaut `None`) : utilisé uniquement en régression (Leçon 6) pour borner les sorties du modèle.
- **Ce qu'elle retourne :** un objet `Learner`, qui regroupe notamment :
  - `learn.dls` (vos données),
  - `learn.model` (le réseau PyTorch découpé en `learn.model[0]` = **body** et `learn.model[1]` = **head**),
  - `learn.loss_func`, `learn.opt_func`, `learn.metrics`.
- **Exemple concret :**
```python
from fastai.vision.all import vision_learner, resnet18, accuracy

learn = vision_learner(dls, resnet18, metrics=accuracy)
print(len(learn.model))  # Sortie : 2 (0 = body pré-entraîné, 1 = nouvelle head)
```

---

### 8. `learn.fit_one_cycle()`
**À quoi elle sert ?** Lance l'entraînement du modèle pendant un certain nombre d'époques en faisant varier intelligemment la vitesse d'apprentissage (nous étudierons cette courbe en détail dans la Leçon 3).

```python
learn.fit_one_cycle(n_epoch, lr_max=None, ...)
```
- **Paramètres :**
  - `n_epoch` (`int`) : nombre d'époques (nombre de passages complets sur le jeu `train`).
  - `lr_max` (`float | slice | None`) : taux d'apprentissage maximal (*learning rate*), par exemple `1e-3` (`0.001`). C'est la « taille des pas » effectués pour corriger les poids.
- **Ce qu'elle retourne :** `None`, mais met à jour les poids de `learn.model` et remplit `learn.recorder.values` (un tableau contenant `[train_loss, valid_loss, metric1, ...]` pour chaque époque).
- **Exemple concret :**
```python
learn.fit_one_cycle(1, 1e-3)
# Affiche un tableau avec train_loss, valid_loss, accuracy et temps d'exécution
final_acc = float(learn.recorder.values[-1][-1])  # Récupère la dernière accuracy
print(f"Précision finale : {final_acc:.2%}")
```

---

### 9. `get_image_files()`
**À quoi elle sert ?** Parcourt un dossier (et ses sous-dossiers) pour lister tous les fichiers qui sont de vraies images (`.jpg`, `.png`, `.jpeg`, etc.), en ignorant les fichiers texte ou métadonnées.

```python
get_image_files(path, recurse=True, folders=None)
```
- **Paramètres :**
  - `path` (`Path | str`) : le dossier à explorer.
  - `recurse` (`bool`, défaut `True`) : si `True`, fouille aussi tous les sous-dossiers. Si `False`, reste uniquement dans `path`.
  - `folders` (`list[str] | None`, défaut `None`) : permet de limiter la recherche à certains sous-dossiers précis (ex. `folders=['train', 'valid']`).
- **Ce qu'elle retourne :** un objet `L` (une liste améliorée propre à `fastai`/`fastcore`) contenant des objets `Path` vers chaque image trouvée.
- **Exemple concret :**
```python
from fastai.vision.all import get_image_files

valid_imgs = get_image_files(path / "valid")
print(len(valid_imgs), valid_imgs[0])
# Sortie : 2038 data/mnist_sample/valid/7/9492.png
```

---

### 10. `learn.predict()`
**À quoi elle sert ?** Fait une prédiction sur **une seule image** (sans calculer de gradients ni modifier le modèle), exactement comme en production quand un utilisateur envoie une photo.

```python
learn.predict(item, rm_type_tfms=None, with_input=False)
```
- **Paramètres :**
  - `item` (`Path | str | PILImage | Tensor`) : l'image à analyser (souvent un chemin `Path` vers un fichier sur disque).
  - `with_input` (`bool`, défaut `False`) : si `True`, retourne aussi l'image décodée en 4e élément du tuple.
- **Ce qu'elle retourne :** un tuple de **3 éléments** `(pred_class, pred_idx, probs)` :
  1. `pred_class` (`str`) : le nom de la classe prédite (ex. `'7'`).
  2. `pred_idx` (`Tensor`) : l'indice numérique de cette classe dans `dls.vocab` (ex. `tensor(1)`).
  3. `probs` (`Tensor`) : les probabilités estimées pour chaque classe, qui somment toujours à `1.0` (ex. `tensor([0.02, 0.98])` signifie 2 % pour `'3'` et 98 % pour `'7'`).
- **Exemple concret :**
```python
sample_img = get_image_files(path / "valid")[0]
pred_class, pred_idx, probs = learn.predict(sample_img)
print(f"Classe : {pred_class}, indice : {pred_idx}, probas : {probs.tolist()}")
# Exemple : Classe : 7, indice : 1, probas : [0.004, 0.996]
```

---

## 3. Sous le capot : que fait `fastai` quand vous entraînez ?

Maintenant que les fonctions sont claires, voici ce qui se passe en coulisses lorsque votre script tourne :

### A. La séparation Body / Head dans `vision_learner`
Quand vous appelez `vision_learner(dls, resnet18, metrics=accuracy)` :
1. **Le Body (`learn.model[0]`)** : `fastai` prend `resnet18` et lui **coupe sa dernière couche** (qui servait à classer les 1000 objets d'ImageNet). Il garde tout le reste, qui sait déjà extraire des formes et des motifs visuels.
2. **La Head (`learn.model[1]`)** : il fabrique une **nouvelle tête de classement** toute neuve adaptée à *votre* nombre de classes (`dls.c`, ici `2`). Comme elle vient d'être créée, ses poids sont aléatoires.
3. **Le Gel du Body (*freeze*)** : au début, `fastai` **verrouille** (`requires_grad = False`) les couches convolutives du *body* (seules les couches `BatchNorm` restent débloquées pour s'adapter à la luminosité de vos images). Pourquoi ? Parce que si on laissait la nouvelle tête (encore nulle et aléatoire) envoyer de grosses corrections dès le départ, elle détruirait les précieux réglages appris sur ImageNet !

### B. Différence cruciale : `Loss` vs `Metric`
On confond souvent les deux quand on débute :
- **La `Loss` (fonction de perte, ex. `CrossEntropyLossFlat`)** : c'est le score d'erreur **mathématique et continu** utilisé par l'ordinateur pour calculer les corrections de poids. Même si le modèle prédit la bonne classe avec `51 %` de confiance au lieu de `99 %`, la *loss* le pousse à être plus sûr de lui. Plus la *loss* est proche de `0`, mieux c'est.
- **La `Metric` (métrique, ex. `accuracy`)** : c'est le score **lisible par l'humain**, calculé uniquement sur le jeu de validation. Ici, `0.95` veut simplement dire « 95 % des images de validation ont été bien classées ». L'ordinateur n'utilise *jamais* directement l'`accuracy` pour corriger ses poids (car une note en pourcentage fait des sauts brutaux, elle n'est pas lisse/dérivable).

### C. L'anatomie d'un `Learner`
L'objet `learn` est un chef d'orchestre qui réunit 6 pièces :
- `learn.dls` : les données (`train` et `valid`).
- `learn.model` : le réseau de neurones (`body` + `head`).
- `learn.loss_func` : la fonction d'erreur (automatiquement `CrossEntropyLossFlat()` ici).
- `learn.opt_func` : l'optimiseur (la formule qui met à jour les poids, `Adam` par défaut).
- `learn.metrics` : les indicateurs affichés (`accuracy`).
- `learn.cbs` : les *Callbacks* (petits modules qui affichent la barre de progression, enregistrent les scores dans `learn.recorder`, etc.).

---

## 4. Pièges classiques à éviter

1. **Confondre `dest=` et `data=` dans `untar_data`** : écrivez `untar_data(URLs.MNIST_SAMPLE, dest=DATA_DIR)` pour enregistrer dans votre dossier local `DATA_DIR`.
2. **Problèmes de multiprocessing (`num_workers`)** : sous Windows ou certains environnements restreints, `num_workers > 0` peut bloquer le script. Dans un petit exercice CPU, gardez `num_workers=0`.
3. **Oublier la normalisation en PyTorch pur** : `resnet18` attend des pixels centrés autour des moyennes d'ImageNet (`imagenet_stats`). Avec `vision_learner`, `fastai` l'ajoute automatiquement s'il ne la voit pas.
4. **Ne pas séparer `train` et `valid`** : ne mesurez jamais la performance d'un modèle sur les images avec lesquelles il vient de s'entraîner.

---

## Exercice pratique
Ouvrez [exercice.py](file:///home/pgougne/Documents/fastAI_lesson/lesson0/exercice.py) et complétez les zones `# TODO: À toi de jouer` pour inspecter votre matériel, charger `URLs.MNIST_SAMPLE`, examiner les tenseurs `xb`/`yb` et la structure `body`/`head` du modèle, entraîner 1 époque et faire une prédiction.
