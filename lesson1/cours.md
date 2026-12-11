# Leçon 1 — Nettoyage des Données Réelles & `ClassificationInterpretation`

## Objectifs de la leçon
1. Comprendre pourquoi des données « sales » font planter ou trompent les modèles.
2. Détecter et supprimer automatiquement les images corrompues avec `verify_images` et `.map(Path.unlink)`.
3. Adopter la méthode *Data-Centric AI* de `fastai` (« entraîner vite, puis inspecter les pires erreurs »).
4. Lire une matrice de confusion et utiliser `ClassificationInterpretation`, `confusion_matrix()`, `most_confused()` et `top_losses()`.
5. Maîtriser chaque fonction de la leçon : paramètres, retour et exemple concret.

---

## 1. Les notions clés expliquées simplement

### A. Pourquoi vos données réelles sont presque toujours imparfaites
Dans les tutoriels, les jeux de données sont propres. En situation réelle (images aspirées du web, envoyées par des utilisateurs sur mobile, extraites d'un serveur S3), trois problèmes arrivent systématiquement :
1. **Fichiers vides ou cassés** : un téléchargement coupé en plein milieu laisse un fichier de `0` octet ou tronqué. Au moment où votre entraînement tombe dessus à l'époque 4, tout plante (`OSError: image file is truncated`).
2. **Faux fichiers images** : un site web a renvoyé une page texte `"404 Not Found"`, mais votre script l'a enregistrée sous le nom `photo.jpg`.
3. **Erreurs d'étiquetage (*label noise*)** : une photo de `7` rangée par erreur dans le dossier `3`, ou une image tellement floue qu'un humain hésiterait.

### B. La stratégie intelligente de `fastai` (*Data-Centric AI*)
Quand on débute, on a tendance à vouloir ouvrir les 10 000 images à la main *avant* d'entraîner. C'est une énorme perte de temps.
Voici la méthode `fastai` en 3 étapes :
1. **Nettoyage technique automatique** (`verify_images`) : on supprime en quelques secondes les fichiers illisibles qui feraient planter Python.
2. **Premier entraînement rapide** : on entraîne un modèle simple (comme à la Leçon 0), même si quelques images sont mal étiquetées.
3. **Nettoyage guidé par le modèle (`top_losses`)** : le modèle lui-même va vous signaler les 10 ou 20 images les plus bizarres ou mal rangées du jeu de données !

### C. Comment lire une Matrice de Confusion ?
Une **matrice de confusion** est simplement un tableau à double entrée qui compare :
- **En lignes** : la **vraie classe** de l'image (ce que c'est réellement).
- **En colonnes** : la **classe prédite** par le modèle (ce que le modèle a répondu).

Exemple concret sur 60 images de validation (`30` images de `'3'` et `30` images de `'7'`) :
```text
               Prédit '3'   Prédit '7'
Vrai '3'  -> [     28           2     ]   (28 bien classés, 2 '3' confondus avec des '7')
Vrai '7'  -> [      1          29     ]   (1 '7' confondu avec un '3', 29 bien classés)
```
- **La diagonale** (`28` et `29`) contient les **bonnes réponses**.
- **Tout ce qui est hors diagonale** (`2` et `1`) représente les **erreurs**.

### D. Qu'est-ce que `top_losses` ?
Pour chaque image du jeu de validation, on calcule sa **perte individuelle** (*loss*) :
- Si le modèle prédit `'7'` avec `99 %` de confiance et que c'est vraiment un `'7'`, sa *loss* est proche de **`0.01`** (tout va bien).
- Si le modèle prédit `'7'` avec `99 %` de confiance alors que l'étiquette dit `'3'`, sa *loss* explose (ex. **`4.5`** ou **`8.0`**).

Les images qui ont la plus grosse *loss* (`top_losses`) sont donc **les pires erreurs du modèle** — et très souvent, en les affichant, on découvre que l'image était en réalité mal étiquetée dans le dossier !

---

## 2. Fiches détaillées des fonctions de la Leçon 1

---

### 1. `get_image_files()` *(rappel & usage sur un dossier)*
**À quoi elle sert ?** Liste récursivement tous les fichiers images d'un répertoire.

```python
get_image_files(path, recurse=True, folders=None)
```
- **Paramètres :**
  - `path` (`Path | str`) : dossier racine à scanner (ex. `work_dir`).
  - `recurse` (`bool`, défaut `True`) : parcourt aussi les sous-dossiers (`train/3/`, `valid/7/`, etc.).
  - `folders` (`list[str] | None`) : restreint éventuellement à une liste de sous-dossiers.
- **Ce qu'elle retourne :** une liste améliorée `L` contenant les chemins (`Path`) de toutes les images trouvées.
- **Exemple concret :**
```python
from fastai.vision.all import get_image_files

all_files = get_image_files(work_dir)
print(f"Images trouvées : {len(all_files)}")
# Sortie : Images trouvées : 223 (220 bonnes images + 3 fichiers corrompus .png/.jpg)
```

---

### 2. `verify_images()` et `.map(Path.unlink)`
**À quoi elle sert ?** Ouvre chaque image de la liste et vérifie que sa structure de fichier image est valide, sans tout charger en mémoire vive.

```python
verify_images(fns)
```
- **Paramètres :**
  - `fns` (`iterable[Path | str]`) : collection de chemins de fichiers à tester (typiquement le résultat de `get_image_files(...)`).
- **Ce qu'elle retourne :** un objet `L` (liste `fastcore`) ne contenant **que les chemins des fichiers corrompus** (ceux qui ont provoqué une erreur à l'ouverture). Si tout est propre, elle retourne une liste vide `(#0) []`.

**Et comment les supprimer d'un coup avec `.map(Path.unlink)` ?**
L'objet `L` de `fastcore` possède une méthode `.map(fonction)` qui applique une fonction à chacun de ses éléments. En Python, `Path.unlink` est la méthode qui supprime un fichier du disque dur.
- **Exemple concret :**
```python
from pathlib import Path
from fastai.vision.all import get_image_files, verify_images

all_files = get_image_files(work_dir)
failed = verify_images(all_files)
print(failed)
# Sortie : (#3) [Path('.../corrupt_empty.png'), Path('.../corrupt_text.jpg'), Path('.../corrupt_truncated.jpg')]

# Supprime chaque fichier corrompu du disque
failed.map(Path.unlink)

# Vérification après nettoyage
print(len(verify_images(get_image_files(work_dir))))  # Sortie : 0
```

---

### 3. `ClassificationInterpretation.from_learner()`
**À quoi elle sert ?** Prend votre `Learner` déjà entraîné, exécute une passe d'évaluation sur toutes les images de validation (sans modifier les poids), et rassemble toutes les erreurs, prédictions et *losses* dans un outil d'analyse.

```python
ClassificationInterpretation.from_learner(learn, ds_idx=1, dl=None, act=None)
```
- **Paramètres :**
  - `learn` (`Learner`) : votre modèle entraîné.
  - `ds_idx` (`int`, défaut `1`) : quel jeu de données analyser ? `0` = entraînement (`train`), `1` = validation (`valid`, par défaut).
  - `dl` (`DataLoader | None`, défaut `None`) : optionnel, permet de fournir un autre `DataLoader` (par exemple un jeu de test).
  - `act` (`Callable | None`, défaut `None`) : optionnel, fonction d'activation à appliquer aux sorties brutes (laisser `None` pour que `fastai` utilise la bonne par défaut).
- **Ce qu'elle retourne :** un objet `ClassificationInterpretation` contenant notamment :
  - `interp.preds` : tenseur des probabilités prédites de forme `(N, C)`,
  - `interp.targs` : tenseur des vraies étiquettes de forme `(N,)`,
  - `interp.losses` : tenseur de la perte individuelle de chacune des `N` images,
  - `interp.vocab` : la liste des noms de classes.
- **Exemple concret :**
```python
from fastai.vision.all import ClassificationInterpretation

interp = ClassificationInterpretation.from_learner(learn)
print(interp.preds.shape, interp.losses.shape)
# Sortie sur 60 images valid et 2 classes : torch.Size([60, 2]) torch.Size([60])
```

---

### 4. `interp.confusion_matrix()`
**À quoi elle sert ?** Calcule le tableau croisé entre les vraies classes et les classes prédites par le modèle.

```python
interp.confusion_matrix()
```
- **Paramètres :** aucun.
- **Ce qu'elle retourne :** un tableau NumPy (`numpy.ndarray`) 2D de forme `(C, C)` (où `C` est le nombre de classes), rempli d'entiers. La somme de toutes les cases vaut le nombre total d'images de validation.
- **Exemple concret :**
```python
cm = interp.confusion_matrix()
print(cm)
# Sortie possible :
# [[29  1]
#  [ 2 28]]
print(cm.shape, cm.sum())  # (2, 2) 60
```

---

### 5. `interp.most_confused()`
**À quoi elle sert ?** Extrait directement la liste des paires `(vraie_classe, classe_prédite)` sur lesquelles le modèle se trompe le plus souvent, triée de la plus fréquente à la moins fréquente. Très pratique quand vous avez 50 ou 100 classes et qu'une matrice `100 × 100` devient illisible !

```python
interp.most_confused(min_val=1)
```
- **Paramètres :**
  - `min_val` (`int`, défaut `1`) : nombre minimum d'erreurs pour qu'une paire apparaisse dans la liste. Par exemple, `min_val=3` cache les erreurs isolées survenues 1 ou 2 fois.
- **Ce qu'elle retourne :** une liste Python de tuples `(vraie_classe, classe_prédite, nb_erreurs)`, triée par nombre d'erreurs décroissant.
- **Exemple concret :**
```python
confused = interp.most_confused(min_val=1)
print(confused)
# Sortie possible : [('7', '3', 2), ('3', '7', 1)]
# Lecture : deux vrais '7' ont été prédits '3', et un vrai '3' a été prédit '7'.
```

---

### 6. `interp.top_losses()`
**À quoi elle sert ?** Trouve les `k` images ayant obtenu la plus grande (ou la plus petite) erreur individuelle (*loss*) dans le jeu de données analysé.

```python
interp.top_losses(k=None, largest=True, items=False)
```
- **Paramètres :**
  - `k` (`int | None`, défaut `None`) : nombre d'exemples à renvoyer (ex. `k=5` pour le top 5). Si `None`, renvoie toutes les images triées.
  - `largest` (`bool`, défaut `True`) : si `True`, renvoie les **plus grosses erreurs** en premier ; si `False`, renvoie les images les plus faciles/réussies.
  - `items` (`bool`, défaut `False`) : si `True`, inclut les objets d'entrée correspondants.
- **Ce qu'elle retourne :** un tuple de 2 tenseurs `(losses, indices)` :
  - `losses` (`torch.Tensor` de longueur `k`) : les valeurs numériques des pertes, triées de la plus haute à la plus basse.
  - `indices` (`torch.Tensor` de longueur `k`) : la position (index) de chacune de ces images dans `dls.valid_ds` (pour pouvoir retrouver le fichier exact via `dls.valid_ds.items[idx]`).
- **Exemple concret :**
```python
top_losses, top_idxs = interp.top_losses(k=5)
print("Pires pertes :", top_losses.tolist())
print("Indices dans valid_ds :", top_idxs.tolist())
# Retrouver le chemin de la pire image :
worst_path = learn.dls.valid_ds.items[top_idxs[0]]
print("Image la plus problématique :", worst_path)
```

---

### 7. `interp.plot_confusion_matrix()`
**À quoi elle sert ?** Dessine visuellement la matrice de confusion avec `matplotlib` (couleurs plus foncées pour les nombres élevés, noms des classes sur les axes).

```python
interp.plot_confusion_matrix(normalize=False, title='Confusion matrix', cmap='Blues', figsize=None, ...)
```
- **Paramètres :**
  - `normalize` (`bool`, défaut `False`) : si `True`, affiche des pourcentages entre `0` et `1` par ligne au lieu des nombres bruts (utile quand une classe a beaucoup plus d'images qu'une autre).
  - `title` (`str`, défaut `'Confusion matrix'`) : titre du graphique.
  - `cmap` (`str`, défaut `'Blues'`) : palette de couleurs `matplotlib`.
  - `figsize` (`tuple[int, int] | None`) : taille de la figure en pouces, par ex. `(4, 4)`.
- **Ce qu'elle retourne :** crée la figure active dans `matplotlib` (que vous pouvez ensuite sauvegarder sur disque avec `plt.savefig(...)`).
- **Exemple concret :**
```python
import matplotlib
matplotlib.use("Agg")  # Mode sans écran pour sauvegarder en fichier PNG
import matplotlib.pyplot as plt

interp.plot_confusion_matrix(figsize=(4, 4))
plt.savefig("confusion_matrix.png", bbox_inches="tight")
plt.close()
```

---

## 3. Sous le capot : comment fonctionnent `verify_images` et `ClassificationInterpretation` ?

1. **`verify_images(fns)`** utilise `fastcore.xtras.parallel` pour inspecter plusieurs fichiers en même temps avec `PIL.Image.open(fn).verify()`. Cette méthode lit uniquement les en-têtes et marqueurs du fichier image sans décoder tous les pixels en mémoire : c'est donc très rapide.
   > *Remarque :* certaines corruptions très subtiles au milieu d'un JPEG n'apparaissent qu'au décodage complet des pixels (`im.load()`).
2. **`ClassificationInterpretation.from_learner(learn)`** appelle en interne `learn.get_preds(dl=dl, with_input=False, with_loss=True, with_decoded=True)` dans un bloc `torch.no_grad()` (pour ne pas gaspiller de RAM à calculer des gradients), puis calcule la matrice et les `top_losses` via `torch.topk(interp.losses, k)`.

---

## 4. Pièges classiques à éviter

1. **Bloquer un script serveur sur `plt.show()`** : si vous exécutez votre script en ligne de commande ou sur un serveur sans écran, placez `matplotlib.use("Agg")` *avant* `import matplotlib.pyplot as plt`, puis utilisez `plt.savefig(...)` et `plt.close()`.
2. **Oublier de recréer `dls` après suppression** : si vous créez `dls` *avant* de supprimer des fichiers corrompus sur le disque, `dls` garde en mémoire les anciens chemins et plantera en essayant de les ouvrir. Nettoyez **toujours** avant de créer `dls` (ou recréez `dls` après).
3. **Supprimer du jeu de validation les images difficiles** : si une image de validation est bien étiquetée mais que le modèle se trompe dessus, **ne la supprimez surtout pas** ! Sinon vous gonflez artificiellement votre score en trichant. Ne corrigez ou ne supprimez que les vraies erreurs d'étiquetage ou fichiers cassés.

---

## Exercice pratique
Ouvrez [exercice.py](file:///home/pgougne/Documents/fastAI_lesson/lesson1/exercice.py). Le script génère un petit jeu de données dans `data/lesson1_dirty_digits/` contenant volontairement **3 fichiers corrompus** (un fichier vide, un faux `.jpg` contenant du texte HTML 404 et un JPEG tronqué). À vous de les détecter avec `verify_images`, de les supprimer, d'entraîner un modèle et d'analyser ses erreurs avec `ClassificationInterpretation`.
