# Leçon 1 — Nettoyage des Données Réelles & `ClassificationInterpretation`

## Objectifs de la leçon
1. Détecter et supprimer les fichiers corrompus avant l'entraînement avec `verify_images`.
2. Comprendre l'approche *Data-Centric AI* de `fastai` ("entraîner d'abord, nettoyer ensuite grâce au modèle").
3. Analyser les erreurs de classification avec `ClassificationInterpretation`, `confusion_matrix()`, `most_confused()` et `top_losses()`.

---

## 1. Pourquoi le nettoyage est critique en production ?

Dans la vie réelle, vos données viennent du web, d'utilisateurs mobiles, de exports S3 ou de scanners industriels :
- **Fichiers corrompus ou vides** : un JPEG tronqué pendant un téléchargement fait planter le `DataLoader` PyTorch en plein milieu de l'époque 4 (`OSError: image file is truncated`).
- **Faux formats** : une page HTML d'erreur 404 renommée en `.jpg`.
- **Erreurs d'étiquetage (*label noise*)** : dans les grands jeux de données (y compris ImageNet), 3 à 10 % des labels sont ambigus ou erronés.

La philosophie `fastai` est contre-intuitive mais redoutablement efficace :
> **Ne passez pas 2 semaines à inspecter vos images à la main avant d'entraîner.**
> 1. Supprimez d'abord les fichiers techniquement illisibles (`verify_images`).
> 2. Entraînez une baseline rapide (Leçon 0).
> 3. Utilisez le modèle lui-même pour trouver les images suspectes via les plus fortes pertes (`top_losses`).

---

## 2. Sous le capot : `verify_images` et `ClassificationInterpretation`

### A. Comment fonctionne `verify_images(fns)` ?
Sous le capot (`fastai.vision.utils.verify_images`), `fastai` :
1. Lance en parallèle (via `fastcore.xtras.parallel`) la fonction `verify_image(fn)` sur chaque chemin de fichier.
2. `verify_image` ouvre l'image avec `PIL.Image.open(fn)` puis appelle `.verify()`, qui parcourt les en-têtes et les marqueurs de structure du fichier sans tout décoder en tenseurs lourds.
3. Retourne un objet `L` (la liste améliorée de `fastcore`) contenant uniquement les chemins ayant levé une exception. Il suffit ensuite de faire `failed.map(Path.unlink)` pour les supprimer.

> **Attention :** `.verify()` vérifie l'intégrité structurelle (en-têtes, tables), mais certaines corruptions partielles au milieu des pixels JPEG n'apparaissent qu'au décodage complet (`im.load()` ou `PILImage.create(fn)`). Dans des pipelines critiques, on peut compléter `verify_images` par une tentative d'ouverture complète.

### B. Comment fonctionne `ClassificationInterpretation` ?
Quand vous exécutez :
```python
interp = ClassificationInterpretation.from_learner(learn)
```
Voici ce qui se produit en coulisses :
1. `learn.get_preds(dl=dl, with_input=False, with_loss=True, with_decoded=True)` effectue une passe d'inférence complète sur le jeu de validation (par défaut `ds_idx=1`) **sans calculer de gradients** (`torch.no_grad()`).
2. `fastai` stocke :
   - `interp.preds` : les probabilités prédites `(N, C)` (après Softmax).
   - `interp.targs` : les vraies étiquettes `(N,)`.
   - `interp.losses` : la valeur de la *loss* individuelle pour chacun des `N` exemples de validation (`reduction='none'`).
   - `interp.decoded` : l'indice de classe prédit (`preds.argmax(dim=-1)`).
3. `interp.confusion_matrix()` construit un tableau NumPy `(C, C)` où l'élément `(i, j)` est le nombre d'exemples de vraie classe `i` prédits comme classe `j`.
4. `interp.top_losses(k)` appelle simplement `torch.topk(interp.losses, k)` pour renvoyer les `k` pertes les plus élevées et leurs indices dans `dls.valid_ds`. Une perte énorme correspond souvent à :
   - une image mal étiquetée dans le dataset ;
   - une image floue, hors-sujet ou contenant plusieurs classes à la fois ;
   - un cas limite légitime sur lequel le modèle manque de données d'entraînement.

---

## 3. Pièges classiques à éviter

1. **Bloquer un script serveur sur `plt.show()`** : dans un environnement sans interface graphique (SSH, CI/CD, conteneur Docker), `interp.plot_confusion_matrix()` peut ouvrir une fenêtre bloquante ou échouer. Utilisez `matplotlib.use("Agg")` et sauvegardez la figure (`plt.savefig(...)`) puis `plt.close()`.
2. **Nettoyer le jeu de validation en supprimant les cas difficiles** : si vous supprimez du jeu de *validation* les images où le modèle se trompe (alors que leur étiquette est correcte), vous gonflez artificiellement votre score de validation sans améliorer le modèle réel ! Ne corrigez dans `valid` que les **vraies erreurs d'étiquetage**.
3. **Oublier de reconstruire les `DataLoaders` après suppression** : si vous supprimez des fichiers sur disque après avoir créé `dls`, `dls.items` contient encore les anciens chemins et plantera au batch suivant. Reconstruisez `dls` après le nettoyage.

---

## Exercice pratique
Dans `exercice.py`, nous préparons un petit jeu de données dans `data/lesson1_dirty_digits/` contenant volontairement **3 fichiers corrompus**. Vous allez les détecter avec `verify_images`, les supprimer, entraîner un modèle rapide puis analyser ses erreurs via `ClassificationInterpretation`.
