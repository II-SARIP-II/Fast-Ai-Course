# Leçon 5 — Classification Multi-Label (`MultiCategoryBlock`, `BCEWithLogitsLossFlat`)

## Objectifs de la leçon
1. Distinguer la classification multi-classe (exclusive) de la classification multi-label (étiquettes multiples simultanées).
2. Construire un `DataBlock` avec `MultiCategoryBlock` et `ColReader(..., label_delim=' ')`.
3. Comprendre le fonctionnement sous le capot de `BCEWithLogitsLossFlat` (Sigmoid + Binary Cross-Entropy) et de l'encodage *multi-hot*.
4. Optimiser le seuil de décision (`thresh`) sur le jeu de validation avec `accuracy_multi`.

---

## 1. Pourquoi le multi-label est omniprésent en production ?

Dans la vraie vie, une image contient rarement un seul concept :
- **E-commerce** : une photo de vêtement possède simultanément les tags `robe`, `rouge`, `manches_courtes`, `coton`.
- **Modération de contenu** : une image peut être à la fois `violence` et `texte_offensant`, ou **aucune** des catégories connues (`[0, 0, 0]`).
- **Imagerie médicale** : une radiographie peut révéler à la fois `pneumonie` et `cardiomégalie`.

Contrairement à `Softmax` (où la somme des probabilités vaut 1 et où augmenter la probabilité d'une classe réduit celle des autres), le **multi-label** traite chaque étiquette comme une décision binaire indépendante.

*(Note : sur des benchmarks académiques comme Pascal VOC, on utilise souvent `URLs.PASCAL_2007` avec exactement la même architecture `DataBlock` que ci-dessous.)*

---

## 2. Sous le capot : `MultiCategoryBlock` & `BCEWithLogitsLossFlat`

### A. Représentation des cibles (`MultiHot`)
Avec `MultiCategoryBlock`:
1. `MultiCategorize` construit le vocabulaire `dls.vocab` (ex. `['blue', 'circle', 'red', 'square', 'triangle']`, soit `C = 5` classes).
2. `OneHotEncode(c=len(vocab))` transforme une liste d'étiquettes comme `['circle', 'red']` en un tenseur **`float32`** multi-hot :
   ```python
   tensor([0., 1., 1., 0., 0.])
   ```
3. Sur un batch de taille `B`, `yb` a donc la forme **`(B, C)`** en **`torch.float32`** (contrairement à `CategoryBlock` qui produit `(B,)` en `int64`).

### B. Comment fonctionne `BCEWithLogitsLossFlat()` ?
Pour un vecteur de logits bruts $z \in \mathbb{R}^C$ et de cibles $y \in \{0, 1\}^C$, on applique indépendamment sur chaque neurone $k$ :
1. La fonction **Sigmoïde** : $\hat{p}_k = \sigma(z_k) = \frac{1}{1 + e^{-z_k}} \in (0, 1)$
2. L'**Entropie Croisée Binaire (BCE)** :
   $$\mathcal{L}_k = -\left[ y_k \log(\hat{p}_k) + (1 - y_k) \log(1 - \hat{p}_k) \right]$$

Pour éviter les instabilités numériques ($\log(0)$), PyTorch fusionne les deux opérations dans `F.binary_cross_entropy_with_logits`.
`BCEWithLogitsLossFlat` de `fastai` ajoute deux commodités essentielles :
- il aplatit les tenseurs si nécessaire (`Flat`) ;
- il attache `activation = torch.sigmoid` et `decodes` avec seuil `thresh=0.5`, de sorte que `learn.get_preds()` renvoie directement des **probabilités entre 0 et 1** (et non des logits bruts).

### C. Métrique `accuracy_multi` et tuning du seuil
`accuracy_multi(inp, targ, thresh=0.5, sigmoid=True)` :
- applique `sigmoid(inp) > thresh` pour obtenir des booléens `0/1` par classe,
- puis calcule la proportion globale d'éléments corrects sur l'ensemble de la matrice `(B, C)`.

En production, le seuil par défaut `0.5` est rarement optimal (surtout si certaines étiquettes sont rares ou si les faux négatifs coûtent plus cher que les faux positifs). On balaye donc des seuils sur `preds, targs = learn.get_preds()` (sur validation !) pour maximiser `accuracy_multi` ou le F1-score.

---

## 3. Pièges classiques à éviter

1. **Passer `metrics=accuracy` au lieu de `metrics=accuracy_multi`** : `accuracy` attend des cibles 1D d'indices entiers et applique `argmax`, ce qui échoue ou n'a aucun sens en multi-label ! Utilisez `partial(accuracy_multi, thresh=0.5)` (ou `accuracy_multi` directement).
2. **Oublier `label_delim=' '` dans `ColReader`** : sans délimiteur, `fastai` considère la chaîne `"circle red"` comme une unique classe nommée `"circle red"` !
3. **Optimiser le seuil sur le jeu de test** : ajustez le seuil sur `valid` (ou via validation croisée), jamais sur le jeu d'évaluation final.

---

## Exercice pratique
Pour que l'exercice tourne en moins de 30 secondes sans télécharger 1,6 Go (Pascal VOC), `exercice.py` génère automatiquement un petit jeu de données réaliste dans `data/lesson5_multilabel/` (240 images de formes géométriques colorées + fichier `labels.csv` avec plusieurs étiquettes par image). Vous allez construire le `DataBlock` multi-label, vérifier l'encodage multi-hot, entraîner le modèle et trouver le meilleur seuil de décision sur validation.
