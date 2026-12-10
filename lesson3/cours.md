# Leçon 3 — Taux d'Apprentissage (`lr_find`), `fit_one_cycle` & Fine-Tuning (`slice`)

## Objectifs de la leçon
1. Comprendre comment fonctionne `lr_find()` sous le capot et interpréter les heuristiques (`valley`, `slide`, `steep`, `minimum`).
2. Comprendre la politique **1cycle** (`fit_one_cycle()`) et l'évolution inverse du Learning Rate et du Momentum.
3. Maîtriser le *Fine-Tuning* manuel : `freeze()`, `unfreeze()` et les taux d'apprentissage différentiels avec `slice(lr_min, lr_max)`.

---

## 1. Pourquoi le Learning Rate est l'hyperparamètre n°1 en production ?

En Deep Learning, le **taux d'apprentissage (LR)** contrôle la taille du pas de mise à jour des poids lors de la descente de gradient :
$$\theta_{t+1} = \theta_t - \eta \nabla_\theta \mathcal{L}$$
- **Trop petit** ($\eta = 10^{-7}$) : l'entraînement stagne, vous brûlez des heures de GPU pour rien.
- **Trop grand** ($\eta = 10^{-1}$) : les poids divergent (*gradient explosion*), la `loss` passe à `NaN`.

En production, deviner un LR au hasard est une perte de temps : `fastai` automatise sa découverte avec `lr_find()`.

---

## 2. Sous le capot : `lr_find()`, `fit_one_cycle()` et `slice()`

### A. Comment fonctionne `learn.lr_find()` ?
Implémenté via le callback `LRFinder` (inspiré des travaux de Leslie Smith) :
1. Avant de commencer, `fastai` **sauvegarde** l'état initial du modèle et de l'optimiseur dans un fichier temporaire (pour ne pas polluer vos poids).
2. Il démarre à un LR minuscule (`start_lr=1e-7`) et augmente le LR de façon **exponentielle** à chaque mini-batch jusqu'à `end_lr=10` (sur `num_it=100` itérations).
3. À chaque batch, il enregistre une *loss* lissée exponentiellement (`smooth_loss`). Si `smooth_loss > 4 * best_loss`, il s'arrête immédiatement (`stop_div=True`).
4. À la fin, il restaure les poids initiaux et renvoie un `SuggestedLRs` calculé par plusieurs heuristiques :
   - **`valley`** (recommandé par défaut) : cherche la plus longue "vallée" de descente stable.
   - **`slide`** : analyse l'intervalle de pente glissante.
   - **`steep`** : point où la pente descendante est la plus forte.
   - **`minimum`** : minimum global divisé par 10 (souvent trop agressif).

### B. Comment fonctionne `fit_one_cycle()` ?
Contrairement à un LR constant ou simplement décroissant, `fit_one_cycle(n_epoch, lr_max)` utilise deux courbes en miroir gérées par le callback `ParamScheduler` (cosinus *annealing*) :
1. **Learning Rate (`lr`)** :
   - **Warmup (~25 % premiers pas)** : monte doucement de `lr_max / 25` jusqu'à `lr_max`. Cela évite de déstabiliser les poids au début quand les gradients sont grands.
   - **Annealing (~75 % derniers pas)** : redescend suivant une courbe en cosinus vers une valeur quasi nulle (`lr_max / 25 / 1e5`) pour converger finement dans un minimum plat (meilleure généralisation).
2. **Momentum (`mom`)** :
   - Évolue en sens **inverse** : baisse de `0.95` à `0.85` quand le LR est au maximum (pour explorer agilement), puis remonte à `0.95` quand le LR baisse (pour stabiliser la trajectoire).

### C. `freeze()`, `unfreeze()` et taux différentiels `slice(lr_low, lr_high)`
Dans un CNN pré-entraîné (ex. `resnet18`), toutes les couches n'ont pas le même besoin d'adaptation :
- **Couches basses (`model[0][:6]`)** : détectent des motifs universels (bords, angles, textures). Elles ont besoin d'un tout petit LR (`lr_low`).
- **Couches intermédiaires (`model[0][6:]`)** : détectent des formes plus complexes (yeux, roues, courbes). LR intermédiaire.
- **Tête (`model[1]`)** : spécifique à votre tâche métier, initialisée aléatoirement. Elle a besoin d'un grand LR (`lr_high`).

Sous le capot, `vision_learner` applique un `splitter` (`resnet_split`) qui découpe `learn.model` en **3 groupes de paramètres** dans `learn.opt.param_groups` (et leurs hyperparamètres correspondants dans `learn.opt.hypers`).
- `learn.freeze()` : met `requires_grad = False` sur les groupes `0` et `1` (sauf les `BatchNorm`, car `train_bn=True` par défaut dans fastai pour ajuster les statistiques de normalisation). Seul le groupe `2` (la tête) est entraîné.
- `learn.unfreeze()` : remet `requires_grad = True` sur les 3 groupes.
- `lr_max=slice(lr_low, lr_high)` : répartit géométriquement le LR entre les 3 groupes : `[lr_low, sqrt(lr_low * lr_high), lr_high]`.

> **Ce que fait `learn.fine_tune(epochs, base_lr)` :** il enchaîne simplement `freeze()` -> `fit_one_cycle(1, base_lr)` -> `unfreeze()` -> `fit_one_cycle(epochs, slice(base_lr/100, base_lr))` (avec `lr_mult=100` par défaut).

---

## 3. Pièges classiques à éviter

1. **Appeler `unfreeze()` puis garder un LR uniforme élevé** (ex. `fit_one_cycle(5, 1e-2)`) : vous risquez le *catastrophic forgetting*, en écrasant les filtres pré-entraînés sur ImageNet. Utilisez toujours `slice(lr/100, lr)` après `unfreeze()`.
2. **Accéder à `learn.opt.param_groups[i]['lr']` comme en PyTorch pur** : dans l'optimiseur `fastai`, `opt.param_groups` ne contient que les listes de tenseurs, et les hyperparamètres (`lr`, `mom`, `wd`) sont stockés dans **`learn.opt.hypers[i]['lr']`**.
3. **Lancer `lr_find()` avec trop peu de batchs** : si votre dataset a moins de 5–10 mini-batchs par époque, réduisez `bs` afin que `lr_find()` ait assez de points pour tracer une courbe exploitable.

---

## Exercice pratique
Dans `exercice.py`, vous allez inspecter les 3 groupes de paramètres (`opt.param_groups` et `opt.hypers`), vérifier l'effet de `freeze()` vs `unfreeze()`, trouver le LR optimal avec `lr_find()`, exécuter un fine-tuning manuel en 2 phases avec `slice()`, et vérifier mathématiquement les courbes 1cycle dans `learn.recorder`.
