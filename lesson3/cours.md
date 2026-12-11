# Leçon 3 — Taux d'Apprentissage (`lr_find`), `fit_one_cycle` & Fine-Tuning (`slice`)

## Objectifs de la leçon
1. Comprendre intuitivement ce que sont le **Gradient**, le **Learning Rate (taux d'apprentissage)** et le **Momentum**.
2. Savoir utiliser `lr_find()` et lire son graphique (`valley`, `slide`, `steep`, `minimum`).
3. Comprendre pourquoi `fit_one_cycle()` accélère et stabilise l'apprentissage.
4. Maîtriser le **Fine-Tuning** étape par étape : `freeze()`, `unfreeze()`, et les taux d'apprentissage différentiels avec `slice(lr_min, lr_max)`.
5. Connaître chaque fonction de la leçon : paramètres, retour et exemple concret.

---

## 1. Les notions clés expliquées simplement

### A. La Descente de Gradient et le *Learning Rate* ($\eta$)
Imaginez que vous êtes perdu tout en haut d'une montagne dans un épais brouillard, et que vous voulez rejoindre le fond de la vallée (là où la **loss** / l'erreur est la plus basse possible) :
- À vos pieds, vous sentez la pente du terrain : en mathématiques, cette pente s'appelle le **gradient** ($\nabla_\theta \mathcal{L}$).
- Vous faites un pas dans la direction qui descend : la **longueur de ce pas** s'appelle le **taux d'apprentissage** (*Learning Rate*, noté `lr` ou $\eta$).

Tout l'enjeu tient dans la taille de ce pas :
- **Si `lr` est trop petit** (ex. `1e-7`) : vous avancez par pas de fourmi. Au bout de 10 époques, vous n'êtes presque pas descendu.
- **Si `lr` est trop grand** (ex. `1.0`) : vous faites des pas géants, vous traversez toute la vallée et remontez encore plus haut sur le versant opposé ! L'erreur explose (parfois jusqu'à `NaN`, *Not a Number*).
- **Si `lr` est juste bien** (ex. `1e-3`) : vous descendez vite et sûrement vers le fond.

### B. Qu'est-ce que le *Momentum* (`mom`) ?
Reprenons l'image de la montagne, mais remplacez le marcheur par une **lourde boule qui roule** :
- Le **momentum** (entre `0.85` et `0.95`) donne de l'élan à la boule : si la pente va globalement dans la même direction depuis plusieurs étapes, la boule accélère et ne se laisse pas bloquer par de petits cailloux (des mini-batches un peu bruités).

### C. Comment fonctionne `fit_one_cycle()` ?
Au lieu de garder une vitesse constante du début à la fin, la méthode **1cycle** (inventée par Leslie Smith) fait varier le `lr` et le `momentum` comme un athlète sur une piste :
1. **Échauffement (*Warmup*, ~25 % du temps)** : le `lr` démarre bas (`lr_max / 25`) et monte progressivement jusqu'à `lr_max`. Cela évite de partir dans le décor au début quand les poids sont encore mal orientés.
2. **Descente en douceur (*Annealing*, ~75 % du temps)** : le `lr` redescend doucement (en courbe cosinus) jusqu'à presque zéro (`lr_max / 25 / 1e5`), comme un marcheur qui fait des pas de plus en plus petits pour s'arrêter pile au point le plus bas de la vallée.
3. **Le Momentum fait exactement l'inverse** : quand le `lr` est grand, le momentum baisse (`0.95 -> 0.85`) pour que la boule reste maniable dans les virages ; quand le `lr` diminue à la fin, le momentum remonte à `0.95`.

### D. `freeze()`, `unfreeze()` et le *Fine-Tuning* différentiel (`slice`)
Rappelez-vous de la Leçon 0 : `resnet18` a un **Body** (pré-entraîné sur ImageNet) et une **Head** (toute neuve, aléatoire).
`fastai` découpe en fait le modèle en **3 groupes de paramètres** :
- **Groupe 0 (couches basses du Body)** : elles détectent des motifs universels (bords horizontaux, diagonales, contrastes). Ces filtres sont déjà excellents pour n'importe quelle photo : il faut à peine y toucher (très petit `lr`).
- **Groupe 1 (couches profondes du Body)** : elles détectent des formes plus complexes (courbes, boucles, textures). On veut les adapter modérément (`lr` moyen).
- **Groupe 2 (la Head)** : spécifique à votre problème, elle part de zéro. Elle a besoin d'un grand `lr` pour apprendre vite.

La procédure professionnelle en 2 phases est donc :
1. **Phase 1 (`freeze`)** : on bloque les groupes `0` et `1`, et on entraîne uniquement la tête (`Groupe 2`) pendant 1 époque pour qu'elle s'aligne avec le reste du réseau.
2. **Phase 2 (`unfreeze` + `slice`)** : on débloque tout le réseau, et on utilise **`slice(lr_bas, lr_haut)`** pour donner un tout petit `lr` aux premières couches et un grand `lr` à la tête !

---

## 2. Fiches détaillées des fonctions de la Leçon 3

---

### 1. `learn.create_opt()`
**À quoi elle sert ?** Initialise l'optimiseur (`learn.opt`) et crée les 3 groupes de paramètres avant même d'avoir appelé `fit_one_cycle()`. (En temps normal, `fastai` l'appelle tout seul au début du premier `fit`, mais l'appeler explicitement permet d'inspecter `learn.opt.param_groups` avant l'entraînement).

```python
learn.create_opt()
```
- **Paramètres :** aucun.
- **Ce qu'elle retourne :** `None`, mais remplit `learn.opt` avec :
  - `learn.opt.param_groups` : liste de `3` groupes de tenseurs (poids).
  - `learn.opt.hypers` : liste de `3` dictionnaires contenant les réglages (`lr`, `mom`, `wd`) de chaque groupe.
- **Exemple concret :**
```python
learn = vision_learner(dls, resnet18, metrics=accuracy)
learn.create_opt()
print(len(learn.opt.param_groups))  # Sortie : 3
print(learn.opt.hypers[0])          # Affiche {'lr': ..., 'mom': ..., 'wd': ..., ...}
```

---

### 2. `learn.lr_find()`
**À quoi elle sert ?** Fait un « test rapide à blanc » pour trouver automatiquement le meilleur taux d'apprentissage (`lr_max`) sans avoir à deviner au hasard.
Elle part d'un `lr` minuscule (`1e-7`), augmente le `lr` à chaque petit batch jusqu'à `10`, observe quand la *loss* descend le plus franchement puis quand elle commence à exploser, et remet ensuite les poids du modèle exactement comme avant le test !

```python
learn.lr_find(
    start_lr=1e-7,
    end_lr=10,
    num_it=100,
    stop_div=True,
    show_plot=True,
    suggest_funcs=(valley,),
)
```
- **Paramètres :**
  - `start_lr` (`float`, défaut `1e-7`) : `lr` de départ du test.
  - `end_lr` (`float`, défaut `10`) : `lr` maximal testé.
  - `num_it` (`int`, défaut `100`) : nombre de mini-batches parcourus pendant le test.
  - `stop_div` (`bool`, défaut `True`) : arrête le test plus tôt si la *loss* devient plus de 4 fois supérieure au meilleur score (inutile de continuer quand ça explose).
  - `show_plot` (`bool`, défaut `True`) : trace le graphique `Loss` en fonction du `Learning Rate` dans `matplotlib`.
  - `suggest_funcs` (`Callable | tuple`, défaut `(valley,)`) : algorithmes de suggestion automatique. Vous pouvez passer `(valley, slide, steep, minimum)` :
    - `valley` (recommandé) : milieu de la plus longue pente descendante stable.
    - `slide` : analyse la pente sur un intervalle glissant.
    - `steep` : endroit où la courbe descend le plus abruptement.
    - `minimum` : point le plus bas de la courbe, divisé par 10.
- **Ce qu'elle retourne :** un objet `SuggestedLRs` (un tuple nommé) ayant un attribut par fonction passée dans `suggest_funcs` (ex. `suggested.valley`, `suggested.slide`, etc.).
- **Exemple concret :**
```python
from fastai.vision.all import valley, slide, steep, minimum

suggested = learn.lr_find(suggest_funcs=(valley, slide, steep, minimum), show_plot=True)
plt.savefig("lr_find.png", bbox_inches="tight")
plt.close()

print(suggested)
# Exemple : SuggestedLRs(valley=0.001202, slide=0.002089, steep=0.000831, minimum=0.010964)
lr_choisi = float(suggested.valley)
```

---

### 3. `learn.fit_one_cycle()`
**À quoi elle sert ?** Entraîne le modèle pendant `n_epoch` époques en appliquant la courbe 1cycle (montée puis descente en cosinus du `lr`, et courbe inverse pour le `momentum`).

```python
learn.fit_one_cycle(n_epoch, lr_max=None, div=25.0, div_final=1e5, pct_start=0.25, moms=None, ...)
```
- **Paramètres :**
  - `n_epoch` (`int`) : nombre d'époques d'entraînement.
  - `lr_max` (`float | slice | None`) : `lr` maximal au sommet du cycle. Peut être un nombre unique (ex. `1e-3`) ou un `slice(lr_bas, lr_haut)` pour des taux différentiels par groupe.
  - `div` (`float`, défaut `25.0`) : facteur de division pour le `lr` de départ (`lr_début = lr_max / div`).
  - `div_final` (`float`, défaut `1e5`) : facteur de division pour le `lr` de fin (`lr_fin = lr_max / div_final`).
  - `pct_start` (`float`, défaut `0.25`) : proportion du temps passée en phase de montée (25 % par défaut).
  - `moms` (`tuple | None`) : bornes du momentum `(mom_max, mom_min)` (par défaut `(0.95, 0.85)` avec Adam).
- **Ce qu'elle retourne :** `None`, mais met à jour les poids du modèle et enregistre l'historique détaillé pas par pas dans `learn.recorder.lrs`, `learn.recorder.moms` et `learn.recorder.values`.
- **Exemple concret :**
```python
learn.fit_one_cycle(2, lr_max=1e-3)
print(len(learn.recorder.lrs))  # Nombre total de batches exécutés
print(learn.recorder.lrs[0], max(learn.recorder.lrs), learn.recorder.lrs[-1])
```

---

### 4. `learn.freeze()` et `learn.unfreeze()`
**À quoi elles servent ?**
- `learn.freeze()` : **gèle** les groupes `0` et `1` (les couches convolutives du *body* pré-entraîné) en mettant `requires_grad = False`. Seule la tête (`groupe 2`, plus les couches `BatchNorm`) est entraînée. *(C'est l'état par défaut juste après `vision_learner(...)`)*.
- `learn.unfreeze()` : **dégèle** tout le modèle (`requires_grad = True` partout) pour permettre au *body* entier de s'ajuster finement à vos images.

```python
learn.freeze()
learn.unfreeze()
```
- **Paramètres :** aucun.
- **Ce qu'elles retournent :** `None` (modifient le modèle en place).
- **Exemple concret :**
```python
# Phase 1 : tête seule (déjà gelé par défaut, ou learn.freeze())
learn.fit_one_cycle(1, lr_max=2e-3)

# Phase 2 : on débloque tout le réseau
learn.unfreeze()
learn.fit_one_cycle(2, lr_max=slice(2e-5, 2e-3))
```

---

### 5. `slice(lr_low, lr_high)` *(Taux d'apprentissage différentiels)*
**À quoi elle sert ?** `slice` est une fonction standard de Python que `fastai` détourne astucieusement pour répartir automatiquement des vitesses d'apprentissage croissantes sur les 3 groupes de couches du réseau.

```python
slice(start, stop)
```
- **Paramètres :**
  - `start` (`float`) : le tout petit `lr` appliqué au **groupe 0** (les couches de base du *body*).
  - `stop` (`float`) : le grand `lr` appliqué au **groupe 2** (la *head*).
  - *(Et le groupe intermédiaire `1` reçoit automatiquement la moyenne géométrique $\sqrt{\text{start} \times \text{stop}}$).*
- **Ce qu'elle retourne :** un objet Python `slice(start, stop)`. Passé à `lr_max=...`, `fastai` le convertit en 3 `lr` distincts dans `learn.opt.hypers`.
- **Exemple concret :**
```python
# Exemple si lr_val = 1e-3 (0.001) :
# Groupe 0 (couches basses) -> 1e-5 (0.00001)
# Groupe 1 (couches milieu) -> 1e-4 (0.0001)
# Groupe 2 (tête)           -> 1e-3 (0.001)
learn.fit_one_cycle(2, lr_max=slice(1e-3 / 100, 1e-3))

print([h["lr"] for h in learn.opt.hypers])
```

---

### 6. `learn.fine_tune()`
**À quoi elle sert ?** C'est le raccourci tout-en-un qui automatise exactement les deux phases ci-dessus (`freeze` -> 1 époque -> `unfreeze` -> `N` époques avec `slice`).

```python
learn.fine_tune(epochs, base_lr=2e-3, freeze_epochs=1, lr_mult=100, pct_start=0.3, div=5.0, **kwargs)
```
- **Paramètres :**
  - `epochs` (`int`) : nombre d'époques à faire en Phase 2 (après dégel).
  - `base_lr` (`float`, défaut `2e-3`) : `lr` utilisé pour la tête.
  - `freeze_epochs` (`int`, défaut `1`) : nombre d'époques en Phase 1 (modèle gelé).
  - `lr_mult` (`float`, défaut `100`) : facteur de division pour le `lr` des couches basses (`slice(base_lr/lr_mult, base_lr)`).
- **Ce qu'elle retourne :** `None`, mais entraîne le modèle sur `freeze_epochs + epochs` époques au total.
- **Exemple concret :**
```python
# Équivalent à : 1 époque gelée à 2e-3, puis dégel + 3 époques avec slice(2e-5, 2e-3)
learn.fine_tune(3, base_lr=2e-3)
```

---

## 3. Sous le capot : `param_groups` vs `hypers` dans `fastai`

En PyTorch pur, les taux d'apprentissage sont rangés directement à côté des poids dans `optimizer.param_groups[i]['lr']`.
Dans `fastai`, c'est séparé en deux listes parallèles de même longueur (`3` pour `resnet18`) :
1. **`learn.opt.param_groups`** : contient uniquement les listes de tenseurs (les poids du réseau) de chaque groupe.
2. **`learn.opt.hypers`** : contient les dictionnaires de réglages (`{'lr': ..., 'mom': ..., 'wd': ...}`) de chaque groupe. C'est donc dans `learn.opt.hypers[i]['lr']` qu'on lit le `lr` d'un groupe !

*(Note : même lorsque le modèle est gelé avec `freeze()`, les couches `BatchNorm` gardent `requires_grad=True` par défaut car `train_bn=True` dans `fastai`, ce qui leur permet d'ajuster leurs statistiques de moyenne/contraste à vos images. C'est pour cela que l'exercice utilise `p.ndim > 1` pour compter uniquement les vrais poids de convolution).*

---

## 4. Pièges classiques à éviter

1. **Appeler `unfreeze()` puis passer un `lr` unique trop grand** (ex. `learn.fit_one_cycle(5, 1e-2)`) : vous risquez l'oubli catastrophique (*catastrophic forgetting*), en cassant les filtres pré-entraînés sur ImageNet. Utilisez toujours `slice(lr/100, lr)` après `unfreeze()`.
2. **Lire `learn.opt.param_groups[0]['lr']`** : en `fastai`, cela lèvera une erreur car `param_groups[0]` est une liste `L` de tenseurs, pas un dictionnaire. Lisez `learn.opt.hypers[0]['lr']`.
3. **Lancer `lr_find()` sur un minuscule dataset avec un gros `bs`** : s'il n'y a que 2 batches par époque, la courbe sera hachée. Baissez `bs` (ex. `bs=16`) si besoin.

---

## Exercice pratique
Ouvrez [exercice.py](file:///home/pgougne/Documents/fastAI_lesson/lesson3/exercice.py). Vous allez vérifier les 3 groupes de paramètres avant et après `unfreeze()`, trouver le bon `lr` avec `lr_find()`, exécuter vous-même les 2 phases du fine-tuning avec `fit_one_cycle` et `slice(...)`, puis vérifier dans `learn.recorder` que `lr` et `momentum` ont bien suivi la courbe en miroir de 1cycle.
