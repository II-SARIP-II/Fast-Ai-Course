# Parcours complet fastai (v2) — 21 parties orientées production

Bienvenue dans ce parcours progressif en **21 modules** (`lesson0` à `lesson20`) conçu pour maîtriser **fastai v2** et comprendre son architecture sous-jacente (**PyTorch**, `DataBlock`, `Learner`, `Callbacks`, précision mixte, `timm`, déploiement).

> **Note sur les dossiers :** Les 21 parties correspondent aux répertoires `lesson0/` à `lesson20/`. Tous les jeux de données téléchargés ou générés sont stockés localement dans `data/`.

---

## Prérequis et installation

### 1. Créer un environnement virtuel dédié

Sous Linux / macOS :
```bash
cd fastAI_lesson
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

Sous Windows (PowerShell) :
```powershell
cd fastAI_lesson
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2. Installer les dépendances

**Option A — Avec GPU NVIDIA (CUDA) :**
Installez d'abord PyTorch adapté à votre version de CUDA depuis [pytorch.org](https://pytorch.org/get-started/locally/), puis les bibliothèques complémentaires :
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install fastai timm scikit-learn pandas matplotlib pillow gradio fastapi uvicorn
```

**Option B — CPU uniquement (suffisant pour les leçons 0 à 20) :**
```bash
pip install fastai torch torchvision timm scikit-learn pandas matplotlib pillow gradio fastapi uvicorn
```

### 3. Vérifier l'installation

```bash
python -c "import fastai, torch, timm, sklearn; print('fastai:', fastai.__version__, '| torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
```

---

## Méthodologie de travail

Chaque dossier `lessonX/` contient exactement **3 fichiers** :
1. **`cours.md`** : Le cours théorique et pratique ("pourquoi en production", fonctionnement interne sous le capot, pièges classiques).
2. **`exercice.py`** : Le script d'entraînement à trous avec des balises `# TODO: À toi de jouer` et des `assert` de validation automatique à la fin.
3. **`solution.py`** : La correction complète, fonctionnelle et commentée.

**Workflow recommandé pour chaque leçon :**
1. Lisez `lessonX/cours.md` attentivement.
2. Ouvrez `lessonX/exercice.py` et complétez chaque `# TODO: À toi de jouer`.
3. Exécutez votre code :
   ```bash
   python lessonX/exercice.py
   ```
4. Vérifiez que tous les `assert` passent sans erreur.
5. Comparez votre implémentation avec `lessonX/solution.py` pour découvrir les subtilités éventuelles.

> **Temps d'exécution :** Les exercices `lesson0` à `lesson19` sont dimensionnés pour tourner en **moins de 2 minutes** sur CPU standard (et quelques secondes sur GPU) grâce à des jeux de données légers (`URLs.MNIST_SAMPLE`, `URLs.BIWI_SAMPLE`, etc.) stockés dans `data/`.

---

## Sommaire des 21 parties

### Module 1 : Fondations & API Haut Niveau (Vision)
- **`lesson0/`** — Installation, vérification GPU/CPU, premier classifieur d'images (`vision_learner`, `resnet18`) et anatomie d'un `Learner`.
- **`lesson1/`** — Nettoyage des données réelles : détection d'images corrompues (`verify_images`), matrice de confusion et `ClassificationInterpretation`.
- **`lesson2/`** — Data Augmentation en pratique (`aug_transforms`, `Resize` vs `RandomResizedCrop`, `ItemTransform` vs `BatchTransform`, impact sur le surapprentissage).
- **`lesson3/`** — Taux d'apprentissage (`lr_find()`), `fit_one_cycle()`, et *Fine-Tuning* (`freeze()` vs `unfreeze()`, taux d'apprentissage différentiels avec `slice()`).

### Module 2 : L'API DataBlock (Le cœur de fastai)
- **`lesson4/`** — Construire un `DataBlock` de zéro (`blocks`, `get_items`, `splitter`, `get_y`, `item_tfms`, `batch_tfms`) et déboguer avec `DataBlock.summary()` et `dls.show_batch()`.
- **`lesson5/`** — Classification multi-label (`MultiCategoryBlock`, `BCEWithLogitsLossFlat`, `accuracy_multi`, optimisation du seuil de décision).
- **`lesson6/`** — Régression sur images (`PointBlock` pour les coordonnées et `RegressionBlock` pour les scalaires, `y_range`, métriques RMSE/MAE).
- **`lesson7/`** — Segmentation d'images (`SegmentationDataLoaders`, masques pixel par pixel, `unet_learner`).

### Module 3 : Données Tabulaires & Séries Temporelles
- **`lesson8/`** — Traitement des données tabulaires (`TabularPandas`, `Categorify`, `FillMissing`, `Normalize`, séparation variables catégorielles/continues).
- **`lesson9/`** — Entraînement sur données tabulaires (`tabular_learner`, *Embeddings* catégoriels) et combinaison avec Random Forest / XGBoost.
- **`lesson10/`** — Systèmes de recommandation / Filtrage collaboratif (`CollabDataLoaders`, `collab_learner`, produits scalaires, biais et facteurs latents).

### Module 4 : Traitement du Langage Naturel (NLP)
- **`lesson11/`** — Tokenisation, numericalisation et `TextDataLoaders` sur textes réels.
- **`lesson12/`** — Transfer Learning en NLP avec ULMFiT (`language_model_learner` puis `text_classifier_learner`, adaptation au domaine).

### Module 5 : Sous le capot (PyTorch, Callbacks & Production)
- **`lesson13/`** — Pont `fastai` / `PyTorch` pur : créer un `nn.Module` personnalisé et l'entraîner avec `Learner`.
- **`lesson14/`** — Fonctions de perte (*Loss functions*) personnalisées et métriques métiers sur mesure.
- **`lesson15/`** — Écrire ses propres `Callbacks` (`before_batch`, `after_loss`, `EarlyStoppingCallback`, `SaveModelCallback`).
- **`lesson16/`** — Précision mixte (`to_fp16()`) et architectures modernes via `timm` (`convnext`, `efficientnet`, `vit`).
- **`lesson17/`** — Jeux de données déséquilibrés et généralisation avancée (`MixUp`, `LabelSmoothingCrossEntropy`, pondération).
- **`lesson18/`** — Exportation (`learn.export()`), inférence en production (`load_learner()`, prédiction fichier unique et batch en mémoire).
- **`lesson19/`** — Interface interactive et API légère autour d'un modèle `fastai` (Gradio / FastAPI).

### Module 6 : Projet Final
- **`lesson20/`** — **Système de Tri Intelligent de Documents & Images** (pipeline complet avec seuil de confiance < 70 % vers `A_Verifier`, exportation et CLI `predict_folder.py`).
