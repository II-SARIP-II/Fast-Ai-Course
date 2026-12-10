"""Leçon 3 — Exercice : lr_find, fit_one_cycle, freeze/unfreeze et LR différentiels (slice)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fastai.vision.all import (
    ImageDataLoaders,
    Resize,
    URLs,
    accuracy,
    minimum,
    resnet18,
    slide,
    steep,
    untar_data,
    valley,
    vision_learner,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LR_PLOT_PNG = Path(__file__).resolve().parent / "lr_find.png"


def count_non_bn_trainable(param_group) -> int:
    """Compte les paramètres entraînables hors vecteurs 1D (biais/poids BatchNorm)."""
    return sum(p.numel() for p in param_group if p.requires_grad and p.ndim > 1)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = untar_data(URLs.MNIST_SAMPLE, dest=DATA_DIR)

    dls = ImageDataLoaders.from_folder(
        path,
        train="train",
        valid="valid",
        item_tfms=Resize(64),
        bs=32,
        num_workers=0,
        seed=42,
    )

    learn = vision_learner(dls, resnet18, metrics=accuracy)
    # Force la création de l'optimiseur pour inspecter les groupes avant fit()
    learn.create_opt()

    # 1. Inspecter les 3 groupes de paramètres après freeze() (état par défaut de vision_learner)
    n_groups = len(learn.opt.param_groups)
    frozen_body_weights = count_non_bn_trainable(learn.opt.param_groups[0])
    head_weights = count_non_bn_trainable(learn.opt.param_groups[-1])
    print(f"Nombre de param_groups : {n_groups}")
    print(f"Poids conv entraînables -> Groupe 0 (body): {frozen_body_weights}, Groupe 2 (head): {head_weights}")

    # 2. Trouver le learning rate suggéré avec lr_find
    # Indice : suggest_funcs=(valley, slide, steep, minimum), show_plot=True
    # TODO: À toi de jouer
    suggested = None
    plt.savefig(LR_PLOT_PNG, bbox_inches="tight")
    plt.close()

    # Extraire un scalaire float depuis suggested.valley
    raw_valley = suggested.valley.item() if hasattr(suggested.valley, "item") else float(suggested.valley)
    lr_val = min(max(raw_valley, 5e-4), 5e-3)
    print(f"Suggested LRs : {suggested} | lr_val retenu : {lr_val:.5f}")

    # 3. Phase 1 : entraîner 1 époque avec la tête seule (modèle gelé) via fit_one_cycle
    # TODO: À toi de jouer

    # 4. Phase 2 : dégeler tout le modèle avec unfreeze()
    # TODO: À toi de jouer
    unfrozen_body_weights = count_non_bn_trainable(learn.opt.param_groups[0])
    print(f"Après unfreeze -> Poids conv entraînables Groupe 0 : {unfrozen_body_weights}")

    # 5. Entraîner 2 époques avec un taux différentiel slice(lr_val / 100, lr_val)
    # TODO: À toi de jouer

    # 6. Inspecter les hyperparamètres de chaque groupe (learn.opt.hypers) et les courbes 1cycle
    group_lrs = [h["lr"] for h in learn.opt.hypers]
    lrs_history = learn.recorder.lrs
    moms_history = learn.recorder.moms
    print("LRs finaux par groupe :", group_lrs)
    print(f"1cycle LR -> début={lrs_history[0]:.2e}, pic={max(lrs_history):.2e}, fin={lrs_history[-1]:.2e}")
    print(f"1cycle Mom -> début={moms_history[0]:.3f}, creux={min(moms_history):.3f}, fin={moms_history[-1]:.3f}")

    # --- Vérifications automatiques ---
    assert n_groups == 3, f"ResNet18 doit être découpé en 3 groupes, obtenu {n_groups}"
    assert frozen_body_weights == 0 and head_weights > 0, "Le groupe 0 doit être gelé au départ."
    assert unfrozen_body_weights > 0, "Après unfreeze(), le groupe 0 doit être entraînable."
    assert LR_PLOT_PNG.exists(), "Le graphique lr_find.png doit être généré."
    assert group_lrs[0] < group_lrs[1] < group_lrs[2], (
        f"Les LR différentiels doivent être strictement croissants entre groupes : {group_lrs}"
    )
    assert max(lrs_history) > lrs_history[0] and max(lrs_history) > lrs_history[-1], (
        "fit_one_cycle doit monter puis descendre le LR."
    )
    assert min(moms_history) < moms_history[0] and min(moms_history) < moms_history[-1], (
        "fit_one_cycle doit baisser puis remonter le momentum."
    )
    final_acc = float(learn.recorder.values[-1][-1])
    assert final_acc > 0.92, f"Accuracy finale attendue > 0.92, obtenu {final_acc:.4f}"
    print("Tous les tests de la Leçon 3 sont passés avec succès !")


if __name__ == "__main__":
    main()
