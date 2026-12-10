"""Leçon 3 — Solution : lr_find, fit_one_cycle, freeze/unfreeze et LR différentiels (slice)."""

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
    learn.create_opt()

    # 1. Groupes de paramètres après freeze()
    n_groups = len(learn.opt.param_groups)
    frozen_body_weights = count_non_bn_trainable(learn.opt.param_groups[0])
    head_weights = count_non_bn_trainable(learn.opt.param_groups[-1])
    print(f"Nombre de param_groups : {n_groups}")
    print(f"Poids conv entraînables -> Groupe 0 (body): {frozen_body_weights}, Groupe 2 (head): {head_weights}")

    # 2. Recherche du LR optimal
    suggested = learn.lr_find(suggest_funcs=(valley, slide, steep, minimum), show_plot=True)
    plt.savefig(LR_PLOT_PNG, bbox_inches="tight")
    plt.close()

    raw_valley = suggested.valley.item() if hasattr(suggested.valley, "item") else float(suggested.valley)
    lr_val = min(max(raw_valley, 5e-4), 5e-3)
    print(f"Suggested LRs : {suggested} | lr_val retenu : {lr_val:.5f}")

    # 3. Phase 1 : entraînement de la tête (body gelé)
    learn.fit_one_cycle(1, lr_max=lr_val)

    # 4. Phase 2 : dégel du body complet
    learn.unfreeze()
    unfrozen_body_weights = count_non_bn_trainable(learn.opt.param_groups[0])
    print(f"Après unfreeze -> Poids conv entraînables Groupe 0 : {unfrozen_body_weights:,}")

    # 5. Fine-tuning avec taux différentiels
    learn.fit_one_cycle(2, lr_max=slice(lr_val / 100, lr_val))

    # 6. Vérification des hypers par groupe et des courbes 1cycle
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
