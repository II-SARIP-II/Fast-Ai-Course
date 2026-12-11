"""Leçon 2 — Exercice : Data Augmentation, ItemTransform vs BatchTransform et Presizing."""

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fastai.vision.all import (
    ImageDataLoaders,
    Normalize,
    Resize,
    ResizeMethod,
    URLs,
    accuracy,
    aug_transforms,
    imagenet_stats,
    resnet18,
    untar_data,
    vision_learner,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
AUG_GRID_PNG = Path(__file__).resolve().parent / "augmented_batch.png"


def prepare_small_subset(src_path: Path, work_dir: Path) -> None:
    """Prépare un petit dataset (120 train / 120 valid) pour observer rapidement l'impact des augmentations."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    for split, limit in [("train", 60), ("valid", 60)]:
        for cls in ["3", "7"]:
            dest_cls = work_dir / split / cls
            dest_cls.mkdir(parents=True, exist_ok=True)
            for f in sorted((src_path / split / cls).glob("*.png"))[:limit]:
                shutil.copy2(f, dest_cls / f.name)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    src_path = untar_data(URLs.MNIST_SAMPLE, data=DATA_DIR)
    work_dir = DATA_DIR / "lesson2_small_digits"
    prepare_small_subset(src_path, work_dir)

    # 1. DataLoaders SANS augmentation : Resize(64) uniquement
    # TODO: À toi de jouer — utilise ImageDataLoaders.from_folder avec item_tfms=Resize(64),
    # batch_tfms=[Normalize.from_stats(*imagenet_stats)], bs=16, num_workers=0, seed=42
    dls_no_aug = ImageDataLoaders.from_folder(
        work_dir,
        train="train",
        valid="valid",
        item_tfms=Resize(64),
        batch_tfms=[Normalize.from_stats(*imagenet_stats)],
        bs=32,
        num_workers=4,
        seed=42
    )

    # 2. DataLoaders AVEC Presizing & aug_transforms :
    # - item_tfms : Resize(96, method=ResizeMethod.Squish)
    # - batch_tfms : aug_transforms(size=64, do_flip=False, max_rotate=15.0, max_zoom=1.15, max_lighting=0.2)
    #                + Normalize.from_stats(*imagenet_stats)
    # TODO: À toi de jouer
    dls_aug = ImageDataLoaders.from_folder(
        work_dir,
        train="train",
        valid="valid",
        item_tfms=Resize(96, method=ResizeMethod.Squish),
        batch_tfms=[
            *aug_transforms(
                size=64,
                do_flip=False,
                max_rotate=15.0,
                max_zoom=1.15,
                max_lighting=0.2,
                min_scale=0.75,
            ),
            Normalize.from_stats(*imagenet_stats)],
        bs=32,
        num_workers=4,
        seed=42,
    )

    # 3. Inspection des pipelines internes after_item vs after_batch
    print("Pipeline after_item (CPU) :", dls_aug.train.after_item)
    print("Pipeline after_batch (GPU/Train) :", dls_aug.train.after_batch)
    print("Pipeline after_batch (GPU/Valid) :", dls_aug.valid.after_batch)

    # Sauvegarde d'une grille d'images augmentées (avec unique=True pour voir plusieurs versions d'une image)
    dls_aug.train.show_batch(max_n=9, unique=True)
    plt.savefig(AUG_GRID_PNG, bbox_inches="tight")
    plt.close()

    # 4. Entraîner deux modèles resnet18 identiques pendant 3 époques et comparer les métriques finales
    # TODO: À toi de jouer
    learn_no_aug = vision_learner(dls_no_aug, resnet18, metrics=accuracy)
    learn_aug = vision_learner(dls_aug, resnet18, metrics=accuracy)
    learn_no_aug.fit_one_cycle(3, 1e-3)
    learn_aug.fit_one_cycle(3, 1e-3)

    no_aug_valid_loss, no_aug_acc = learn_no_aug.recorder.values[-1][1], learn_no_aug.recorder.values[-1][2]
    aug_valid_loss, aug_acc = learn_aug.recorder.values[-1][1], learn_aug.recorder.values[-1][2]
    print(f"Sans aug -> valid_loss={no_aug_valid_loss:.4f}, acc={no_aug_acc:.4f}")
    print(f"Avec aug -> valid_loss={aug_valid_loss:.4f}, acc={aug_acc:.4f}")

    # --- Vérifications automatiques ---
    xb_no, _ = dls_no_aug.one_batch()
    xb_aug, _ = dls_aug.one_batch()
    assert xb_no.shape == xb_aug.shape and xb_aug.shape[1:] == (3, 64, 64), (
        f"Les deux pipelines doivent sortir des images (3, 64, 64), obtenu {xb_aug.shape}"
    )
    batch_tfm_names = [type(t).__name__ for t in dls_aug.train.after_batch]
    assert "Flip" not in batch_tfm_names, "do_flip=False doit empêcher tout retournement horizontal des chiffres !"
    assert "RandomResizedCropGPU" in batch_tfm_names, "aug_transforms(size=64) doit injecter RandomResizedCropGPU."
    assert len(learn_no_aug.recorder.values) == 3 and len(learn_aug.recorder.values) == 3
    assert AUG_GRID_PNG.exists(), "La grille d'images augmentées doit être sauvegardée."
    print("Tous les tests de la Leçon 2 sont passés avec succès !")


if __name__ == "__main__":
    main()
