"""Leçon 4 — Exercice : Construire un DataBlock de zéro, summary() et show_batch()."""

import contextlib
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fastai.vision.all import (
    CategoryBlock,
    DataBlock,
    ImageBlock,
    Normalize,
    RandomSplitter,
    RegexLabeller,
    Resize,
    URLs,
    accuracy,
    aug_transforms,
    get_image_files,
    imagenet_stats,
    resnet18,
    untar_data,
    using_attr,
    vision_learner,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BATCH_PNG = Path(__file__).resolve().parent / "datablock_batch.png"
TARGET_BREEDS = {"Abyssinian", "Bengal", "beagle", "pug"}


def get_pets_subset(path: Path):
    """Sélectionne jusqu'à 50 images par race cible pour garder un entraînement < 30s sur CPU."""
    all_imgs = sorted(get_image_files(path))
    counts = {b: 0 for b in TARGET_BREEDS}
    selected = []
    for img in all_imgs:
        breed = img.name.rsplit("_", 1)[0]
        if breed in TARGET_BREEDS and counts[breed] < 50:
            selected.append(img)
            counts[breed] += 1
    return selected


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = untar_data(URLs.PETS, dest=DATA_DIR)
    images_dir = path / "images"

    # 1. Construire le DataBlock de zéro
    # - blocks : (ImageBlock, CategoryBlock)
    # - get_items : get_pets_subset
    # - splitter : RandomSplitter(valid_pct=0.2, seed=42)
    # - get_y : using_attr(RegexLabeller(r'^(.+)_\d+\.\w+$'), 'name')
    # - item_tfms : Resize(160)
    # - batch_tfms : [*aug_transforms(size=128), Normalize.from_stats(*imagenet_stats)]
    # TODO: À toi de jouer
    dblock = None

    # 2. Déboguer le DataBlock avec dblock.summary(images_dir)
    # On capture la sortie pour la vérifier automatiquement tout en l'affichant
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        # TODO: À toi de jouer — appelle dblock.summary(images_dir)
        pass
    summary_text = buf.getvalue()
    print("=== Résumé DataBlock (extrait) ===")
    print("\n".join(summary_text.splitlines()[:20]))

    # 3. Créer les DataLoaders avec bs=16 et num_workers=0
    # TODO: À toi de jouer
    dls = None
    print("Vocabulaire détecté :", dls.vocab)

    # Sauvegarder un aperçu avec dls.show_batch
    dls.show_batch(max_n=8, nrows=2)
    plt.savefig(BATCH_PNG, bbox_inches="tight")
    plt.close()

    # 4. Entraîner un vision_learner(dls, resnet18, metrics=accuracy) pendant 2 époques
    # TODO: À toi de jouer
    learn = None

    # --- Vérifications automatiques ---
    assert dblock is not None, "dblock doit être défini."
    assert len(summary_text) > 100 and "TensorImage" in summary_text, (
        "dblock.summary(images_dir) doit tracer la pipeline et construire un batch."
    )
    assert dls is not None and set(dls.vocab) == TARGET_BREEDS, (
        f"Vocabulaire attendu {TARGET_BREEDS}, obtenu {set(dls.vocab)}"
    )
    xb, yb = dls.one_batch()
    assert xb.shape[1:] == (3, 128, 128), f"Forme xb attendue (B, 3, 128, 128), obtenu {xb.shape}"
    assert yb.ndim == 1, "CategoryBlock produit des cibles 1D d'indices de classes."
    assert BATCH_PNG.exists(), "L'image show_batch doit être sauvegardée."
    final_acc = float(learn.recorder.values[-1][-1])
    assert final_acc > 0.70, f"Accuracy attendue > 0.70 après 2 époques, obtenu {final_acc:.4f}"
    print("Tous les tests de la Leçon 4 sont passés avec succès !")


if __name__ == "__main__":
    main()
