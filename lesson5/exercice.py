"""Leçon 5 — Exercice : Classification multi-label, BCEWithLogitsLossFlat et seuil de décision."""

import os
import random
import shutil
from functools import partial
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageDraw
from fastai.vision.all import (
    BCEWithLogitsLossFlat,
    ColReader,
    ColSplitter,
    DataBlock,
    ImageBlock,
    MultiCategoryBlock,
    Normalize,
    Resize,
    accuracy_multi,
    imagenet_stats,
    resnet18,
    vision_learner,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def generate_multilabel_shapes_dataset(work_dir: Path, n_samples: int = 240) -> pd.DataFrame:
    """Génère un dataset multi-label (formes + couleurs) et son CSV d'annotations."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    img_dir = work_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)
    rows = []
    shapes = ["circle", "square", "triangle"]
    colors = {"red": (220, 45, 45), "blue": (45, 95, 225)}

    for idx in range(n_samples):
        img = Image.new("RGB", (96, 96), (242, 242, 242))
        draw = ImageDraw.Draw(img)

        chosen_shapes = rng.sample(shapes, k=rng.choice([1, 2]))
        chosen_color = rng.choice(list(colors.keys()))
        rgb = colors[chosen_color]

        for pos_idx, shape in enumerate(chosen_shapes):
            cx = 28 if (len(chosen_shapes) == 2 and pos_idx == 0) else (68 if len(chosen_shapes) == 2 else 48)
            cy = rng.randint(36, 60)
            r = 16
            if shape == "circle":
                draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=rgb)
            elif shape == "square":
                draw.rectangle((cx - r, cy - r, cx + r, cy + r), fill=rgb)
            else:
                draw.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=rgb)

        fname = f"img_{idx:03d}.png"
        img.save(img_dir / fname)
        labels_str = " ".join(sorted(chosen_shapes) + [chosen_color])
        rows.append({"fname": f"images/{fname}", "labels": labels_str, "is_valid": idx >= int(0.8 * n_samples)})

    df = pd.DataFrame(rows)
    df.to_csv(work_dir / "labels.csv", index=False)
    return df


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    work_dir = DATA_DIR / "lesson5_multilabel"
    df = generate_multilabel_shapes_dataset(work_dir)
    print(f"Dataset multi-label généré : {len(df)} images, exemple :")
    print(df.head(3))

    # 1. Construire le DataBlock multi-label depuis le DataFrame
    # - blocks=(ImageBlock, MultiCategoryBlock)
    # - splitter=ColSplitter('is_valid')
    # - get_x=ColReader('fname', pref=str(work_dir) + os.sep)
    # - get_y=ColReader('labels', label_delim=' ')
    # - item_tfms=Resize(64)
    # - batch_tfms=[Normalize.from_stats(*imagenet_stats)]
    # TODO: À toi de jouer
    dblock = None

    dls = dblock.dataloaders(df, bs=16, num_workers=0)
    xb, yb = dls.one_batch()
    print(f"Vocabulaire ({dls.c} classes) : {dls.vocab}")
    print(f"Forme yb : {yb.shape}, dtype : {yb.dtype}, exemple yb[0] : {yb[0].tolist()}")

    # 2. Créer le vision_learner avec loss_func=BCEWithLogitsLossFlat()
    #    et metrics=partial(accuracy_multi, thresh=0.5)
    # TODO: À toi de jouer
    learn = None

    # 3. Entraîner 3 époques avec fine_tune(3, base_lr=3e-3)
    # TODO: À toi de jouer

    # 4. Récupérer les probabilités de validation avec learn.get_preds()
    #    et trouver le meilleur seuil parmi [0.3, 0.4, 0.5, 0.6, 0.7]
    # TODO: À toi de jouer
    preds, targs = None, None
    best_thresh, best_acc = 0.5, 0.0
    for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
        # Indice : preds contient déjà les probabilités (sigmoid=False ici !)
        acc = float(accuracy_multi(preds, targs, thresh=t, sigmoid=False))
        print(f"Seuil {t:.1f} -> accuracy_multi = {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_thresh = t

    print(f"Meilleur seuil sur valid : {best_thresh:.1f} (accuracy_multi={best_acc:.4f})")

    # --- Vérifications automatiques ---
    assert dls.c == 5, f"5 étiquettes attendues (blue, circle, red, square, triangle), obtenu {dls.c}"
    assert yb.dtype == torch.float32 and yb.shape == (xb.shape[0], 5), (
        f"MultiCategoryBlock doit produire des tenseurs float32 (B, 5), obtenu {yb.shape}, {yb.dtype}"
    )
    assert torch.all((yb == 0) | (yb == 1)), "Les cibles multi-hot ne doivent contenir que 0 et 1."
    assert isinstance(learn.loss_func, BCEWithLogitsLossFlat), "La loss doit être BCEWithLogitsLossFlat."
    assert float(preds.min()) >= 0.0 and float(preds.max()) <= 1.0, (
        "learn.get_preds() doit renvoyer des probabilités dans [0, 1] grâce à activation=sigmoid."
    )
    assert best_acc > 0.85, f"accuracy_multi attendue > 0.85, obtenu {best_acc:.4f}"
    print("Tous les tests de la Leçon 5 sont passés avec succès !")


if __name__ == "__main__":
    main()
