"""Leçon 1 — Exercice : Nettoyage de fichiers corrompus et ClassificationInterpretation."""

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Indispensable pour sauvegarder des graphiques sans écran
import matplotlib.pyplot as plt
from fastai.vision.all import (
    ClassificationInterpretation,
    ImageDataLoaders,
    Resize,
    URLs,
    accuracy,
    get_image_files,
    resnet18,
    untar_data,
    verify_images,
    vision_learner,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_PNG = Path(__file__).resolve().parent / "confusion_matrix.png"


def prepare_dirty_dataset(src_path: Path, work_dir: Path) -> None:
    """Crée un petit sous-ensemble propre et y injecte 3 fichiers corrompus."""
    if work_dir.exists():
        shutil.rmtree(work_dir)

    for split, limit in [("train", 80), ("valid", 30)]:
        for cls in ["3", "7"]:
            dest_cls = work_dir / split / cls
            dest_cls.mkdir(parents=True, exist_ok=True)
            files = sorted((src_path / split / cls).glob("*.png"))[:limit]
            for f in files:
                shutil.copy2(f, dest_cls / f.name)

    # Injection de 3 fichiers corrompus réalistes
    (work_dir / "train" / "3" / "corrupt_empty.png").write_bytes(b"")
    (work_dir / "train" / "7" / "corrupt_text.jpg").write_text("404 Not Found", encoding="utf-8")
    (work_dir / "valid" / "3" / "corrupt_truncated.jpg").write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    src_path = untar_data(URLs.MNIST_SAMPLE, data=DATA_DIR)
    work_dir = DATA_DIR / "lesson1_dirty_digits"
    prepare_dirty_dataset(src_path, work_dir)

    # 1. Lister toutes les images dans work_dir avec get_image_files
    # TODO: À toi de jouer
    all_files = get_image_files(work_dir)
    print(f"Nombre total de fichiers trouvés avant nettoyage : {len(all_files)}")

    # 2. Détecter les images corrompues avec verify_images puis les supprimer du disque
    # Indice : failed = verify_images(all_files) puis failed.map(Path.unlink)
    # TODO: À toi de jouer
    failed = verify_images(all_files)
    failed.map(Path.unlink)
    print(f"Fichiers corrompus détectés et supprimés : {len(failed)}")

    # Vérification qu'il ne reste plus d'image corrompue
    remaining_failed = verify_images(get_image_files(work_dir))
    print("Fichiers corrompu restant", len(remaining_failed))
    # 3. Charger les DataLoaders sur le dossier nettoyé
                                                # Indice : item_tfms=Resize(64), bs=16, num_workers=0

    # TODO: À toi de jouer
    dls = ImageDataLoaders.from_folder(
        work_dir,
        item_tfms=Resize(64),
        bs=16,
        num_workers=4
    )

    # 4. Créer le Learner (resnet18, metrics=accuracy) et entraîner 2 époques (fit_one_cycle)
    # TODO: À toi de jouer
    learn = vision_learner(dls, resnet18, metrics=accuracy)
    learn.fit_one_cycle(2, 1e-3)

    # 5. Construire l'objet ClassificationInterpretation
    # TODO: À toi de jouer
    interp = ClassificationInterpretation.from_learner(learn, ds_idx=1, dl=None, act=None)

    # 6. Extraire la matrice de confusion, les paires les plus confondues et le top 5 des pertes
    # TODO: À toi de jouer
    cm = interp.confusion_matrix()
    confused = interp.most_confused(min_val=1)
    top_losses, top_idxs = interp.top_losses(k=5)
    print("Matrice de confusion :\n", cm)
    print("Paires les plus confondues :", confused)
    print("Top 5 losses :", top_losses.tolist())

    # 7. Sauvegarder la matrice de confusion dans OUTPUT_PNG
    interp.plot_confusion_matrix(figsize=(4, 4))
    plt.savefig(OUTPUT_PNG, bbox_inches="tight")
    plt.close()
    pred_img = get_image_files(work_dir / "valid")[0]
    pred_class, _, probs = learn.predict(pred_img)
    print("class:", pred_class, "| Probbility:", probs, "| on image:", pred_img)
    # --- Vérifications automatiques ---
    assert len(failed) == 3, f"3 fichiers corrompus étaient attendus, détecté {len(failed)}"
    assert len(remaining_failed) == 0, "Il reste des fichiers corrompus après nettoyage !"
    assert dls is not None and len(dls.train_ds) == 160 and len(dls.valid_ds) == 60
    assert cm is not None and cm.shape == (2, 2), f"Forme de matrice attendue (2, 2), obtenu {cm.shape}"
    assert int(cm.sum()) == len(dls.valid_ds), "La somme de la matrice doit égaler la taille du valid_ds."
    assert len(top_losses) == 5 and len(top_idxs) == 5, "On attend 5 éléments pour top_losses(5)."
    assert OUTPUT_PNG.exists(), "Le fichier confusion_matrix.png doit être généré."
    print("Tous les tests de la Leçon 1 sont passés avec succès !")


if __name__ == "__main__":
    main()
