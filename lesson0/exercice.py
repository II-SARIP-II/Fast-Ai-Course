"""Leçon 0 — Exercice : Environnement, DataLoaders et anatomie d'un Learner."""

from pathlib import Path
import torch
from fastai.vision.all import (
    ImageDataLoaders,
    Resize,
    URLs,
    accuracy,
    default_device,
    get_image_files,
    resnet18,
    untar_data,
    vision_learner,
)

# Dossier partagé pour les données locales (fastAI_lesson/data)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main():
    # 1. Vérification du matériel
    print(f"PyTorch : {torch.__version__} | CUDA dispo : {torch.cuda.is_available()}")
    device = default_device()
    print(f"Device fastai utilisé : {device}")

    # 2. Téléchargement du dataset léger MNIST_SAMPLE (chiffres 3 et 7)
    # TODO: À toi de jouer — utilise untar_data avec URLs.MNIST_SAMPLE et dest=DATA_DIR
    path = None

    # 3. Chargement des images via ImageDataLoaders.from_folder
    # Indice : dossiers train='train', valid='valid', item_tfms=Resize(64), bs=32, num_workers=0
    # TODO: À toi de jouer
    dls = None

    # 4. Inspection d'un batch PyTorch sous le capot
    # TODO: À toi de jouer — récupère xb, yb avec dls.one_batch()
    xb, yb = None, None
    print(f"Forme xb : {xb.shape}, dtype : {xb.dtype}")
    print(f"Forme yb : {yb.shape}, vocab : {dls.vocab}")

    # 5. Création du Learner avec resnet18 et la métrique accuracy
    # TODO: À toi de jouer
    learn = None

    # Vérifions la séparation body (learn.model[0]) / head (learn.model[1])
    # TODO: À toi de jouer — compte le nombre de paramètres entraînables (requires_grad=True)
    # dans learn.model[0] (body) et dans learn.model[1] (head)
    body_trainable = None
    head_trainable = None
    print(f"Paramètres entraînables -> Body: {body_trainable}, Head: {head_trainable}")

    # 6. Entraînement rapide d'une époque avec fit_one_cycle(1, 1e-3)
    # TODO: À toi de jouer

    # 7. Prédiction sur une image du dossier valid
    sample_img = get_image_files(path / "valid")[0]
    # TODO: À toi de jouer — appelle learn.predict(sample_img)
    pred_class, pred_idx, probs = None, None, None
    print(f"Image : {sample_img.name} -> Prédit : {pred_class} (probs={probs.tolist()})")

    # --- Vérifications automatiques ---
    assert path is not None and path.exists(), "Le chemin du dataset doit exister."
    assert dls is not None and dls.c == 2, f"On attend 2 classes (3 et 7), obtenu {getattr(dls, 'c', None)}"
    assert xb.ndim == 4 and xb.shape[1:] == (3, 64, 64), f"Forme xb inattendue : {xb.shape}"
    assert yb.ndim == 1 and yb.shape[0] == xb.shape[0], f"Forme yb inattendue : {yb.shape}"
    assert learn is not None and len(learn.model) == 2, "Le modèle doit avoir 2 blocs : body et head."
    assert head_trainable > 0, "La tête du modèle doit être entraînable."
    assert body_trainable < sum(p.numel() for p in learn.model[0].parameters()), (
        "Le body doit être partiellement/majoritairement gelé avant unfreeze()."
    )
    final_acc = float(learn.recorder.values[-1][-1])
    assert final_acc > 0.85, f"Accuracy attendue > 0.85 après 1 époque, obtenu {final_acc:.4f}"
    assert pred_class in dls.vocab, "pred_class doit appartenir au vocabulaire."
    assert abs(float(probs.sum()) - 1.0) < 1e-4, "Les probabilités doivent sommer à 1."
    print("Tous les tests de la Leçon 0 sont passés avec succès !")


if __name__ == "__main__":
    main()
