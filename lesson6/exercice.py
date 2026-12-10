"""Leçon 6 — Exercice : Régression sur images avec PointBlock et RegressionBlock."""

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from fastai.vision.all import (
    DataBlock,
    ImageBlock,
    MSELossFlat,
    Normalize,
    PointBlock,
    RandomSplitter,
    RegressionBlock,
    Resize,
    URLs,
    aug_transforms,
    get_image_files,
    imagenet_stats,
    mae,
    resnet18,
    rmse,
    tensor,
    untar_data,
    vision_learner,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
POINTS_PNG = Path(__file__).resolve().parent / "biwi_points_batch.png"


def points_rmse(inp: torch.Tensor, targ: torch.Tensor) -> torch.Tensor:
    """RMSE sécurisé contre le broadcasting (B, 2) vs (B, 1, 2)."""
    return F.mse_loss(inp.reshape(-1), targ.reshape(-1)).sqrt()


def points_mae(inp: torch.Tensor, targ: torch.Tensor) -> torch.Tensor:
    """MAE sécurisé contre le broadcasting (B, 2) vs (B, 1, 2)."""
    return F.l1_loss(inp.reshape(-1), targ.reshape(-1))


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = untar_data(URLs.BIWI_SAMPLE, dest=DATA_DIR)

    # Chargement du dictionnaire filename -> coordonnées (row, col)
    with open(path / "centers.pkl", "rb") as f:
        fn2ctr = pickle.load(f)

    # --- PARTIE A : PointBlock (prédiction de coordonnées 2D (x, y)) ---
    def get_ctr(img_path: Path) -> torch.Tensor:
        pt = fn2ctr[img_path.name]
        # centers.pkl stocke (row, col) = (y, x) ; PointBlock attend (x, y)
        # TODO: À toi de jouer — retourne tensor([float(pt[1]), float(pt[0])])
        return None

    # 1. Construire le DataBlock avec ImageBlock et PointBlock
    # - get_items=get_image_files
    # - splitter=RandomSplitter(valid_pct=0.2, seed=42)
    # - get_y=get_ctr
    # - item_tfms=Resize((120, 160))
    # - batch_tfms=[*aug_transforms(size=(120, 160), max_warp=0), Normalize.from_stats(*imagenet_stats)]
    # TODO: À toi de jouer
    biwi_db = None

    dls_pts = biwi_db.dataloaders(path, bs=16, num_workers=0)
    xb, yb = dls_pts.one_batch()
    print(f"[PointBlock] xb: {xb.shape}, yb: {yb.shape}, min/max yb: {yb.min():.2f}/{yb.max():.2f}")

    dls_pts.show_batch(max_n=4, nrows=1)
    plt.savefig(POINTS_PNG, bbox_inches="tight")
    plt.close()

    # 2. Créer vision_learner avec y_range=(-1, 1), loss_func=MSELossFlat(), metrics=[points_rmse, points_mae]
    # TODO: À toi de jouer
    learn_pts = None

    # Entraîner 2 époques (fine_tune(2, base_lr=5e-3))
    # TODO: À toi de jouer

    pts_rmse_val = float(learn_pts.recorder.values[-1][-2])
    pts_mae_val = float(learn_pts.recorder.values[-1][-1])
    print(f"[PointBlock] Final RMSE={pts_rmse_val:.4f}, MAE={pts_mae_val:.4f}")

    # --- PARTIE B : RegressionBlock (prédiction d'un scalaire continu) ---
    # On prédit uniquement la position horizontale normalisée x_norm dans [-1, 1]
    def get_x_norm(img_path: Path) -> float:
        with Image.open(img_path) as im:
            width, _ = im.size
        pt = fn2ctr[img_path.name]
        x_px = float(pt[1])
        return (x_px / width) * 2.0 - 1.0

    # 3. Construire un DataBlock avec blocks=(ImageBlock, RegressionBlock(n_out=1))
    # Attention : pas de retournement/rotation ici car x_norm n'est pas un PointBlock !
    # Utilise item_tfms=Resize((120, 160)), batch_tfms=[Normalize.from_stats(*imagenet_stats)]
    # TODO: À toi de jouer
    scalar_db = None

    dls_reg = scalar_db.dataloaders(path, bs=16, num_workers=0)
    _, yb_reg = dls_reg.one_batch()
    print(f"[RegressionBlock] yb_reg shape: {yb_reg.shape}, dtype: {yb_reg.dtype}")

    # 4. Créer vision_learner avec y_range=(-1, 1), loss_func=MSELossFlat(), metrics=[rmse, mae]
    # et entraîner 2 époques (fit_one_cycle(2, 3e-3))
    # TODO: À toi de jouer
    learn_reg = None

    reg_rmse_val = float(learn_reg.recorder.values[-1][-2])
    print(f"[RegressionBlock] Final RMSE={reg_rmse_val:.4f}")

    # --- Vérifications automatiques ---
    assert yb.ndim == 3 and yb.shape[1:] == (1, 2), f"PointBlock doit produire (B, 1, 2), obtenu {yb.shape}"
    assert float(yb.min()) >= -1.0 and float(yb.max()) <= 1.0, "PointScaler doit normaliser dans [-1, 1]."
    assert POINTS_PNG.exists(), "L'aperçu biwi_points_batch.png doit être sauvegardé."
    assert pts_rmse_val < 0.35, f"RMSE PointBlock attendue < 0.35, obtenu {pts_rmse_val:.4f}"
    assert yb_reg.dtype == torch.float32, "RegressionBlock doit produire des cibles float32."
    assert reg_rmse_val < 0.35, f"RMSE RegressionBlock attendue < 0.35, obtenu {reg_rmse_val:.4f}"
    print("Tous les tests de la Leçon 6 sont passés avec succès !")


if __name__ == "__main__":
    main()
