# Données : liste des images, découpage train / val / test, chargement et outils d'image
import zlib

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from . import config as C


def build_manifest():
    rows = []
    for src in ("train", "test"):
        for p in sorted((C.DATA_DIR / src).glob("*/*.png")):
            defect = p.parent.name
            mask = C.DATA_DIR / "ground_truth" / defect / f"{p.stem}_mask.png"
            rows.append({"path": str(p.relative_to(C.ROOT)), "source_split": src, "defect": defect,
                         "label": int(defect != "good"),
                         "mask_path": str(mask.relative_to(C.ROOT)) if mask.exists() else ""})
    if not rows:
        raise FileNotFoundError(f"Aucune image dans {C.DATA_DIR} : lancer scripts/download_data.py")
    return pd.DataFrame(rows)


def make_split(manifest, seed=C.SPLIT_SEED):
    rng = np.random.default_rng(seed)
    df = manifest.copy()
    df["split"] = ""

    # images saines : 180 en train, 25 en val, le reste en test
    good = df.index[df.label == 0].to_numpy().copy()
    rng.shuffle(good)
    n_tr, n_va = C.GOOD_COUNTS["train"], C.GOOD_COUNTS["val"]
    df.loc[good[:n_tr], "split"] = "train"
    df.loc[good[n_tr:n_tr + n_va], "split"] = "val"
    df.loc[good[n_tr + n_va:], "split"] = "test"

    # défauts : 40 / 20 / 40 % pour chaque type
    for d in sorted(df.loc[df.label == 1, "defect"].unique()):
        idx = df.index[df.defect == d].to_numpy().copy()
        rng.shuffle(idx)
        a = int(round(len(idx) * C.DEFECT_FRACTIONS[0]))
        b = a + int(round(len(idx) * C.DEFECT_FRACTIONS[1]))
        df.loc[idx[:a], "split"] = "train"
        df.loc[idx[a:b], "split"] = "val"
        df.loc[idx[b:], "split"] = "test"
    return df.sort_values(["split", "defect", "path"]).reset_index(drop=True)


def load_split():
    if not C.SPLIT_CSV.exists():
        make_split(build_manifest()).to_csv(C.SPLIT_CSV, index=False)
    return pd.read_csv(C.SPLIT_CSV, keep_default_na=False)


def train_only(df):
    # seule porte d'accès des générateurs : ils ne voient jamais val ni test
    return df[df.split == "train"].copy()


def load_rgb(path, size=None):
    with Image.open(C.ROOT / path) as im:
        im = im.convert("RGB")
        if size:
            im = im.resize((size, size), Image.BICUBIC)
        return im.copy()


def load_mask(path, size=None):
    with Image.open(C.ROOT / path) as im:
        im = im.convert("L")
        if size:
            im = im.resize((size, size), Image.NEAREST)
        return (np.asarray(im) > 127).astype(np.float32)


def foreground_mask(img, thr=45):
    # l'écrou est clair sur un fond sombre
    return (np.asarray(img.convert("L"), dtype=np.float32) > thr).astype(np.float32)


def rotate_pair(img, mask, angle):
    # les coins découverts par la rotation prennent la couleur du fond
    bg = tuple(int(v) for v in np.median(np.asarray(img)[:20, :20].reshape(-1, 3), 0))
    img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=bg)
    m = Image.fromarray((mask * 255).astype(np.uint8)).rotate(angle, resample=Image.NEAREST)
    return img, (np.asarray(m) > 127).astype(np.float32)


def soft_mask(mask, dilate, feather=6):
    # masque élargi puis flouté, pour un recollage sans bord visible
    m = Image.fromarray((mask * 255).astype(np.uint8))
    if dilate > 0:
        m = m.filter(ImageFilter.MaxFilter(2 * (dilate // 2) + 1))
    m = m.filter(ImageFilter.GaussianBlur(feather))
    return np.asarray(m, dtype=np.float32) / 255.0


def composite(orig, gen, soft):
    # image générée dans le masque, image réelle ailleurs
    a = np.asarray(orig, dtype=np.float32)
    b = np.asarray(gen.resize(orig.size, Image.BICUBIC), dtype=np.float32)
    out = soft[..., None] * b + (1 - soft[..., None]) * a
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def synth_seed(path, k, seed):
    # crc32 et pas hash() : hash() change à chaque lancement de Python
    return seed * 10_000 + k * 101 + zlib.crc32(path.encode()) % 97


def save_synth(img, mask, out_dir, tag, row, k):
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{tag}_{row.defect}_{zlib.crc32(row.path.encode()) % 10**6:06d}_{k}.png"
    img.save(out_dir / name)
    if mask is not None:
        Image.fromarray((mask * 255).astype(np.uint8)).save(out_dir / name.replace(".png", "_mask.png"))
    return str((out_dir / name).relative_to(C.ROOT))
