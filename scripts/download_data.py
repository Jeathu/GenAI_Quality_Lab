# Télécharge la catégorie metal_nut de MVTec AD dans data/
import tarfile
import urllib.request
from pathlib import Path

URL = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/metal_nut.tar.xz"
DATA = Path(__file__).resolve().parents[1] / "data"

if (DATA / "metal_nut" / "train").is_dir():
    print("Données déjà présentes.")
else:
    DATA.mkdir(exist_ok=True)
    archive = DATA / "metal_nut.tar.xz"
    print("Téléchargement (environ 160 Mo)...")
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as r:
        archive.write_bytes(r.read())
    print("Extraction...")
    with tarfile.open(archive, "r:xz") as tar:
        tar.extractall(DATA, filter="data")
    archive.unlink()
    print("OK :", DATA / "metal_nut")
