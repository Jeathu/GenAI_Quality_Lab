# Tests : découpage, absence de fuite, assistant (schéma et vérification), images invalides
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gql import assistant, config as C  # noqa: E402
from gql.data import build_manifest, load_split, make_split, train_only  # noqa: E402
from gql.detection import InputError, check_image  # noqa: E402

needs_data = pytest.mark.skipif(not C.DATA_DIR.is_dir(), reason="données MVTec absentes")
FACTS = [{"id": "F1", "text": "AUROC S0", "value": 0.912}, {"id": "F2", "text": "AUROC S2", "value": 0.934}]


def report(faits=(), reco=()):
    return {"resume": "", "faits_observes": [{"affirmation": a, "sources": s} for a, s in faits],
            "hypotheses_a_verifier": [], "informations_manquantes": [], "recommandations": list(reco)}


@needs_data
def test_split_is_deterministic_and_stratified():
    m = build_manifest()
    a, b = make_split(m), make_split(m)
    assert (a.path == b.path).all() and (a.split == b.split).all()
    for d in C.DEFECT_TYPES:
        assert set(a[a.defect == d].split) == {"train", "val", "test"}


@needs_data
def test_saved_split_matches_recomputation():
    saved, again = load_split(), make_split(build_manifest())
    assert (saved.path == again.path).all() and (saved.split == again.split).all()


def test_train_only_keeps_only_train():
    df = pd.DataFrame({"path": ["a", "b", "c"], "split": ["train", "val", "test"], "label": [0, 1, 1]})
    assert train_only(df).path.tolist() == ["a"]


def test_synthetic_images_come_from_train_only():
    idx = C.SYNTH_DIR / "index.csv"
    if not idx.exists():
        pytest.skip("pas encore de synthétiques")
    split = load_split().set_index("path").split
    assert pd.read_csv(idx).source.map(split).eq("train").all()


def test_verifier_accepts_correct_numbers():
    v = assistant.verify_report(report([("L'AUROC passe de 0.912 à 0.934.", ["F1", "F2"])]), FACTS)
    assert v["n_problems"] == 0 and v["n_numbers"] == 2


def test_verifier_flags_wrong_and_invented_numbers():
    v = assistant.verify_report(report([("AUROC de 0.950.", ["F1"])], ["Un gain de 17.5 points."]), FACTS)
    status = {c["nombre"]: c["statut"] for c in v["claims"]}
    assert status["0.950"] == "absent des faits cités"
    assert status["17.5"] == "NON VÉRIFIABLE"


def test_verifier_ignores_identifiers_and_flags_missing_sources():
    facts = [{"id": "F1", "text": "config", "value": "diff_s0.75_n4_g0"}, {"id": "F2", "text": "durée", "value": 1.48}]
    v = assistant.verify_report(report([("Configuration diff_s0.75_n4_g0 et vae_t1.5, durée 1.48 s.", ["F1", "F2"])]),
                                facts)
    assert [c["statut"] for c in v["claims"]] == ["vérifié"]
    assert assistant.verify_report(report([("Le modèle est meilleur.", [])]), facts)["n_problems"] == 1


def test_verifier_flags_contradiction_with_verdict():
    rep = report()
    rep["resume"] = "Les synthétiques améliorent significativement la détection."
    verdict = "- S2 vs S0 : ΔAUROC = +0.002 [IC95 -0.002 ; +0.010] → **pas de différence significative**"
    assert assistant.verify_report(rep, FACTS, verdict)["n_problems"] == 1
    assert assistant.verify_report(rep, FACTS, verdict.replace("pas de différence", "amélioration"))["n_problems"] == 0


def test_invalid_llm_output_is_rejected():
    assert assistant.parse_output(json.dumps(report([("AUROC 0.912.", ["F1"])])), FACTS)["faits_observes"]
    for bad in ("pas du JSON", json.dumps({"resume": "x"}), json.dumps(report([("AUROC 0.912.", ["F42"])]))):
        with pytest.raises(ValueError):
            assistant.parse_output(bad, FACTS)


def test_validation_requires_reviewer():
    rep = {"verification": {"n_problems": 1}}
    with pytest.raises(ValueError):
        assistant.validate(rep, "  ", True)
    with pytest.raises(ValueError):
        assistant.validate(rep, "Alice", False)
    assert assistant.validate(rep, "Alice", True)["validated"]


def test_invalid_images_are_rejected(tmp_path):
    with pytest.raises(InputError):
        check_image(None)
    (tmp_path / "corrompu.png").write_bytes(b"pas une image")
    Image.new("RGB", (10, 10)).save(tmp_path / "petite.png")
    Image.new("RGB", (400, 100)).save(tmp_path / "allongee.png")
    for name in ("corrompu.png", "petite.png", "allongee.png"):
        with pytest.raises(InputError):
            check_image(tmp_path / name)
    Image.new("RGB", (128, 128)).save(tmp_path / "ok.png")
    assert check_image(tmp_path / "ok.png").size == (128, 128)
