#!/usr/bin/env bash
# Reproduit toute la chaîne expérimentale (environ 1 h 30 sur MacBook Air M5, 16 Go).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=src
PY=${PY:-.venv/bin/python}
$PY scripts/s01_generate.py       # découpage figé, puis diffusion, VAE et témoin classique (train uniquement)
$PY scripts/s02_patchcore.py      # référence PatchCore et qualité des synthétiques
$PY scripts/s03_param_study.py    # choix des paramètres sur la validation
$PY scripts/s04_final_eval.py     # comparaison finale sur le test réel
$PY -m pytest -q tests
