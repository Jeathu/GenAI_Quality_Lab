# GenAI Quality Lab — metal_nut (MVTec AD)

**Auteurs : Bademba SANGARE et Jeathusan KUGATHAS** — Master 2 IA générative

**Question :** des défauts synthétiques (diffusion, VAE) améliorent-ils la détection de défauts sur des
images réelles inédites d'écrous métalliques ?

Le prototype comprend :
- un moteur de génération à deux familles, **diffusion** (SD-Turbo en image-to-image) et **VAE** entraîné ici ;
- un module de détection, avec un **classifieur supervisé ResNet18** comparé sur plusieurs scénarios et une référence **PatchCore** non supervisée ;
- un **assistant textuel** (LLM local via Ollama) qui rédige un rapport à partir des résultats mesurés, vérifie chaque nombre et exige une validation humaine ;
- une **application web Gradio** : inspection d'une image, consultation des résultats, génération et export du rapport en PDF.

<img src="report/image/app.png" alt="Architecture du prototype" width="600"/>





Le rapport technique, avec le schéma d'architecture, est [report/Rapport_GenAI_Quality_Lab_KUGATHAS_SANGARE.pdf](report/Rapport_GenAI_Quality_Lab_KUGATHAS_SANGARE_M2BD_Paris8.pdf).

## Démarrage rapide : tester en local sans relancer les expériences

Le zip contient déjà les modèles entraînés (`results/models/`) et tous les résultats (`results/metrics/`).
Il suffit d'installer l'environnement et de télécharger les images (≈ 10 min).
Il faut **Python 3.12**.

macOS / Linux :
```bash
# 1. Créer l'environnement virtuel avec Python 3.12
python3.12 -m venv .venv

# 2. Activer l'environnement virtuel
source .venv/bin/activate

# 3. Installer les dépendances
python -m pip install -r requirements.txt

# 4. Télécharger les données MVTec (metal_nut, environ 160 Mo)
python scripts/download_data.py

# 5. Lancer l'application
python app/app.py

# 6. Exécuter les tests
python -m pytest -q tests

```

Ouvrir ensuite l'application dans le navigateur : http://127.0.0.1:7860


Windows (PowerShell) :
```powershell
# 1. Créer l'environnement virtuel avec Python 3.12
py -3.12 -m venv .venv

# 2. Activer l'environnement virtuel
.\.venv\Scripts\Activate.ps1

# 3. Installer les dépendances
python -m pip install -r requirements.txt

# 4. Télécharger les données MVTec (metal_nut, environ 160 Mo)
python scripts\download_data.py

# 5. Lancer l'application
python app\app.py
```

À lire : le rapport `report/Rapport_GenAI_Quality_Lab_KUGATHAS_SANGARE.pdf`. Le notebook du prof (`notebooks/03_Starter_Notebook.ipynb`) a été
exécuté avec `CATEGORY = "metal_nut"`. Sans GPU NVIDIA ni Mac Apple Silicon, tout tourne sur CPU :
l'application reste utilisable, mais relancer les expériences (`./run_all.sh`) serait très long.

## Installation

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Données : `python scripts/download_data.py` télécharge `metal_nut` depuis le site de MVTec
(https://www.mvtec.com/company/research/datasets/mvtec-ad, licence CC BY-NC-SA 4.0) et l'extrait dans
`data/metal_nut/{train,test,ground_truth}`.

Modèles pré-entraînés, téléchargés automatiquement au premier lancement :
- `stabilityai/sd-turbo` (≈ 2,4 Go en fp16, licence Stability AI Community, usage de recherche non commercial) ;
- poids ImageNet torchvision de ResNet18 et WideResNet50-2 (licence BSD).

Assistant, optionnel : installer [Ollama](https://ollama.com) puis lancer `ollama pull qwen3:4b`.
Sans Ollama, l'assistant utilise un gabarit déterministe.

## Reproduire les expériences

```bash
./run_all.sh          # ≈ 1 h 30 sur MacBook Air M5, 16 Go de mémoire unifiée (MPS)
```

| Étape | Script | Rôle |
|---|---|---|
| 1 | `scripts/s01_generate.py` | Découpage train/val/test **figé avant toute génération** (graine 42), puis génération diffusion (grille force × pas × graine), VAE (températures) et témoin d'augmentation classique, **à partir du train seulement** |
| 2 | `scripts/s02_patchcore.py` | Référence PatchCore (aucun défaut utilisé) et qualité des synthétiques (diversité, C2ST, part jugée anormale) |
| 3 | `scripts/s03_param_study.py` | Choix des paramètres de génération **sur la validation** |
| 4 | `scripts/s04_final_eval.py` | 4 scénarios × 5 graines × 3 régimes, évaluation **unique** sur le test |

Tous les paramètres sont dans [src/gql/config.py](src/gql/config.py). Les résultats sont écrits dans
`results/metrics/`, avec `final_results.json` comme source unique pour le rapport et l'assistant. Durée, RAM et
mémoire GPU de chaque étape sont dans `results/metrics/ressources_mesurees.json`. Les scripts lancés à la
main demandent `PYTHONPATH=src` (déjà réglé dans `run_all.sh`).

## Application

```bash
.venv/bin/python app/app.py      # http://127.0.0.1:7860
```

- **Inspection** : envoyer une image et obtenir le score PatchCore, la carte de chaleur et la probabilité de
  défaut des classifieurs S0 et S2 (seuils fixés sur la validation), puis exporter un rapport d'inspection en
  PDF. Les erreurs sont gérées : fichier absent, corrompu, trop petit, trop grand ou trop allongé, et modèle
  manquant.
- **Résultats** : conclusion et écarts d'AUROC avec S0, tableau des scénarios, qualité des synthétiques.
- **Rapport** : génération par le LLM local, contrôles à examiner, validation humaine (relecteur obligatoire),
  puis export en PDF.
- **API** : Gradio expose `/inspect` (lien « Use via API » en bas de page ; client Python `gradio_client`).

## Tests

```bash
.venv/bin/python -m pytest -q tests
```

Les tests vérifient :
- le déterminisme du découpage ;
- l'absence de fuite (toute image synthétique dérive d'une image du train) ;
- que le vérificateur de nombres détecte les chiffres inventés, les faits sans source et les contradictions
  avec le verdict calculé ;
- que les réponses du LLM qui ne respectent pas le schéma JSON sont rejetées ;
- que la validation exige un relecteur ;
- la gestion des entrées invalides.

## Organisation

```text
src/gql/       config.py      chemins, graines, hyperparamètres
               data.py        découpage figé, chargement, outils d'image
               generation.py  diffusion SD-Turbo, VAE, augmentation classique
               detection.py   PatchCore, classifieur ResNet18, inspection d'une image
               evaluation.py  métriques, bootstrap, scénarios
               assistant.py   rapport structuré, vérification, validation humaine
scripts/       étapes s01 → s04, téléchargement des données
notebooks/     notebook de départ fourni par le prof (exécuté sur metal_nut)
app/app.py     application Gradio (lance les 3 onglets)
app/ui/        onglets inspection, résultats, rapport + export PDF
tests/         tests du protocole
results/       split.csv, metrics/  (models/ et synthetic/ hors Git)
report/        rapport technique (PDF et Word), avec le schéma d'architecture
```

## Déclaration des ressources externes et des outils d'IA

- Données : MVTec AD, catégorie metal_nut (Bergmann et al., CVPR 2019), sous licence CC BY-NC-SA 4.0.
  Elles ne sont pas redistribuées.
- Modèles : SD-Turbo (Stability AI) ; ResNet18 et WideResNet50-2 ImageNet (torchvision) ; Qwen3-4B via
  Ollama (licence Apache 2.0).
- Code : PatchCore réimplémenté de façon simplifiée d'après Roth et al. (2022) ; SDEdit (Meng et al., 2022)
  via `diffusers` ; aucun code tiers copié.
- Outils d'IA : Nous nous sommes aidés de Gemini pour le code (offre étudiant) pour mieux comprendre les notions du cours. Nous avons relu et vérifié chaque étape pour bien comprendre le projet. Ça nous a beaucoup aidés à faire le lien avec les cours, et nous avons beaucoup appris.
