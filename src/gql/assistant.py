# Assistant : génère un rapport à partir des résultats mesurés, puis vérifie les chiffres
import datetime as dt
import json
import re

import pandas as pd
import requests

from . import config as C

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "qwen3:4b"
SCEN_LABEL = {"S0_reel": "S0 réel seul", "S1_reel+classique": "S1 réel + augmentation classique",
              "S2_reel+diffusion": "S2 réel + diffusion", "S3_reel+vae": "S3 réel + VAE"}
REGIME_LABEL = {"tous_defauts": "tous les défauts réels du train", "k2_defauts_par_type": "2 défauts réels par type",
                "k1_defaut_par_type": "1 défaut réel par type"}
SECTIONS = {"resume": "Résumé", "faits_observes": "Faits observés", "hypotheses_a_verifier": "Hypothèses à vérifier",
            "informations_manquantes": "Informations manquantes", "recommandations": "Recommandations"}
LIST_KEYS = ["hypotheses_a_verifier", "informations_manquantes", "recommandations"]

# format de réponse imposé au LLM
TEXT_LIST = {"type": "array", "items": {"type": "string"}}
SCHEMA = {
    "type": "object",
    "properties": {
        "resume": {"type": "string"},
        "faits_observes": {"type": "array", "items": {
            "type": "object", "properties": {"affirmation": {"type": "string"}, "sources": TEXT_LIST},
            "required": ["affirmation", "sources"]}},
        **{k: TEXT_LIST for k in LIST_KEYS},
    },
    "required": list(SECTIONS),
}

SYSTEM = (
    "Tu es un ingénieur qualité qui rédige un rapport technique en français. Tu réponds uniquement en JSON "
    "selon le schéma demandé. Tu n'utilises QUE les faits fournis : chaque nombre écrit doit être recopié "
    "exactement depuis un fait, et chaque affirmation de « faits_observes » liste les identifiants de ses faits "
    "dans « sources ». Une explication possible va dans « hypotheses_a_verifier », jamais dans les faits. "
    "Ce qui n'a pas été mesuré va dans « informations_manquantes ». Respecte le verdict calculé."
)


def load_results():
    path = C.METRICS_DIR / "final_results.json"
    if not path.exists():
        raise FileNotFoundError("Résultats absents : lancer scripts/s04_final_eval.py")
    return json.loads(path.read_text())


def build_facts(res):
    facts = []

    def add(text, value):
        facts.append({"id": f"F{len(facts) + 1}", "text": text, "value": value})

    sel = res["selected_configs"]
    add("Configuration de diffusion retenue sur la validation", sel["diffusion"])
    add("Configuration VAE retenue sur la validation", sel["vae"])
    add("Nombre de graines d'entraînement par scénario", len(res["seeds"]))
    add("Nombre d'images de test", int(sum(res["test_composition"].values())))
    add("Nombre d'images saines dans le test", int(res["test_composition"].get("good", 0)))
    for regime, R in res["regimes"].items():
        add(f"Défauts réels d'entraînement — régime « {REGIME_LABEL[regime]} »", R["n_real_defects_train"])
        for sc, S in R["scenarios"].items():
            lab = f"{SCEN_LABEL[sc]} ({REGIME_LABEL[regime]})"
            add(f"{lab} : images synthétiques ajoutées", S["n_synthetic"])
            for m in ("auroc", "ap", "f1", "precision", "recall"):
                add(f"{lab} : {m.upper()} test moyenne", round(S["test"][m]["mean"], 3))
                add(f"{lab} : {m.upper()} test écart-type", round(S["test"][m]["std"], 3))
            for d in C.DEFECT_TYPES:
                add(f"{lab} : rappel test sur le défaut {d} (moyenne)", round(S["test"][f"recall_{d}"]["mean"], 3))
        for sc, cmp in R["comparisons_vs_S0"].items():
            lab = f"{SCEN_LABEL[sc]} vs S0 ({REGIME_LABEL[regime]})"
            add(f"{lab} : différence d'AUROC (ensemble des graines)", round(cmp["diff"], 3))
            add(f"{lab} : IC 95 % bas de la différence d'AUROC", round(cmp["ci_low"], 3))
            add(f"{lab} : IC 95 % haut de la différence d'AUROC", round(cmp["ci_high"], 3))
    pc = res["patchcore_reference"]["test"]
    for m in ("auroc", "f1", "recall", "precision"):
        add(f"PatchCore (non supervisé, sans défaut) : {m.upper()} test", round(pc[m], 3))
    quality = C.METRICS_DIR / "synthetic_quality.csv"
    if quality.exists():
        q = pd.read_csv(quality).set_index("config")
        for cfg in (sel["diffusion"], sel["vae"], "classic"):
            add(f"Synthétiques {cfg} : AUROC réel-vs-synthétique (C2ST, 0,5 = indiscernable)",
                round(q.loc[cfg, "c2st_auroc"], 3))
            add(f"Synthétiques {cfg} : part jugée anormale par PatchCore", round(q.loc[cfg, "patchcore_anomalous_rate"], 3))
            add(f"Synthétiques {cfg} : durée de génération par image (s)", round(q.loc[cfg, "gen_time_s_per_img"], 2))
    return facts


def computed_verdict(res):
    lines = []
    for regime, R in res["regimes"].items():
        for sc in ("S2_reel+diffusion", "S3_reel+vae", "S1_reel+classique"):
            c = R["comparisons_vs_S0"][sc]
            # significatif seulement si l'intervalle à 95 % ne contient pas 0
            if c["ci_low"] > 0:
                v = "amélioration significative"
            elif c["ci_high"] < 0:
                v = "dégradation significative"
            else:
                v = "pas de différence significative"
            lines.append(f"- {SCEN_LABEL[sc]} vs S0 ({REGIME_LABEL[regime]}) : ΔAUROC = {c['diff']:+.3f} "
                         f"[IC95 {c['ci_low']:+.3f} ; {c['ci_high']:+.3f}] → **{v}**")
    return "\n".join(lines)


def build_prompt(facts, verdict):
    # on retire les faits peu utiles pour garder un prompt court (les identifiants ne changent pas)
    useful = [f for f in facts
              if not re.search(r"(PRECISION|AP) test|(RECALL|F1) test écart-type", f["text"])
              and not ("rappel test sur le défaut" in f["text"] and "S0" not in f["text"] and "S2" not in f["text"])]
    ft = "\n".join(f"[{f['id']}] {f['text']} = {f['value']}" for f in useful)
    return (
        f"FAITS MESURÉS :\n{ft}\n\nVERDICT CALCULÉ (à respecter, ne pas contredire) :\n{verdict}\n\n"
        "Contexte : catégorie metal_nut de MVTec AD. Question : les défauts synthétiques améliorent-ils la "
        "détection sur des images réelles inédites ? Classifieur ResNet18 affiné ; PatchCore comme référence.\n\n"
        "Champs attendus :\n"
        "- resume : 2 à 3 phrases ;\n"
        "- faits_observes : 6 à 10 affirmations courtes avec leurs sources ;\n"
        "- hypotheses_a_verifier : 2 à 4 explications possibles, formulées comme des hypothèses ;\n"
        "- informations_manquantes : 2 à 4 éléments non mesurés ;\n"
        "- recommandations : 2 à 4 recommandations.\n"
        'Exemple fictif de fait observé : {"affirmation": "Le scénario X obtient une AUROC de 0.912.", '
        '"sources": ["F99"]}'
    )


def parse_output(txt, facts):
    # rejette (ValueError) toute réponse qui ne respecte pas le schéma
    try:
        out = json.loads(txt)
    except json.JSONDecodeError:
        raise ValueError("réponse non JSON")
    if not isinstance(out, dict) or any(k not in out for k in SECTIONS):
        raise ValueError("champs manquants")
    ids = {f["id"] for f in facts}
    for item in out["faits_observes"]:
        if not isinstance(item, dict) or not set(item.get("sources", [])) <= ids:
            raise ValueError("fait observé mal formé ou source inexistante")
    if not all(isinstance(x, str) for k in LIST_KEYS for x in out[k]):
        raise ValueError("listes de textes attendues")
    return {k: out[k] for k in SECTIONS}


def call_llm(prompt, facts, model=DEFAULT_MODEL, attempts=2):
    error = None
    for i in range(attempts):
        # température 0 = décodage glouton : la même consigne donne la même réponse
        r = requests.post(OLLAMA_URL, timeout=900, json={
            "model": model, "stream": False, "think": False, "format": SCHEMA,
            "options": {"temperature": 0, "seed": i, "num_ctx": 12288},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]})
        r.raise_for_status()
        try:
            return parse_output(r.json()["message"]["content"], facts)
        except ValueError as e:
            error = e
    raise ValueError(f"réponse du LLM rejetée : {error}")


def template_report(facts):
    # rapport de secours, sans LLM
    by_text = {f["text"]: f for f in facts}
    observed = []
    for regime in ("tous_defauts", "k1_defaut_par_type"):
        for lab in SCEN_LABEL.values():
            m = by_text[f"{lab} ({REGIME_LABEL[regime]}) : AUROC test moyenne"]
            s = by_text[f"{lab} ({REGIME_LABEL[regime]}) : AUROC test écart-type"]
            observed.append({"affirmation": f"{lab}, {REGIME_LABEL[regime]} : AUROC test moyenne {m['value']} "
                                            f"(écart-type {s['value']}).", "sources": [m["id"], s["id"]]})
    pc = by_text["PatchCore (non supervisé, sans défaut) : AUROC test"]
    observed.append({"affirmation": f"PatchCore, entraîné sans aucun défaut, atteint une AUROC test de {pc['value']}.",
                     "sources": [pc["id"]]})
    return {"resume": "Quatre scénarios d'entraînement sont comparés sur le même test réel. "
                      "La conclusion est donnée par le verdict calculé ci-dessus.",
            "faits_observes": observed,
            "hypotheses_a_verifier": ["Les performances proches du maximum laissent peu de place à un gain des "
                                      "données synthétiques."],
            "informations_manquantes": ["Résultats sur d'autres catégories de MVTec AD.",
                                        "Résultats sur des images de production réelles."],
            "recommandations": ["Valider sur un test plus grand avant toute décision industrielle."]}


def numbers(text):
    # nombres isolés (pas ceux d'un identifiant comme S0, F12 ou diff_s0.75_n4) ; on ignore 0 à 3 et 95 (IC 95 %)
    found = []
    for m in re.finditer(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)?(?!\w)", text):
        v = float(m.group(0).replace(",", "."))
        if not ((v.is_integer() and 0 <= v <= 3) or v == 95):
            found.append((m.group(0), v))
    return found


def close(v, ref):
    # tolère l'arrondi et l'écriture en pourcentage
    try:
        r = float(ref)
    except (TypeError, ValueError):
        return False
    return abs(v - r) <= 0.0015 + 1e-9 or abs(v - 100 * r) <= 0.15 or abs(v - r) / max(abs(r), 1e-9) < 1e-3


def verify_report(content, facts, verdict=""):
    by_id = {f["id"]: f for f in facts}
    claims = []

    def check(text, section, sources=None):
        if sources == []:
            claims.append({"nombre": "—", "sources": "", "statut": "fait sans source", "contexte": text[:140]})
        for raw, v in numbers(text):
            if sources is None:  # hors faits observés : le nombre doit exister dans les faits
                status = "présent dans les faits" if any(close(v, f["value"]) for f in facts) else "NON VÉRIFIABLE"
            elif any(close(v, by_id[s]["value"]) for s in sources):
                status = "vérifié"
            else:
                status = "absent des faits cités"
            claims.append({"nombre": raw, "sources": ", ".join(sources or []), "statut": status,
                           "contexte": f"{section} : {text[:120]}"})

    check(content["resume"], "Résumé")
    for item in content["faits_observes"]:
        check(item["affirmation"], "Faits observés", item["sources"])
    for key in LIST_KEYS:
        for txt in content[key]:
            check(txt, SECTIONS[key])

    # le texte ne doit pas annoncer une amélioration significative absente du verdict
    if verdict and "amélioration significative" not in verdict:
        texts = [content["resume"], *content["recommandations"], *(x["affirmation"] for x in content["faits_observes"])]
        for txt in texts:
            if re.search(r"amélior\w*\s+(?:\w+\s+)?significativ|amélioration\s+significative", txt, re.I):
                claims.append({"nombre": "—", "sources": "", "statut": "contredit le verdict calculé",
                               "contexte": txt[:140]})

    bad = sum(c["statut"] not in ("vérifié", "présent dans les faits") for c in claims)
    return {"n_numbers": sum(c["nombre"] != "—" for c in claims), "n_problems": bad, "claims": claims}


def generate_report(model=DEFAULT_MODEL, use_llm=True):
    res = load_results()
    facts, verdict = build_facts(res), computed_verdict(res)
    content, source, note = None, "gabarit", ""
    if use_llm:
        try:
            content = call_llm(build_prompt(facts, verdict), facts, model)
            source = f"llm:{model}"
        except (requests.RequestException, ValueError) as e:
            # Ollama absent, modèle non téléchargé ou réponse rejetée
            note = f"Repli sur le gabarit ({type(e).__name__} : {str(e)[:120]})."
    if content is None:
        content = template_report(facts)
    return {"content": content, "verdict": verdict, "facts": facts, "verification": verify_report(content, facts, verdict),
            "source": source, "note": note, "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "validated": False}


def validate(report, reviewer, reviewed, comment=""):
    # validation humaine : un relecteur nommé confirme avoir relu le rapport et les problèmes signalés
    if not reviewer.strip():
        raise ValueError("Indiquer le nom du relecteur.")
    if not reviewed:
        raise ValueError("Cocher la case de relecture avant de valider.")
    return {**report, "validated": True, "reviewer": reviewer.strip(), "comment": comment,
            "validated_at": dt.datetime.now().isoformat(timespec="seconds")}


def to_markdown(report):
    status = (f"VALIDÉ par {report['reviewer']} le {report['validated_at']}" if report.get("validated")
              else "BROUILLON — NON VALIDÉ PAR UN HUMAIN")
    c, v = report["content"], report["verification"]
    body = [f"## Résumé\n{c['resume']}\n", "## Faits observés"]
    body += [f"- {x['affirmation']} [{', '.join(x['sources'])}]" for x in c["faits_observes"]]
    for key in LIST_KEYS:
        body += [f"\n## {SECTIONS[key]}"] + [f"- {x}" for x in c[key]]
    problems = "\n".join(f"| {x['nombre']} | {x['sources']} | {x['statut']} | {x['contexte']} |"
                         for x in v["claims"] if x["statut"] != "vérifié") or "| — | — | aucun | — |"
    facts = "\n".join(f"| {f['id']} | {f['text']} | {f['value']} |" for f in report["facts"])
    note = f"\n> {report['note']}\n" if report.get("note") else ""
    newline = "\n"
    return f"""# Rapport GenAI Quality Lab — metal_nut

**Statut : {status}**
Généré le {report['generated_at']} — rédaction : {report['source']}
Vérification automatique : {v['n_numbers']} nombres contrôlés, {v['n_problems']} problème(s).
{note}
## Verdict calculé (déterministe, non généré)
{report['verdict']}

{newline.join(body)}

---
## Annexe A — Contrôles non vérifiés
| Nombre | Sources citées | Statut | Contexte |
|---|---|---|---|
{problems}

## Annexe B — Faits mesurés (source : results/metrics/final_results.json)
| Id | Fait | Valeur |
|---|---|---|
{facts}

## Validation humaine
- Relecteur : {report.get('reviewer', '—')}
- Commentaire : {report.get('comment', '') or '—'}
"""
