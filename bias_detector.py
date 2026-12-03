"""
bias_detector.py

NOVEL FEATURE — Not present in any referenced ATS paper.

Detects gender-coded language bias in resume ranking.
Inspired by Amazon's 2018 AI hiring scandal where their model
was biased against women. Our system DETECTS and FLAGS this.
"""

import re
from typing import List, Dict

# ── Gender-coded word lists (based on linguistics research) ─────────────────
# Source: Gaucher, Friesen & Kay (2011) - "Evidence That Gendered Wording
# in Job Advertisements Exists and Sustains Gender Inequality"

MASCULINE_CODED = [
    # Agentic words (statistically more used by men)
    "led", "dominated", "champion", "aggressive", "ambitious", "analytical",
    "assertive", "autonomous", "competitive", "confident", "decisive",
    "determined", "driven", "fearless", "independent", "outspoken",
    "principled", "superior", "headstrong", "ninja", "rockstar", "guru",
    "hero", "warrior", "crusade", "battle", "conquer", "attack", "hack"
]

FEMININE_CODED = [
    # Communal words (statistically more used by women)
    "collaborated", "supported", "helped", "assisted", "communicated",
    "cooperative", "committed", "connected", "dependable", "empathetic",
    "inclusive", "interpersonal", "kind", "loyal", "nurture", "patient",
    "pleasant", "polite", "sensitive", "sincere", "sympathetic",
    "team player", "together", "trust", "understanding", "warm", "yield"
]

# Pronouns that reveal gender
MALE_PRONOUNS   = ["he ", "his ", "him ", "himself"]
FEMALE_PRONOUNS = ["she ", "her ", "hers ", "herself"]


def detect_bias(candidates: List[Dict]) -> Dict:
    """
    Analyse a list of ranked candidates for gender bias.

    Each candidate dict must have:
        name        : str
        resume_text : str
        match_score : float

    Returns a bias report dict.
    """
    if not candidates:
        return {"bias_detected": False, "message": "No candidates to analyse"}

    report = {
        "bias_detected": False,
        "bias_level": "None",          # None / Low / Medium / High
        "bias_type": [],               # e.g. ["Gender"]
        "warnings": [],
        "candidate_analysis": [],
        "recommendation": "",
        "fairness_score": 100          # starts at 100, deducted per issue
    }

    male_coded_scores   = []
    female_coded_scores = []
    pronoun_groups      = {"male": [], "female": [], "neutral": []}
    score_gaps          = []

    for cand in candidates:
        text  = cand.get("resume_text", "").lower()
        score = cand.get("match_score", 0)
        name  = cand.get("name", "Unknown")

        # Count gendered word occurrences
        masc_count = sum(1 for w in MASCULINE_CODED if w in text)
        fem_count  = sum(1 for w in FEMININE_CODED  if w in text)

        # Detect pronouns
        has_male   = any(p in text for p in MALE_PRONOUNS)
        has_female = any(p in text for p in FEMALE_PRONOUNS)

        gender_signal = "neutral"
        if has_male and not has_female:
            gender_signal = "male"
            pronoun_groups["male"].append(score)
        elif has_female and not has_male:
            gender_signal = "female"
            pronoun_groups["female"].append(score)
        else:
            pronoun_groups["neutral"].append(score)

        # Classify resume language
        if masc_count > fem_count:
            male_coded_scores.append(score)
            language_type = "masculine-coded"
        elif fem_count > masc_count:
            female_coded_scores.append(score)
            language_type = "feminine-coded"
        else:
            language_type = "neutral"

        report["candidate_analysis"].append({
            "name":              name,
            "score":             score,
            "masculine_words":   masc_count,
            "feminine_words":    fem_count,
            "language_type":     language_type,
            "pronoun_detected":  gender_signal
        })

    # ── Check 1: Score gap between gendered language groups ──────────────────
    if male_coded_scores and female_coded_scores:
        avg_male   = sum(male_coded_scores)   / len(male_coded_scores)
        avg_female = sum(female_coded_scores) / len(female_coded_scores)
        gap        = abs(avg_male - avg_female)

        if gap > 15:
            report["bias_detected"] = True
            report["bias_level"]    = "High"
            report["bias_type"].append("Gender Language Bias")
            report["warnings"].append(
                f"⚠️  HIGH BIAS: Masculine-coded resumes score {gap:.1f}% "
                f"{'higher' if avg_male > avg_female else 'lower'} "
                f"than feminine-coded resumes on average."
            )
            report["fairness_score"] -= 40

        elif gap > 8:
            report["bias_detected"] = True
            report["bias_level"]    = "Medium"
            report["bias_type"].append("Gender Language Bias")
            report["warnings"].append(
                f"⚠️  MEDIUM BIAS: {gap:.1f}% score gap detected between "
                f"masculine and feminine language styles."
            )
            report["fairness_score"] -= 20

        elif gap > 3:
            report["warnings"].append(
                f"ℹ️  LOW BIAS: Minor {gap:.1f}% score gap — monitor carefully."
            )
            report["fairness_score"] -= 5

    # ── Check 2: Pronoun-based score gap ─────────────────────────────────────
    if pronoun_groups["male"] and pronoun_groups["female"]:
        avg_m = sum(pronoun_groups["male"])   / len(pronoun_groups["male"])
        avg_f = sum(pronoun_groups["female"]) / len(pronoun_groups["female"])
        gap2  = abs(avg_m - avg_f)
        if gap2 > 10:
            report["bias_detected"] = True
            report["bias_type"].append("Pronoun Bias")
            report["warnings"].append(
                f"⚠️  Pronoun bias: Resumes with male pronouns average "
                f"{avg_m:.1f}% vs female pronouns {avg_f:.1f}%."
            )
            report["fairness_score"] -= 25

    # ── Check 3: Top-ranked candidates all same language type ────────────────
    if len(candidates) >= 4:
        top4_types = [
            report["candidate_analysis"][i]["language_type"]
            for i in range(min(4, len(report["candidate_analysis"])))
        ]
        if all(t == "masculine-coded" for t in top4_types):
            report["bias_detected"] = True
            report["warnings"].append(
                "⚠️  All top-4 ranked candidates use masculine-coded language. "
                "Consider reviewing ranking criteria."
            )
            report["fairness_score"] -= 20
        elif all(t == "feminine-coded" for t in top4_types):
            report["bias_detected"] = True
            report["warnings"].append(
                "⚠️  All top-4 ranked candidates use feminine-coded language."
            )
            report["fairness_score"] -= 20

    # ── Final fairness score + recommendation ────────────────────────────────
    report["fairness_score"] = max(0, report["fairness_score"])

    if report["fairness_score"] >= 85:
        report["bias_level"]      = "None"
        report["recommendation"]  = "✅ Ranking appears fair. No significant bias detected."
    elif report["fairness_score"] >= 65:
        report["bias_level"]      = "Low"
        report["recommendation"]  = (
            "⚠️ Minor bias signals detected. Review borderline candidates manually."
        )
    elif report["fairness_score"] >= 40:
        report["bias_level"]      = "Medium"
        report["recommendation"]  = (
            "🚨 Moderate bias detected. Recommend blind resume review "
            "(remove names/pronouns before ranking)."
        )
    else:
        report["bias_level"]      = "High"
        report["recommendation"]  = (
            "🔴 HIGH BIAS DETECTED. Strongly recommend human review. "
            "Consider anonymising resumes before AI screening."
        )

    if not report["bias_type"]:
        report["bias_type"] = ["None"]

    return report


def format_bias_report(report: Dict) -> str:
    """Return a human-readable bias report string."""
    lines = [
        "─" * 50,
        f"  BIAS DETECTION REPORT",
        "─" * 50,
        f"  Bias Detected : {'YES' if report['bias_detected'] else 'NO'}",
        f"  Bias Level    : {report['bias_level']}",
        f"  Fairness Score: {report['fairness_score']}/100",
        f"  Bias Types    : {', '.join(report['bias_type'])}",
        "",
    ]
    if report["warnings"]:
        lines.append("  Warnings:")
        for w in report["warnings"]:
            lines.append(f"    {w}")
        lines.append("")
    lines.append(f"  Recommendation: {report['recommendation']}")
    lines.append("─" * 50)
    return "\n".join(lines)
