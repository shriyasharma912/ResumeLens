

import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from app.feature_extractor import (
    extract_features_from_resume,
    features_to_model_input,
    FEATURE_NAMES
)


try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False





FEATURE_WEIGHTS = {
    "Skill Count":               2.5,
    "Years of Experience":       3.0,
    "Job Switches":             -1.5,   
    "Education Level":           2.0,
    "Leadership Score":          2.0,
    "Achievement Count":         1.5,
    "Word Count":                0.3,
    "Quantified Achievements":   2.0,
    "Certification Count":       1.5,
    "Project Count":             1.0,
}

IDEAL_VALUES = {
    "Skill Count":               12,
    "Years of Experience":        5,
    "Job Switches":               2,
    "Education Level":            3,
    "Leadership Score":           5,
    "Achievement Count":          4,
    "Word Count":               400,
    "Quantified Achievements":    4,
    "Certification Count":        3,
    "Project Count":              5,
}


def explain_candidate(resume_text: str, match_score: float,
                      model=None, scaler=None,
                      save_graph: bool = True,
                      graphs_dir: str = "app/graphs") -> dict:
    """
    Generate a full explanation of why a candidate got their score.

    Returns:
        explanation dict with positive_factors, negative_factors,
        factor_breakdown, shap_values (if available), advice
    """
    features = extract_features_from_resume(resume_text)
    feat_vec = features_to_model_input(features)

    explanation = {
        "match_score":        match_score,
        "feature_values":     dict(zip(FEATURE_NAMES, feat_vec)),
        "positive_factors":   [],
        "negative_factors":   [],
        "factor_breakdown":   [],
        "shap_available":     False,
        "shap_values":        [],
        "advice":             [],
        "performance_label":  ""
    }

    # ── Rule-based factor scoring ────────────────────────────────────────────
    total_contribution = 0

    for feat_name, value, weight in zip(FEATURE_NAMES, feat_vec, FEATURE_WEIGHTS.values()):
        ideal    = IDEAL_VALUES[feat_name]
        # normalise: how far is actual from ideal (clamped 0-1)
        ratio    = min(value / ideal, 1.0) if ideal > 0 else 0
        contribution = round(weight * ratio * 10, 1)  # scale to ~points

        total_contribution += contribution

        factor = {
            "feature":       feat_name,
            "value":         value,
            "ideal":         ideal,
            "contribution":  contribution,
            "direction":     "positive" if contribution >= 0 else "negative"
        }
        explanation["factor_breakdown"].append(factor)

       
        if feat_name == "Job Switches":
            if value <= 2:
                explanation["positive_factors"].append(
                    f"✅ Low job switching ({value}) — shows stability"
                )
            elif value >= 5:
                explanation["negative_factors"].append(
                    f"⚠️  High job switching ({value}) — potential retention risk"
                )
        else:
            pct = int(ratio * 100)
            if ratio >= 0.7:
                explanation["positive_factors"].append(
                    f"✅ {feat_name}: {value} ({pct}% of ideal) — strong"
                )
            elif ratio >= 0.4:
                pass  # neutral — don't clutter
            else:
                explanation["negative_factors"].append(
                    f"❌ {feat_name}: {value} (only {pct}% of ideal) — needs improvement"
                )

    
    if SHAP_AVAILABLE and model is not None and scaler is not None:
        try:
            feat_array  = np.array(feat_vec).reshape(1, -1)
            feat_scaled = scaler.transform(feat_array)

            explainer   = shap.TreeExplainer(model)
            shap_vals   = explainer.shap_values(feat_scaled)

            # For binary classifiers shap_values is a list [class0, class1]
            sv = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0]

            explanation["shap_available"] = True
            explanation["shap_values"]    = [
                {"feature": name, "shap_value": round(float(val), 4)}
                for name, val in zip(FEATURE_NAMES, sv)
            ]

            # Sort by absolute impact
            explanation["shap_values"].sort(
                key=lambda x: abs(x["shap_value"]), reverse=True
            )

           
            if save_graph:
                _save_shap_graph(
                    shap_vals, feat_scaled, FEATURE_NAMES,
                    os.path.join(graphs_dir, "shap_explanation.png")
                )

        except Exception as e:
            explanation["shap_available"] = False
            explanation["shap_error"]     = str(e)

   
    if match_score >= 75:
        explanation["performance_label"] = "🌟 Strong Candidate"
    elif match_score >= 50:
        explanation["performance_label"] = "⚡ Average Candidate"
    else:
        explanation["performance_label"] = "❌ Weak Candidate"

   
    if features["skill_count"] < 5:
        explanation["advice"].append(
            "📌 Add more technical skills to your resume (detected only "
            f"{features['skill_count']} known skills)."
        )
    if features["years_experience"] == 0:
        explanation["advice"].append(
            "📌 Mention years of experience explicitly (e.g. '3 years of experience')."
        )
    if features["quantified_achievements"] == 0:
        explanation["advice"].append(
            "📌 Quantify achievements — e.g. 'improved performance by 30%', "
            "'managed a team of 10'."
        )
    if features["certification_count"] == 0:
        explanation["advice"].append(
            "📌 Add certifications (AWS, Google, Scrum, etc.) to boost score."
        )
    if features["leadership_score"] == 0:
        explanation["advice"].append(
            "📌 Use leadership verbs: led, managed, spearheaded, coordinated."
        )
    if not explanation["advice"]:
        explanation["advice"].append(
            "✅ Resume is well-structured. Keep updating skills and certifications."
        )

    return explanation


def _save_shap_graph(shap_values, feat_scaled, feat_names, filepath):
    """Save SHAP summary bar chart."""
    try:
        sv = shap_values[1] if isinstance(shap_values, list) else shap_values
        mean_abs = np.abs(sv).mean(axis=0) if sv.ndim > 1 else np.abs(sv)
        idx      = np.argsort(mean_abs)[-10:]

        fig, ax = plt.subplots(figsize=(9, 5))
        fig.patch.set_facecolor('#0a0a0f')
        ax.set_facecolor('#13131a')

        colors = ['#00e5a0' if v > 0 else '#ff4d6d'
                  for v in (sv.mean(axis=0) if sv.ndim > 1 else sv)[idx]]

        ax.barh([feat_names[i] for i in idx],
                mean_abs[idx], color=colors, alpha=0.85)
        ax.set_xlabel("Mean |SHAP Value|", color='white')
        ax.set_title("SHAP Feature Importance — Why This Score?",
                     color='white', fontsize=12)
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_edgecolor('#1e1e2e')
        plt.tight_layout()
        plt.savefig(filepath, dpi=150)
        plt.close()
    except Exception:
        pass


def format_explanation(exp: dict) -> str:
    """Return a human-readable explanation string."""
    lines = [
        "─" * 52,
        "  EXPLAINABLE AI — WHY THIS SCORE?",
        "─" * 52,
        f"  Match Score  : {exp['match_score']}%",
        f"  Verdict      : {exp['performance_label']}",
        "",
        "  ✅ POSITIVE FACTORS:",
    ]
    for pf in exp["positive_factors"] or ["  None detected"]:
        lines.append(f"    {pf}")
    lines += ["", "  ❌ AREAS TO IMPROVE:"]
    for nf in exp["negative_factors"] or ["  None detected"]:
        lines.append(f"    {nf}")
    lines += ["", "  📌 ADVICE FOR CANDIDATE:"]
    for a in exp["advice"]:
        lines.append(f"    {a}")
    if exp["shap_available"]:
        lines += ["", "  🔬 TOP SHAP FACTORS:"]
        for sv in exp["shap_values"][:5]:
            direction = "↑" if sv["shap_value"] > 0 else "↓"
            lines.append(
                f"    {direction} {sv['feature']}: {sv['shap_value']:+.4f}"
            )
    lines.append("─" * 52)
    return "\n".join(lines)
