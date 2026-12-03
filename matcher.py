"""
matcher.py  —  Hybrid SBERT + TF-IDF + Skill Match Scorer
==========================================================
v3 FIXES:
  - Expanded skill bank (ML, DL, AI aliases all covered)
  - score_breakdown always returned with real values
  - SBERT calibration so scores feel intuitive
  - Skill match included in final weighted score
  - Graph saved: score_breakdown.png
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re, os
import numpy as np

# ── Optional: matplotlib for graph ───────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

# ── Sentence-BERT ─────────────────────────────────────────────────────────────
onnx_directory = os.environ.get("RESUMELENS_MINILM_ONNX")
if onnx_directory:
    from app.minilm_onnx import MiniLM

    _sbert_model = MiniLM(onnx_directory)
    SBERT_AVAILABLE = True
    print("MiniLM loaded with ONNX Runtime")
else:
    try:
        from sentence_transformers import SentenceTransformer

        _sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
        SBERT_AVAILABLE = True
        print("Sentence-BERT loaded: all-MiniLM-L6-v2")
    except ImportError:
        SBERT_AVAILABLE = False
        print("sentence-transformers unavailable; using TF-IDF fallback")


def embedding_similarity(first, second):
    first = np.asarray(first).reshape(1, -1)
    second = np.asarray(second).reshape(1, -1)
    return float(cosine_similarity(first, second)[0, 0])


# ═════════════════════════════════════════════════════════════════════════════
# SKILL BANK  — expanded with aliases and abbreviations
# ═════════════════════════════════════════════════════════════════════════════
SKILL_PATTERNS = [
    # Programming languages
    "python", "java", "javascript", "typescript", "c++", "c#",
    "r", "matlab", "scala", "kotlin", "swift", "go", "rust", "php",
    "ruby", "bash", "shell", "powershell",

    # Web frameworks
    "react", "angular", "vue", "node", "nodejs", "html", "css",
    "django", "flask", "fastapi", "spring", "express", "nextjs",
    "rest api", "graphql", "restful",

    # ML / AI / Data Science  ← full alias coverage
    "machine learning", "ml", "deep learning", "dl",
    "artificial intelligence", "ai",
    "nlp", "natural language processing",
    "computer vision", "cv",
    "neural network", "neural networks",
    "reinforcement learning", "rl",
    "data science", "data analysis", "data analytics", "data engineering",
    "feature engineering", "model training", "model deployment",
    "predictive modeling", "statistical modeling", "time series",
    "classification", "regression", "clustering",

    # ML frameworks
    "tensorflow", "keras", "pytorch", "scikit-learn", "sklearn",
    "xgboost", "lightgbm", "catboost", "huggingface", "transformers",
    "bert", "gpt", "llm", "langchain", "openai",

    # Data tools
    "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly",
    "tableau", "power bi", "excel", "looker",
    "spark", "hadoop", "kafka", "airflow", "dbt",

    # Databases
    "sql", "mysql", "postgresql", "sqlite", "mongodb", "redis",
    "cassandra", "elasticsearch", "bigquery", "snowflake", "oracle",
    "ms-sql", "mssql",

    # Cloud & DevOps
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform",
    "git", "github", "gitlab", "ci/cd", "jenkins", "linux",
    "devops", "mlops", "cloud computing",

    # Soft skills
    "communication", "leadership", "management", "agile", "scrum",
    "project management", "problem solving",

    # Design
    "figma", "photoshop", "ui/ux",
]

RESUME_SECTIONS = {
    "skills":     ["skills", "technical skills", "core competencies", "technologies", "tools"],
    "experience": ["experience", "work experience", "employment", "professional experience", "internship"],
    "education":  ["education", "academic", "qualification", "degree"],
    "projects":   ["projects", "personal projects", "academic projects", "portfolio"],
    "summary":    ["summary", "objective", "profile", "about", "overview"],
}
JD_SECTIONS = {
    "requirements":     ["requirements", "qualifications", "required skills", "must have"],
    "responsibilities": ["responsibilities", "duties", "what you'll do", "role", "you will"],
    "preferred":        ["preferred", "nice to have", "bonus"],
}
IMPORTANT_SECTIONS = ["experience", "education", "skills", "projects"]


# ═════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def extract_section(text: str, keywords: list) -> str:
    lines = text.split('\n')
    section_lines, in_section = [], False
    all_kws = [kw for kws in {**RESUME_SECTIONS, **JD_SECTIONS}.values() for kw in kws]

    for line in lines:
        ll = line.lower().strip()
        if any(kw in ll for kw in keywords) and len(line.strip()) < 60:
            in_section = True
            continue
        if in_section:
            is_other = (len(line.strip()) < 60 and line.strip() and
                        any(kw in ll for kw in all_kws if kw not in keywords))
            if is_other and section_lines:
                break
            section_lines.append(line)
    return ' '.join(section_lines).strip()


def extract_keywords(text: str) -> set:
    tl = text.lower()
    return {skill for skill in SKILL_PATTERNS if re.search(r"(?<!\w)" + re.escape(skill) + r"(?!\w)", tl)}


# ═════════════════════════════════════════════════════════════════════════════
# CORE SCORERS
# ═════════════════════════════════════════════════════════════════════════════

def compute_tfidf(t1: str, t2: str) -> float:
    if not t1.strip() or not t2.strip():
        return 0.0
    try:
        mat = TfidfVectorizer(stop_words='english').fit_transform([t1, t2])
        return round(float(cosine_similarity(mat[0:1], mat[1:2])[0][0]) * 100, 2)
    except Exception:
        return 0.0


def compute_sbert(t1: str, t2: str) -> float:
    """
    SBERT semantic similarity, calibrated.
    Raw full-doc cosine clusters at 20-55% even for good resume/JD pairs
    due to structure difference. Calibrate [15, 75] -> [0, 100].
    """
    if not SBERT_AVAILABLE:
        return compute_tfidf(t1, t2)
    if not t1.strip() or not t2.strip():
        return 0.0
    e1  = _sbert_model.encode(t1[:2000], convert_to_tensor=False)
    e2  = _sbert_model.encode(t2[:2000], convert_to_tensor=False)
    raw = embedding_similarity(e1, e2) * 100
    calibrated = max(0.0, min(100.0, (raw - 20) * (100 / 55)))
    return round(calibrated, 2)


def compute_skill_match(resume: str, jd: str) -> dict:
    """Exact + semantic partial skill matching. Returns score 0-100 + lists."""
    r_skills  = extract_keywords(resume)
    j_skills  = extract_keywords(jd)

    if not j_skills:
        return {"score": 50.0, "matched": [], "partial": [], "missing": []}

    exact    = list(r_skills & j_skills)
    to_check = j_skills - r_skills
    partial, missing = [], []

    if SBERT_AVAILABLE and to_check:
        chunks = [resume[i:i+500] for i in range(0, min(len(resume), 2000), 500)]
        chunk_embeddings = [_sbert_model.encode(chunk) for chunk in chunks if chunk.strip()]
        for skill in to_check:
            sk_emb   = _sbert_model.encode(skill, convert_to_tensor=False)
            best_sim = 0.0
            for c_emb in chunk_embeddings:
                best_sim = max(best_sim, embedding_similarity(sk_emb, c_emb) * 100)
            if best_sim >= 65:
                partial.append(f"{skill} (~{int(best_sim)}%)")
            else:
                missing.append(skill)
    else:
        missing = list(to_check)

    ratio = (len(exact) + 0.5 * len(partial)) / len(j_skills)
    return {
        "score":   round(ratio * 100, 2),
        "matched": exact,
        "partial": partial,
        "missing": missing,
    }


def compute_experience_score(resume: str, jd: str) -> float:
    exp_text  = extract_section(resume, RESUME_SECTIONS["experience"])
    proj_text = extract_section(resume, RESUME_SECTIONS["projects"])
    combined  = (exp_text + " " + proj_text).strip()
    jd_resp   = extract_section(jd, JD_SECTIONS["responsibilities"])

    if combined and jd_resp:
        return compute_sbert(combined, jd_resp)
    elif combined:
        return compute_sbert(combined, jd[:1000])
    return compute_tfidf(resume, jd)


def compute_structure_score(resume: str) -> float:
    tl    = resume.lower()
    found = sum(
        1 for sec in IMPORTANT_SECTIONS
        if any(kw in tl for kw in RESUME_SECTIONS[sec])
    )
    return round((found / len(IMPORTANT_SECTIONS)) * 100, 2)


# ═════════════════════════════════════════════════════════════════════════════
# GRAPH — Score Breakdown Bar Chart
# ═════════════════════════════════════════════════════════════════════════════

def save_breakdown_graph(breakdown: dict, graphs_dir: str):
    if not MATPLOTLIB_AVAILABLE:
        return
    try:
        os.makedirs(graphs_dir, exist_ok=True)
        labels = ["Semantic (BERT)", "Skill Match", "Experience", "Structure"]
        values = [
            breakdown.get("semantic_score_bert", 0),
            breakdown.get("skill_match_score",   0),
            breakdown.get("experience_score",    0),
            breakdown.get("section_coverage",    0),
        ]
        weights = ["40%", "25%", "25%", "10%"]
        colors  = ["#7c5cfc", "#00e5a0", "#f5a623", "#38bdf8"]

        fig, ax = plt.subplots(figsize=(9, 4))
        fig.patch.set_facecolor('#0a0a0f')
        ax.set_facecolor('#13131a')

        y_pos = range(len(labels))
        bars  = ax.barh(y_pos, values, color=colors, alpha=0.88, height=0.5)

        for i, (bar, val, w) in enumerate(zip(bars, values, weights)):
            ax.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height()/2,
                    f'{val:.1f}%  (weight {w})',
                    va='center', color='white', fontsize=10, fontweight='bold')

        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(labels, color='white', fontsize=11)
        ax.set_xlim(0, 130)
        ax.set_xlabel("Component Score (%)", color='white')
        ax.set_title("Match Score Breakdown — How the % Was Computed",
                     color='white', fontsize=12, pad=12)
        ax.tick_params(colors='white')
        for sp in ax.spines.values():
            sp.set_edgecolor('#1e1e2e')
        ax.axvline(x=50, color='white', linestyle='--', alpha=0.15, label='50% line')

        plt.tight_layout()
        path = os.path.join(graphs_dir, "score_breakdown.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"   ✓ score_breakdown.png saved → {path}")
    except Exception as e:
        print(f"⚠️  Breakdown graph error: {e}")


# ═════════════════════════════════════════════════════════════════════════════
# MAIN — match_resume
# ═════════════════════════════════════════════════════════════════════════════

def match_resume(resume_text: str, job_description: str,
                 graphs_dir: str = None) -> dict:
    """
    Hybrid resume scorer.

    Final score formula:
      40% SBERT semantic (meaning)
      25% TF-IDF keyword overlap
      25% Skill match ratio
      10% Section structure

    Always returns `score_breakdown` with real numbers so the frontend
    can show all four boxes correctly.
    """
    # ── Compute all components ────────────────────────────────────────────────
    sem_sc    = compute_sbert(resume_text, job_description)
    tf_sc     = compute_tfidf(resume_text, job_description)
    skill_res = compute_skill_match(resume_text, job_description)
    skill_sc  = skill_res["score"]
    exp_sc    = compute_experience_score(resume_text, job_description)
    struct_sc = compute_structure_score(resume_text)

    # ── Weighted final score ──────────────────────────────────────────────────
    if SBERT_AVAILABLE:
        final  = round(0.35*sem_sc + 0.20*tf_sc + 0.25*skill_sc + 0.10*struct_sc + 0.10*exp_sc, 2)
        method = "hybrid_sbert_tfidf_exp"
    else:
        final  = round(0.50*tf_sc + 0.40*skill_sc + 0.10*struct_sc, 2)
        method = "tfidf_only"

    # ── Score breakdown — keys match frontend exactly ─────────────────────────
    score_breakdown = {
        "semantic_score_bert": round(sem_sc,    1),
        "skill_match_score":   round(skill_sc,  1),
        "experience_score":    round(exp_sc,    1),
        "section_coverage":    round(struct_sc, 1),
    }

    # ── Save graph ────────────────────────────────────────────────────────────
    if graphs_dir:
        save_breakdown_graph(score_breakdown, graphs_dir)

    # ── Skill lists ───────────────────────────────────────────────────────────
    matched = skill_res["matched"] or ["No exact skill matches detected"]
    missing = skill_res["missing"] or ["No missing skills detected"]

    return {
        # Core fields (used by both /match and /explain)
        "match_score":     final,
        "matched_skills":  matched,
        "missing_skills":  missing,
        "partial_skills":  skill_res["partial"],

        # Score breakdown — THIS is what fills the 4 boxes in the UI
        "score_breakdown": score_breakdown,
        "bert_used":       SBERT_AVAILABLE,

        # Extra detail fields
        "tfidf_score":     tf_sc,
        "sbert_score":     sem_sc,
        "section_scores":  {},
        "matching_method": method,
    }
