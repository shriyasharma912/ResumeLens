

import re

TECHNICAL_SKILLS = [
    "python", "java", "javascript", "typescript", "c++", "c#", "react",
    "node", "angular", "vue", "sql", "mongodb", "postgresql", "mysql",
    "machine learning", "deep learning", "nlp", "tensorflow", "keras",
    "pytorch", "pandas", "numpy", "sklearn", "scikit-learn", "docker",
    "kubernetes", "aws", "azure", "gcp", "google cloud", "git", "linux",
    "rest api", "graphql", "spark", "hadoop", "tableau", "power bi",
    "excel", "figma", "flask", "django", "fastapi", "spring", "html", "css",
    "databricks", "bigquery", "sagemaker", "mlflow", "kubeflow",
    "scipy", "matplotlib", "seaborn", "plotly", "opencv", "nltk",
    "xgboost", "lightgbm", "redis", "elasticsearch", "kafka", "airflow",
]

LEADERSHIP_KEYWORDS = [
    "led", "managed", "supervised", "coordinated", "directed", "headed",
    "oversaw", "mentored", "spearheaded", "initiated", "founded",
    "established", "built", "created", "launched", "delivered",
    "consulting", "consultant", "handled", "responsible for",
    "leading", "managing", "architected", "designed", "optimized",
]

EDUCATION_KEYWORDS = {
    "phd": 4, "doctorate": 4,
    "master": 3, "mtech": 3, "msc": 3, "mba": 3,
    "bachelor": 2, "btech": 2, "bsc": 2, "b.e": 2, "b.tech": 2,
    "information technology": 2, "computer science": 2, "engineering": 2,
    "diploma": 1, "certificate": 1,
}

ACHIEVEMENT_KEYWORDS = [
    "award", "winner", "first place", "gold", "scholarship", "honor",
    "distinction", "top", "best", "excellence", "achievement", "certified",
    "published", "patent", "hackathon", "competition", "nanodegree",
    "specialization", "certified",
]


def extract_features_from_resume(resume_text: str) -> dict:
    text  = resume_text.lower()
    words = text.split()
    features = {}

    # ── 1. Skill count ───────────────────────────────────────────────────────
    found_skills = [s for s in TECHNICAL_SKILLS if s in text]
    features["skill_count"]  = len(found_skills)
    features["skills_found"] = found_skills

   
    year_patterns = re.findall(
        r'(\d+\.?\d*)\s*\+?\s*(?:years?|yrs?)'
        r'(?:\s+of)?(?:\s+work|\s+industry|\s+total|\s+professional)?'
        r'(?:\s+experience|\s+exp)?',
        text
    )
    exp_from_text = max([float(y) for y in year_patterns], default=0)

    
    if exp_from_text == 0:
        years_mentioned = re.findall(r'\b(20\d{2})\b', text)
        if years_mentioned:
            years_int = [int(y) for y in years_mentioned]
            span = 2025 - min(years_int)
            exp_from_text = min(span, 20)   # cap at 20

    features["years_experience"] = int(exp_from_text)

    job_switch_patterns = re.findall(
        r'\b(?:worked at|employed at|joined|company|organization|firm|'
        r'inc\.|ltd\.?|pvt\.?|llp|llc|technologies|solutions|'
        r'consulting|services|systems|infotech|softtech)\b',
        text
    )
    features["job_switches"] = min(len(job_switch_patterns), 10)

    # ── 4. Education level ───────────────────────────────────────────────────
    edu_level = 0
    for keyword, level in EDUCATION_KEYWORDS.items():
        if keyword in text:
            edu_level = max(edu_level, level)
    features["education_level"] = edu_level

    # ── 5. Leadership score (FIXED) ───────────────────────────────────────────
    leadership_count = sum(1 for kw in LEADERSHIP_KEYWORDS if kw in text)
    features["leadership_score"] = min(leadership_count, 10)

    # ── 6. Achievement count ─────────────────────────────────────────────────
    achievement_count = sum(1 for kw in ACHIEVEMENT_KEYWORDS if kw in text)
    features["achievement_count"] = min(achievement_count, 10)

    # ── 7. Word count ────────────────────────────────────────────────────────
    features["word_count"] = len(words)

    # ── 8. Quantified achievements (FIXED) ───────────────────────────────────
    # Added: interns, servers, clients, reduced, improved + % patterns
    quantified = re.findall(
        r'\d+\s*(?:%|percent|people|members|projects|clients|'
        r'interns|servers|skus|alerts|applications)',
        text
    )
    # Also catch "increased by X%", "reduced X by Y%"
    quantified += re.findall(r'(?:increased|reduced|improved|decreased|saved)\D{0,20}\d+\s*%', text)
    features["quantified_achievements"] = min(len(quantified), 10)

    # ── 9. Certification count (FIXED) ────────────────────────────────────────
    # Each distinct certification line counts as 1, not each keyword mention
    cert_lines = re.findall(
        r'(?:certified|certification|certificate|nanodegree|specialization)',
        text
    )
    # Also count known cert providers as signals
    cert_providers = re.findall(
        r'\b(?:microsoft|google cloud|aws|coursera|udacity|udemy|'
        r'pmp|scrum|infosys|aaic)\b',
        text
    )
    features["certification_count"] = min(len(cert_lines) + len(cert_providers) // 2, 10)

    # ── 10. Project count (FIXED) ─────────────────────────────────────────────
    # Old: only looked for word "project" — missed real project sections
    # New: count role/work sections + explicit project mentions
    project_indicators = re.findall(
        r'\b(?:project|built|developed|implemented|designed|deployed|'
        r'created|prototype|solution|system|platform|pipeline|application|'
        r'architecture|framework|tool|model)\b',
        text
    )
    features["project_count"] = min(len(project_indicators) // 2, 15)

    return features


def features_to_model_input(features: dict) -> list:
    return [
        features["skill_count"],
        features["years_experience"],
        features["job_switches"],
        features["education_level"],
        features["leadership_score"],
        features["achievement_count"],
        features["word_count"],
        features["quantified_achievements"],
        features["certification_count"],
        features["project_count"],
    ]


FEATURE_NAMES = [
    "Skill Count",
    "Years of Experience",
    "Job Switches",
    "Education Level",
    "Leadership Score",
    "Achievement Count",
    "Word Count",
    "Quantified Achievements",
    "Certification Count",
    "Project Count",
]