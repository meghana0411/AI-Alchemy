import re
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load model once at startup so requests are fast
model = SentenceTransformer("all-MiniLM-L6-v2")

DEFAULT_SKILLS = [
    "python", "java", "c++", "sql", "javascript", "typescript", "react",
    "machine learning", "deep learning", "nlp", "computer vision",
    "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy",
    "fastapi", "flask", "docker", "aws", "git", "postgresql",
    "excel", "power bi", "data analysis", "recruitment", "payroll",
    "talent acquisition", "employee relations", "performance management"
]

def extract_skills(text: str, skill_vocab: List[str] = DEFAULT_SKILLS) -> List[str]:
    """Matches skills using whole-word regex boundaries to prevent partial matches."""
    text_lower = text.lower()
    found = []
    for skill in skill_vocab:
        pattern = r"\b" + re.escape(skill.lower()) + r"\b"
        if re.search(pattern, text_lower):
            found.append(skill)
    return sorted(set(found))

def get_recommendation(score: float) -> str:
    if score >= 75:
        return "Strong Fit"
    elif score >= 60:
        return "Good Fit"
    elif score >= 40:
        return "Potential Fit"
    return "Weak Fit"

def rank_candidates(job_description: str, candidates: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """
    candidates: list of {"candidate_name": str, "resume_text": str}
    Returns ranked candidate dictionaries with hybrid scores and skill gaps.
    """
    if not candidates:
        return []

    jd_skills = set(extract_skills(job_description))
    jd_embedding = model.encode([job_description])
    resume_texts = [c["resume_text"] for c in candidates]
    resume_embeddings = model.encode(resume_texts)

    semantic_scores = cosine_similarity(jd_embedding, resume_embeddings)[0] * 100

    results = []
    for idx, candidate in enumerate(candidates):
        resume_skills = set(extract_skills(candidate["resume_text"]))
        matched = sorted(resume_skills & jd_skills) if jd_skills else sorted(resume_skills)
        missing = sorted(jd_skills - resume_skills)

        if jd_skills:
            skill_score = (len(matched) / len(jd_skills)) * 100
        else:
            skill_score = 0.0

        sem_score = float(semantic_scores[idx])
        final_score = round((0.8 * sem_score) + (0.2 * skill_score), 2)

        results.append({
            "candidate_name": candidate["candidate_name"],
            "score": final_score,
            "semantic_score": round(sem_score, 2),
            "skill_score": round(skill_score, 2),
            "recommendation": get_recommendation(final_score),
            "matched_skills": matched,
            "missing_skills": missing,
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    for rank, item in enumerate(results, start=1):
        item["rank"] = rank

    return results