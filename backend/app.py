from typing import List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from parser import extract_text_from_pdf_bytes, extract_candidate_name
from matcher import rank_candidates

app = FastAPI(title="AI Alchemy Ranking API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/api/rank")
async def rank_resumes(
    job_description: str = Form(...),
    files: List[UploadFile] = File(...)
):
    if not job_description.strip():
        raise HTTPException(status_code=400, detail="Job description cannot be empty.")

    candidates = []
    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            continue
        pdf_bytes = await file.read()
        text = extract_text_from_pdf_bytes(pdf_bytes)
        fallback_name = file.filename.rsplit(".", 1)[0]
        name = extract_candidate_name(text, fallback_name)
        candidates.append({
            "candidate_name": name,
            "resume_text": text
        })

    if not candidates:
        raise HTTPException(status_code=400, detail="No valid PDF resumes uploaded.")

    ranked = rank_candidates(job_description, candidates)
    return {"total_candidates": len(ranked), "results": ranked}