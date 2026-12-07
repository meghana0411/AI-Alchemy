import io
import pdfplumber
import pytesseract
from pdf2image import convert_from_bytes

BAD_WORDS = {
    "resume", "curriculum vitae", "experience", "objective",
    "profile", "professional summary", "development tools",
    "education", "skills", "email", "phone", "contact"
}

def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extracts text from PDF bytes using pdfplumber, falling back to OCR."""
    text = ""
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"

        # Fallback to Tesseract OCR for scanned PDFs
        if len(text.strip()) < 50:
            images = convert_from_bytes(pdf_bytes)
            for image in images:
                text += pytesseract.image_to_string(image) + "\n"
    except Exception as e:
        raise RuntimeError(f"PDF extraction failed: {e}")

    return text.strip()

def extract_candidate_name(text: str, fallback: str) -> str:
    """Heuristically extracts candidate name from the top lines of a resume."""
    if not text:
        return fallback

    for line in text.split("\n")[:20]:
        line = line.strip()
        if not (3 <= len(line) <= 40):
            continue
        lower = line.lower()
        if any(word in lower for word in BAD_WORDS):
            continue
        if "@" in line or any(ch.isdigit() for ch in line):
            continue
        words = line.split()
        if 2 <= len(words) <= 4:
            return line.title()

    return fallback