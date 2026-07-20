import fitz          # PyMuPDF — for PDF
import docx          # python-docx — for Word
import io

def extract_text(file_bytes: bytes, filename: str) -> str:
    """
    Extract plain text from PDF, DOCX, or TXT file.
    filename is used to determine the file type.
    """
    fname = filename.lower()

    if fname.endswith(".pdf"):
        return _extract_pdf(file_bytes)
    elif fname.endswith(".docx"):
        return _extract_docx(file_bytes)
    elif fname.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="ignore")
    else:
        # Try PDF first, then plain text
        try:
            return _extract_pdf(file_bytes)
        except Exception:
            return file_bytes.decode("utf-8", errors="ignore")

def _extract_pdf(file_bytes: bytes) -> str:
    """Extract text from PDF bytes using PyMuPDF."""
    text_parts = []
    # Open PDF from bytes (not a file path)
    with fitz.open(stream=file_bytes, filetype="pdf") as pdf:
        for page_num, page in enumerate(pdf):
            text = page.get_text()
            if text.strip():
                text_parts.append(f"[Page {page_num + 1}]\n{text}")
    return "\n\n".join(text_parts)

def _extract_docx(file_bytes: bytes) -> str:
    """Extract text from DOCX bytes using python-docx."""
    doc = docx.Document(io.BytesIO(file_bytes))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs)