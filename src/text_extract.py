import pathlib
from typing import Union

def extract_text_from_file(path: Union[str, pathlib.Path]) -> str:
    p = pathlib.Path(path)
    ext = p.suffix.lower()
    try:
        if ext == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(p))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(pages)
        elif ext == ".docx":
            import docx2txt
            return docx2txt.process(str(p)) or ""
        elif ext == ".rtf":
            from striprtf.striprtf import rtf_to_text
            data = p.read_text(errors="ignore")
            return rtf_to_text(data) or ""
        elif ext == ".txt":
            return p.read_text(errors="ignore")
        else:
            return ""
    except Exception:
        return ""
