import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any

import pymupdf
from docx import Document as DocxDocument
import openpyxl


@dataclass
class RawDocument:
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".txt", ".md"}


def compute_file_hash(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()[:16]


def load_pdf(file_path: Path, file_hash: str) -> List[RawDocument]:
    docs: List[RawDocument] = []
    with pymupdf.open(file_path) as pdf:
        for page_idx, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                docs.append(
                    RawDocument(
                        content=text,
                        metadata={
                            "source": file_path.name,
                            "file_hash": file_hash,
                            "file_type": "pdf",
                            "page": page_idx,
                            "total_pages": len(pdf),
                        },
                    )
                )
    return docs


def load_docx(file_path: Path, file_hash: str) -> List[RawDocument]:
    doc = DocxDocument(file_path)
    blocks: List[str] = []

    for para in doc.paragraphs:
        if para.text.strip():
            blocks.append(para.text.strip())

    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                blocks.append(row_text)

    full_text = "\n".join(blocks).strip()
    if not full_text:
        return []

    return [
        RawDocument(
            content=full_text,
            metadata={
                "source": file_path.name,
                "file_hash": file_hash,
                "file_type": "docx",
                "page": 1,
                "total_pages": 1,
            },
        )
    ]


def load_xlsx(file_path: Path, file_hash: str) -> List[RawDocument]:
    docs: List[RawDocument] = []
    wb = openpyxl.load_workbook(file_path, data_only=True)

    for sheet_idx, sheet_name in enumerate(wb.sheetnames, start=1):
        ws = wb[sheet_name]
        rows: List[str] = []
        for row in ws.iter_rows(values_only=True):
            values = [str(v).strip() for v in row if v is not None and str(v).strip()]
            if values:
                rows.append(" | ".join(values))

        sheet_text = "\n".join(rows).strip()
        if sheet_text:
            docs.append(
                RawDocument(
                    content=sheet_text,
                    metadata={
                        "source": file_path.name,
                        "file_hash": file_hash,
                        "file_type": "xlsx",
                        "sheet": sheet_name,
                        "page": sheet_idx,
                        "total_pages": len(wb.sheetnames),
                    },
                )
            )
    return docs


def load_text(file_path: Path, file_hash: str) -> List[RawDocument]:
    text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []

    return [
        RawDocument(
            content=text,
            metadata={
                "source": file_path.name,
                "file_hash": file_hash,
                "file_type": file_path.suffix.lstrip(".").lower(),
                "page": 1,
                "total_pages": 1,
            },
        )
    ]


def load_document(file_path: Path | str) -> List[RawDocument]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    file_hash = compute_file_hash(path)

    if ext == ".pdf":
        return load_pdf(path, file_hash)
    if ext == ".docx":
        return load_docx(path, file_hash)
    if ext == ".xlsx":
        return load_xlsx(path, file_hash)
    return load_text(path, file_hash)
