import logging
from pathlib import Path
from typing import Optional

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from docx import Document
except ImportError:
    Document = None

logger = logging.getLogger(__name__)


class DocumentIngestor:
    """Handles extraction of text from PDF and DOCX files."""

    @staticmethod
    def extract_from_pdf(file_path: str) -> str:
        """Extract text from a PDF file."""
        if PdfReader is None:
            raise ImportError("pypdf is not installed. Install with: pip install pypdf")

        try:
            text_parts = []
            with open(file_path, "rb") as f:
                reader = PdfReader(f)
                for page_num, page in enumerate(reader.pages, 1):
                    text_parts.append(f"[PAGE {page_num}]")
                    text_parts.append(page.extract_text())
            return "\n".join(text_parts)
        except Exception as e:
            logger.error(f"Failed to extract text from PDF: {e}")
            raise

    @staticmethod
    def extract_from_docx(file_path: str) -> str:
        """Extract text from a DOCX file."""
        if Document is None:
            raise ImportError(
                "python-docx is not installed. Install with: pip install python-docx"
            )

        try:
            text_parts = []
            doc = Document(file_path)
            for para in doc.paragraphs:
                if para.text.strip():
                    text_parts.append(para.text)
            return "\n".join(text_parts)
        except Exception as e:
            logger.error(f"Failed to extract text from DOCX: {e}")
            raise

    @staticmethod
    def extract_text(file_path: str) -> str:
        """Extract text from a file based on its extension."""
        file_path = Path(file_path)
        suffix = file_path.suffix.lower()

        if suffix == ".pdf":
            return DocumentIngestor.extract_from_pdf(str(file_path))
        elif suffix == ".docx":
            return DocumentIngestor.extract_from_docx(str(file_path))
        else:
            raise ValueError(f"Unsupported file type: {suffix}")
