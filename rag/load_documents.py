"""Load fictional hotel knowledge and retain each document's source name."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCUMENTS = PROJECT_ROOT / "data" / "documents"


def load_hotel_documents(data_dir=DEFAULT_DOCUMENTS):
    directory = Path(data_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Hotel document directory does not exist: {directory}")
    documents = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            try:
                content = path.read_text(encoding="utf-8").strip()
            except UnicodeDecodeError as exc:
                raise ValueError(f"Document is not UTF-8: {path.name}") from exc
            if content:
                documents.append({"text": content, "source": path.relative_to(directory).as_posix()})
    if not documents:
        raise ValueError(f"No non-empty .txt or .md hotel documents in {directory}")
    return documents
