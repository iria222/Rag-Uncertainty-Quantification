"""PDF text extraction and chunking pipeline for RAG corpus generation.

This module processes PDF documents by extracting their raw text and applying
size-based chunking strategies.
"""
import faiss
import re
from collections import Counter
from pypdf.generic import NameObject, DecodedStreamObject

from rag_uncertainty.utils.cache import calculate_cache_key, load_rag_cache
from rag_uncertainty.config import CHUNK_SIZE, CHUNK_OVERLAP, WORKERS, DATA_DIR
from pathlib import Path
from pypdf import PdfReader
from joblib import Parallel, delayed
from rag_uncertainty.utils.utils import debug_print


EXTRACTION_VERSION = "v3"

SYMBOLS = {"/H9262": "µ", "/H9251": "α", "/H9252": "β", "/H22845": " ", "ﬁ": "fi",
           "ﬂ": "fl", "˜n": "ñ", "Ų": "χ", "\x95": "•", "\x83": "•", "\xad": ""}
def discover_pdf_paths() -> list[Path]:
    """Find all PDF files available in the configured data directory.
    
    Returns:
        list[Path]: List of PDF file paths."""
    
    data_directory = Path(DATA_DIR)
    if not data_directory.is_dir():
        return []
    return sorted(
        file_path
        for file_path in data_directory.iterdir()
        if file_path.is_file() and file_path.suffix.lower() == ".pdf"
    )

# =========================
# PDF TEXT EXTRACTION
# =========================

def get_document_names(pdf_paths:list[Path]) -> list[dict]:
    """Return a list of document names from the given PDF paths.
    
    Args:
        pdf_paths (list[Path]): List of PDF file paths.
    Returns:
        list[dict]: List of dictionaries containing the document names."""
    
    return [{"source": pdf_path.name} for pdf_path in pdf_paths]

def build_unicode_map() -> DecodedStreamObject:
    glyphs = {g:chr(g+29) for g in range(3,98)}
    glyphs.update({g:bytes([g + 30]).decode("mac_roman") for g in range(98, 226)})
    table = "\n".join(f"<{g:04X}> <{ord(c):04X}>" for g, c in glyphs.items())
    stream = DecodedStreamObject()
    stream.set_data((
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        "1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
        f"{len(glyphs)} beginbfchar\n{table}\nendbfchar\nendcmap end end"
    ).encode())
    return stream

def add_unicode_maps(page) -> None:
    resources = page.get("/Resources")
    if resources is None:
        return
    for reference in resources.get_object().get("/Font", {}).values():
        font = reference.get_object()
        if (font.get("/Subtype") == "/Type0" and "/ToUnicode" not in font and "Trebuchet" in font.get("/BaseFont", "")):
            font[NameObject("/ToUnicode")] = build_unicode_map()

def clean_text(text: str) -> str:
    for bad, good in SYMBOLS.items():
        text = text.replace(bad, good)
    
    # Join words split at the end of a line
    text = re.sub(r"([a-záéíóúñ]) ?[-‐][ \t]*\n\s*(?!(?:y|o|e|u|ni)\b)([a-záéíóúñ])",
                  r"\1\2", text)
    # Leftover control codes (e.g. a space glyph before a bullet)
    return re.sub(r"[\x00-\x08\x0e-\x1f]", " ", text)

def remove_header_footers(pages: list[dict], edge: int = 3) -> list[dict]:
    """Remove page headers and footers"""
    split = [[line for line in p["text"].split("\n") if line.strip()] for p in pages]
    key = lambda line: re.sub(r"\d+", "#", line.strip().lower())
    counts = Counter()
    for lines in split:
        counts.update({key(line) for line in lines[:edge] + lines[-edge:]})
    repeated = {k for k, n in counts.items() if n >= max(3, int(0.3 * len(pages)))}
    
    for page, lines in zip(pages, split):
        page["text"] = "\n".join(
            line for i, line in enumerate(lines)
            if not ((i < edge or i >= len(lines) - edge) and key(line) in repeated)
        )
    return pages

def is_reference_chunk(text: str) -> bool:
    """True if the chunk is mostly bibliography"""
    citations = re.findall(r"(?:19|20)\d{2}\s?;\s?\(?\d+|\bet al\b|\bdoi\b", text, re.I)
    journals = re.findall(r"(?:19|20)\d{2}\s?;\s?\(?\d+|doi\.org|\bdoi:", text, re.I)
    return len(citations) >= max(4, len(text.split()) /40) and len(journals) >=2

def extract_page_text(page) -> str:
    """Extract text from a single PDF page object.
    
    Args:
        page: A PDF page object.
    Returns:
        str: The extracted text from the page."""
    
    plain_text = page.extract_text() or ""

    if not plain_text.strip():
        # If the page has no extractable text, return an empty string.
        return ""

    character_count = len(plain_text.strip())
    space_ratio = plain_text.count(" ") / max(character_count, 1)

    # Very little whitespace may indicate incorrect concatenation of text blocks
    if character_count > 200 and space_ratio < 0.02:
        layout_text = (
            page.extract_text(
                extraction_mode = "layout",
                layout_mode_space_vertically = False
            )
            or ""
        )
        # If the layout extraction yields more text than the plain extraction, return it.
        if len(layout_text.strip()) > len(plain_text.strip()):
            return layout_text.strip()

    return plain_text.strip()

def extract_pdf_document(pdf_path: Path) -> dict:
    """Extract the non-empty text pages and source name from one PDF document.
    
    Args:
        pdf_path (Path): Path to the PDF file to process.

    Returns:
        dict: Dictionary containing the pages of the PDF with their text and its source name.
    """

    try:
        pdf_reader = PdfReader(pdf_path)
        pages = []
        for page_number, page in enumerate(pdf_reader.pages, start=1):
            add_unicode_maps(page)
            page_text = extract_page_text(page)
            if page_text and page_text.strip():
                pages.append({"page": page_number, "text": page_text.strip()})
        garbled = sum(len(re.findall(r"[\x03\x0f-\x1c]", p["text"])) for p in pages)
        if garbled > 100:
            debug_print(f"WARNING: {pdf_path.name} still has {garbled} unreadable characters")
        
        pages = remove_header_footers(pages)
        for page_data in pages:
            page_data["text"] = clean_text(page_data["text"])
    
    except Exception as e:
        raise ValueError(f"Failed to extract text from PDF '{pdf_path}': {e}")

    if not pages:
        raise ValueError(f"No extractable text found in PDF '{pdf_path}'. "
                         "Run OCR on the document or check if it contains text.")
    
    return {"source": pdf_path.name, "pages": pages}


def load_documents(pdf_paths: list[Path]) -> list[dict]:
    """Load PDF documents in parallel and extract their text content.
    
    Args:
        pdf_paths (list[Path]): List of PDF file paths to process.
        
    Returns:
        list[dict]: List of dictionaries containing the extracted text and source name for each PDF document.
    """

    if not pdf_paths:
        return []

    worker_count = min(WORKERS, len(pdf_paths))
    if worker_count == 1:
        return [extract_pdf_document(p) for p in pdf_paths]

    debug_print(f"Loading {len(pdf_paths)} PDF documents using {worker_count} workers...")

    return Parallel(
        n_jobs=worker_count,
        backend="loky"
    )(
        delayed(extract_pdf_document)(pdf_path) 
        for pdf_path in pdf_paths
    )


# =========================
# TEXT CHUNKING
# =========================

def split_text(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list[str]:
    """ Split text into overlapping chunks of specified size and overlap. 
    
    Args:
        text (str): The input text to be split into chunks.
        chunk_size (int): The maximum number of words in each chunk.
        chunk_overlap (int): The number of words to overlap between consecutive chunks.
        
    Returns:
        list[str]: A list of text chunks.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between 0 and chunk_size - 1.")

    words = text.split()
    step = chunk_size - chunk_overlap
    chunks = []
    
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + chunk_size]))
        if start + chunk_size >= len(words):
            break
    return chunks

def build_chunks(documents: list[dict]) -> list[dict]:
    """Build text chunks from a list of documents, preserving source and page information.
    
    Args:
        documents (list[dict]): List of documents, each containing 'source' and 'pages
        information.
        
    Returns:
        list[dict]: A list of dictionaries, each representing a text chunk with its source and
        page information."""
    
    chunks = []
    for document_id, document in enumerate(documents):
        document_pages = document.get("pages") or [
            {
                "page": document.get("page"),
                "text": document.get("text")
            }
        ]
        
        words, word_pages = [], []
        for document_page in document_pages:
            page_words = document_page["text"].split()
            words += page_words
            word_pages += [document_page["page"]] * len(page_words)
            
        chunk_id = 0
        for i, chunk_text in enumerate(split_text(" ".join(words))):
            if is_reference_chunk(chunk_text):
                debug_print(f"Bibliography chunk removed: {document['source']}: {chunk_text[:80]}")
                continue
            chunks.append(
                {
                    "id": f"doc-{document_id}-chunk-{chunk_id}",
                    "source": document["source"],
                    "page": word_pages[i * (CHUNK_SIZE - CHUNK_OVERLAP)],
                    "text": chunk_text,
                }
            )
            chunk_id += 1
    return chunks



def prepare_corpus() -> tuple[str, list[dict], "faiss.Index"]:
    """Prepare the RAG corpus by discovering PDF files, extracting text, and creating chunks.
    
    Returns:
        tuple: A tuple containing the cache key, list of text chunks, and vector index.
    """
    pdf_paths = discover_pdf_paths()
    cache_key = f"{calculate_cache_key(pdf_paths)}-{EXTRACTION_VERSION}"
    cached_data = load_rag_cache(cache_key)

    if cached_data is not None:
        debug_print("Found cached data for the current set of PDF documents. " \
        "Using cached data.")

        chunks,cached_vector_index = cached_data
        documents = get_document_names(pdf_paths)

        debug_print(f"Loaded {len(documents)} documents and {len(chunks)} chunks from cache.")
    
    else:
        debug_print("No cached data found for the current set of PDF documents." \
        "Processing PDF documents and creating new cache.")
    
        documents = load_documents(pdf_paths)
        chunks = build_chunks(documents)
        cached_vector_index = None

        debug_print(f"Processed {len(documents)} documents and created {len(chunks)} chunks.")
        
    return cache_key,chunks,cached_vector_index