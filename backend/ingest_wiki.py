import os
import sys
from pathlib import Path
from bs4 import BeautifulSoup
import markdown
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from tqdm import tqdm
import logging

sys.path.append(str(Path(__file__).parent.parent))
from backend.config import settings
from backend.local_models import model_manager

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

qdrant_client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)


def get_embedding(text):
    """Get embedding using configured provider (local or OpenAI)."""
    words = text.split()
    if len(words) > 5000:
        text = " ".join(words[:5000])
        logger.warning(f"Truncated text from {len(words)} to 5000 words for embedding")
    
    return model_manager.get_embedding(text)


def extract_text_from_md(file_path):
    """Extract text and structure from a markdown file."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
    
    html = markdown.markdown(content)
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text()
    
    headings = []
    lines = content.split("\n")
    for line in lines:
        if line.startswith("#"):
            headings.append(line.strip("# ").strip())
    
    return text, headings


def extract_text_from_html(file_path):
    """Extract text and structure from an HTML file."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        html = f.read()
    
    soup = BeautifulSoup(html, "html.parser")
    
    for script in soup(["script", "style"]):
        script.decompose()
    
    text = soup.get_text()
    headings = [h.get_text().strip() for h in soup.find_all(["h1", "h2", "h3"])]
    
    return text, headings


def chunk_text(text, chunk_size=600, overlap=100):
    """Split text into overlapping word-level chunks."""
    text = " ".join(text.split())
    
    if not text.strip():
        return []
    
    words = text.split()
    if len(words) <= chunk_size:
        return [text]
    
    chunks = []
    i = 0
    
    while i < len(words):
        chunk_words = words[i:i + chunk_size]
        chunk = " ".join(chunk_words)
        
        if len(chunk_words) > 50:
            chunks.append(chunk)
        
        i += (chunk_size - overlap)
        
        if len(chunks) >= 50:
            logger.warning("File has >50 chunks, stopping at 50")
            break
    
    return chunks


def create_wiki_link(file_path):
    """Convert file path to wiki URL."""
    relative_path = str(file_path).replace(str(settings.wiki_path), "").lstrip("/")
    relative_path = relative_path.replace(".md", "").replace(".html", "")
    return f"{settings.wiki_base_url}/{relative_path}"


def process_file(file_path):
    """Process a single file and return chunks with metadata."""
    try:
        if str(file_path).endswith(".md"):
            text, headings = extract_text_from_md(file_path)
            file_type = "markdown"
        elif str(file_path).endswith(".html"):
            text, headings = extract_text_from_html(file_path)
            file_type = "html"
        else:
            return []
        
        text = " ".join(text.split())
        
        if len(text) < 100:
            return []
        
        word_count = len(text.split())
        if word_count > 10000:
            logger.info(f"Large file: {Path(file_path).name} ({word_count} words)")
        
        chunks = chunk_text(text)
        
        relative_path = str(file_path).replace(str(settings.wiki_path), "").lstrip("/")
        wiki_url = create_wiki_link(file_path)
        file_name = Path(file_path).stem
        
        processed_chunks = []
        for i, chunk in enumerate(chunks):
            processed_chunks.append({
                "text": chunk,
                "metadata": {
                    "source_file": relative_path,
                    "wiki_url": wiki_url,
                    "file_name": file_name,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    "headings": headings[:3] if headings else [],
                    "file_type": file_type,
                },
            })
        
        return processed_chunks
    
    except Exception as e:
        logger.error(f"Error processing {file_path}: {e}")
        return []


def ingest_wiki():
    """Main ingestion function."""
    logger.info("Starting wiki ingestion...")
    logger.info(f"Wiki path: {settings.wiki_path}")
    
    providers = model_manager.get_active_providers()
    logger.info(f"Embedding provider: {providers['embeddings'].upper()}")
    
    try:
        qdrant_client.delete_collection(settings.collection_name)
        logger.info(f"Deleted existing collection: {settings.collection_name}")
    except Exception:
        logger.info("No existing collection to delete")
    
    # Get embedding dimension from model
    test_embedding = model_manager.get_embedding("test")
    embedding_dim = len(test_embedding)
    logger.info(f"Embedding dimension: {embedding_dim}")
    
    qdrant_client.create_collection(
        collection_name=settings.collection_name,
        vectors_config=VectorParams(size=embedding_dim, distance=Distance.COSINE),
    )
    logger.info(f"Created collection: {settings.collection_name}")
    
    wiki_files = []
    for ext in ["*.md", "*.html"]:
        wiki_files.extend(Path(settings.wiki_path).rglob(ext))
    
    logger.info(f"Found {len(wiki_files)} files")
    
    all_chunks = []
    for file_path in tqdm(wiki_files, desc="Processing files"):
        chunks = process_file(file_path)
        all_chunks.extend(chunks)
    
    logger.info(f"Created {len(all_chunks)} chunks")
    
    if len(all_chunks) == 0:
        logger.error("No chunks created! Check your wiki path.")
        return
    
    logger.info("Generating embeddings and uploading to Qdrant...")
    points = []
    skipped = 0
    
    for idx, chunk in enumerate(tqdm(all_chunks, desc="Embedding chunks")):
        try:
            embedding = get_embedding(chunk["text"])
            
            point = PointStruct(
                id=idx,
                vector=embedding,
                payload={
                    "text": chunk["text"],
                    **chunk["metadata"],
                },
            )
            points.append(point)
            
            if len(points) >= 100:
                qdrant_client.upsert(
                    collection_name=settings.collection_name,
                    points=points,
                )
                points = []
        
        except Exception as e:
            logger.error(f"Error embedding chunk {idx}: {e}")
            skipped += 1
            continue
    
    if points:
        qdrant_client.upsert(
            collection_name=settings.collection_name,
            points=points,
        )
    
    logger.info("Ingestion complete.")
    logger.info(f"  Files processed: {len(wiki_files)}")
    logger.info(f"  Chunks created: {len(all_chunks)}")
    logger.info(f"  Chunks embedded: {len(all_chunks) - skipped}")
    logger.info(f"  Chunks skipped: {skipped}")
    logger.info(f"  Collection: {settings.collection_name}")
    logger.info(f"  Embedding provider: {providers['embeddings'].upper()}")


if __name__ == "__main__":
    ingest_wiki()
