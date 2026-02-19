from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from qdrant_client import QdrantClient
import logging
import re
from backend.config import settings
from backend.local_models import model_manager

# Setup logging
logging.basicConfig(level=settings.log_level, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Wiki RAG API")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Qdrant client
qdrant_client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)


class SearchRequest(BaseModel):
    query: str
    top_k: int = 15


def get_embedding(text):
    """Get embedding using configured provider."""
    return model_manager.get_embedding(text)


def search_similar(query, top_k=15):
    """Search for similar chunks."""
    query_vector = get_embedding(query)
    
    results = qdrant_client.search(
        collection_name=settings.collection_name,
        query_vector=query_vector,
        limit=top_k,
    )
    
    return results


def format_sources_for_llm(results):
    """Format search results as context for the LLM."""
    formatted = []
    for i, result in enumerate(results):
        source = f"[{i+1}] {result.payload['file_name']}\n"
        source += f"Source: {result.payload['source_file']}\n"
        if result.payload.get("headings"):
            source += f"Sections: {', '.join(result.payload['headings'][:2])}\n"
        source += f"Content: {result.payload['text'][:500]}...\n"
        formatted.append(source)
    
    return "\n\n".join(formatted)


def synthesize_answer(query, search_results):
    """Synthesize answer using configured provider."""
    sources_text = format_sources_for_llm(search_results)
    answer = model_manager.generate_answer(query, sources_text, max_tokens=500)
    return answer


def clean_wiki_url(raw_url):
    """Normalize a wiki URL.

    Adjust the replacements here to match your wiki's URL scheme. The
    defaults handle common path-doubling issues from joining base URL
    and relative path.
    """
    url = raw_url
    url = url.replace("http://https//", "https://")
    url = re.sub(r"(?<!:)//+", "/", url)          # collapse duplicate slashes (but not after scheme)
    url = url.replace("https:/", "https://")       # fix scheme if collapsed
    return url


def rerank_sources_by_usage(answer, sources):
    """Rerank sources based on citation count in the answer."""
    citation_counts = {}
    for source in sources:
        source_id = source["id"]
        pattern = r"\[" + str(source_id) + r"\]"
        count = len(re.findall(pattern, answer))
        citation_counts[source_id] = count
        source["citation_count"] = count
    
    sources_sorted = sorted(
        sources,
        key=lambda x: (x["citation_count"], x["score"]),
        reverse=True,
    )
    
    for new_id, source in enumerate(sources_sorted, 1):
        source["original_id"] = source["id"]
        source["id"] = new_id
    
    return sources_sorted, citation_counts


@app.get("/")
def root():
    return {
        "message": "Wiki RAG API",
        "status": "running",
        "providers": model_manager.get_active_providers(),
    }


@app.get("/health")
def health_check():
    try:
        collections = qdrant_client.get_collections()
        return {
            "status": "healthy",
            "qdrant": "connected",
            "collections": [c.name for c in collections.collections],
            "providers": model_manager.get_active_providers(),
        }
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


@app.post("/search")
def search(request: SearchRequest):
    """Main search endpoint."""
    try:
        logger.info(f"Search query: {request.query}")
        
        results = search_similar(request.query, top_k=request.top_k)
        
        if not results:
            return {
                "answer": "I couldn't find any relevant information in the wiki for your question.",
                "sources": [],
                "provider": model_manager.get_active_providers(),
            }
        
        answer = synthesize_answer(request.query, results)
        
        # Format sources
        sources = []
        for i, result in enumerate(results):
            wiki_url = clean_wiki_url(result.payload["wiki_url"])
            
            sources.append({
                "id": i + 1,
                "title": result.payload["file_name"],
                "url": wiki_url,
                "excerpt": result.payload["text"][:200] + "...",
                "file_type": result.payload["file_type"],
                "score": round(result.score, 3),
                "source_file": result.payload["source_file"],
            })
        
        # Rerank by citation usage
        sources_reranked, citation_counts = rerank_sources_by_usage(answer, sources)
        
        # Update answer with new citation numbers
        answer_updated = answer
        for source in sources_reranked:
            old_id = source["original_id"]
            new_id = source["id"]
            if old_id != new_id:
                pattern = r"\[" + str(old_id) + r"\]"
                answer_updated = re.sub(pattern, f"[{new_id}]", answer_updated)
        
        return {
            "answer": answer_updated,
            "sources": sources_reranked,
            "provider": model_manager.get_active_providers(),
        }
    
    except Exception as e:
        logger.error(f"Search error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
