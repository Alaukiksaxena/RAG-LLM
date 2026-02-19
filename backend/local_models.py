import logging
from typing import Optional
from sentence_transformers import SentenceTransformer
from llama_cpp import Llama
from openai import OpenAI
from backend.config import settings

logger = logging.getLogger(__name__)


def _detect_device():
    """Pick the best available device for sentence-transformers."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class HybridModelManager:
    """Manages both local and OpenAI models with easy switching."""
    
    def __init__(self):
        self.local_embedder = None
        self.local_llm = None
        self.openai_client = None
        
        logger.info("=" * 60)
        logger.info("INITIALIZING HYBRID MODEL MANAGER")
        logger.info("=" * 60)
        
        # Initialize OpenAI if API key exists
        if settings.openai_api_key:
            try:
                self.openai_client = OpenAI(api_key=settings.openai_api_key)
                logger.info("OpenAI client initialized")
            except Exception as e:
                logger.error(f"Failed to initialize OpenAI: {e}")
        
        # Load local embedding model if requested
        if settings.use_local_embeddings:
            self._load_local_embedder()
        else:
            logger.info("Local embeddings disabled (using OpenAI)")
        
        # Load local LLM if requested
        if settings.use_local_llm:
            self._load_local_llm()
        else:
            logger.info("Local LLM disabled (using OpenAI)")
        
        logger.info("=" * 60)
        self._log_active_providers()
        logger.info("=" * 60)
    
    def _load_local_embedder(self):
        """Load local embedding model."""
        try:
            device = _detect_device()
            logger.info(f"Loading embedding model: {settings.embedding_model}")
            logger.info(f"  Device: {device}")
            logger.info("  First run will download the model (~1.3 GB)")
            
            self.local_embedder = SentenceTransformer(
                settings.embedding_model,
                device=device,
            )
            
            logger.info(f"Local embedding model loaded on {device}")
        except Exception as e:
            logger.error(f"Failed to load local embedder: {e}")
            if self.openai_client:
                logger.info("  Will fall back to OpenAI embeddings")
            else:
                logger.error("  No fallback available!")
    
    def _load_local_llm(self):
        """Load local LLM."""
        try:
            if not settings.llm_model_path.exists():
                logger.warning(f"LLM model not found: {settings.llm_model_path}")
                logger.info("  To download, run:")
                logger.info("  mkdir -p models && huggingface-cli download "
                            "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF "
                            "Meta-Llama-3.1-8B-Instruct-Q5_K_M.gguf --local-dir models")
                if self.openai_client:
                    logger.info("  Will fall back to OpenAI")
                return
            
            logger.info(f"Loading LLM: {settings.llm_model_path.name}")
            logger.info("  This may take 30-60 seconds...")
            
            self.local_llm = Llama(
                model_path=str(settings.llm_model_path),
                n_ctx=4096,
                n_gpu_layers=-1,
                n_batch=512,
                n_threads=8,
                verbose=False,
            )
            
            logger.info("Local LLM loaded")
        except Exception as e:
            logger.error(f"Failed to load local LLM: {e}")
            if self.openai_client:
                logger.info("  Will fall back to OpenAI")
    
    def get_embedding(self, text: str, force_provider: Optional[str] = None):
        """Get embedding. Auto-selects provider based on config."""
        use_local = settings.use_local_embeddings if force_provider is None else (force_provider == "local")
        
        if use_local and self.local_embedder:
            embedding = self.local_embedder.encode(text, convert_to_numpy=True)
            return embedding.tolist()
        elif self.openai_client:
            response = self.openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=text,
            )
            return response.data[0].embedding
        else:
            raise RuntimeError("No embedding provider available!")
    
    def generate_answer(self, question: str, context: str, max_tokens: int = 500,
                        force_provider: Optional[str] = None):
        """Generate answer. Auto-selects provider based on config."""
        use_local = settings.use_local_llm if force_provider is None else (force_provider == "local")
        
        if use_local and self.local_llm:
            return self._generate_local(question, context, max_tokens)
        elif self.openai_client:
            return self._generate_openai(question, context, max_tokens)
        else:
            raise RuntimeError("No LLM provider available!")
    
    def _generate_local(self, question: str, context: str, max_tokens: int):
        """Generate using local LLM."""
        system_prompt = """You are an internal assistant answering questions using ONLY the provided context.
Rules:
- Answer based ONLY on the context provided
- Cite sources using [1], [2], etc.
- If context doesn't contain the answer, say so clearly
- Be concise and structured (2-3 paragraphs max)
- Don't make up information"""

        user_prompt = f"""Question: {question}

Context:
{context}

Write a helpful answer based on the context above:"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        
        response = self.local_llm.create_chat_completion(
            messages=messages,
            temperature=0.1,
            top_p=0.9,
            max_tokens=max_tokens,
        )
        
        return response["choices"][0]["message"]["content"].strip()
    
    def _generate_openai(self, question: str, context: str, max_tokens: int):
        """Generate using OpenAI."""
        prompt = f"""You are helping users find information from internal wiki documentation.

Answer the user's question using the sources provided below. Follow these rules:
1. Synthesize information from multiple sources when relevant
2. Cite sources inline using [1], [2], etc.
3. Be concise but comprehensive (2-4 paragraphs)
4. If sources don't fully answer the question, say so
5. Use a professional but friendly tone

User Question: {question}

Sources:
{context}

Provide your answer:"""
        
        response = self.openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers questions based on provided documentation."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=max_tokens,
        )
        
        return response.choices[0].message.content
    
    def get_active_providers(self):
        """Return current provider status."""
        return {
            "embeddings": "local" if (settings.use_local_embeddings and self.local_embedder) else "openai",
            "llm": "local" if (settings.use_local_llm and self.local_llm) else "openai",
            "local_embedder_loaded": self.local_embedder is not None,
            "local_llm_loaded": self.local_llm is not None,
            "openai_available": self.openai_client is not None,
        }
    
    def _log_active_providers(self):
        """Log which providers are active."""
        providers = self.get_active_providers()
        logger.info(f"ACTIVE PROVIDERS:")
        logger.info(f"  Embeddings: {providers['embeddings'].upper()}")
        logger.info(f"  LLM: {providers['llm'].upper()}")


# Singleton instance
model_manager = HybridModelManager()
