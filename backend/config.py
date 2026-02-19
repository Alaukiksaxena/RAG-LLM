import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Settings:
    def __init__(self):
        # Wiki Configuration
        self.wiki_path = Path(os.getenv("WIKI_PATH"))
        self.wiki_base_url = os.getenv("WIKI_BASE_URL")
        
        # Qdrant Configuration
        self.qdrant_host = os.getenv("QDRANT_HOST", "localhost")
        self.qdrant_port = int(os.getenv("QDRANT_PORT", 6333))
        self.collection_name = os.getenv("COLLECTION_NAME", "wiki_docs")
        
        # Model Selection (can switch anytime)
        self.use_local_embeddings = os.getenv("USE_LOCAL_EMBEDDINGS", "false").lower() == "true"
        self.use_local_llm = os.getenv("USE_LOCAL_LLM", "false").lower() == "true"
        
        # OpenAI Configuration
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        
        # Local Models Configuration
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
        self.llm_model_path = Path(os.getenv("LLM_MODEL_PATH", "models/Meta-Llama-3.1-8B-Instruct-Q5_K_M.gguf"))
        
        # Application
        self.log_level = os.getenv("LOG_LEVEL", "INFO")

settings = Settings()
