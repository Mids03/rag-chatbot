# --- Configuration ---
OLLAMA_URL = "http://localhost:11434"  # URL for your local Ollama server
OLLAMA_EMBED_MODEL = "nomic-embed-text"     # <-- FIX: Use a real embedding model
OLLAMA_CHAT_MODEL = "llama3.2:1b"           # <-- This is fine, it's for chat
QDRANT_COLLECTION = "pdf_rag_store"   # Qdrant collection name