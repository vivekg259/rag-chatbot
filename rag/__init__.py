"""RAG Chatbot — ask questions over your own documents.

Runs fully offline by default (TF-IDF retrieval + extractive answers, no
API key, no extra packages). Add GEMINI_API_KEY or OPENAI_API_KEY to get
generated answers grounded in the retrieved chunks.
"""

__version__ = "1.0.0"
