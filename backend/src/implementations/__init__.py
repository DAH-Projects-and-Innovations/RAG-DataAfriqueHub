import logging

from src.chunkers.basic_chunker import ConfigurableChunker
from src.chunkers.semantic_chunker import SemanticChunker
from src.core.registry import ComponentRegistry
from src.embedders.dummy_embedder import LocalSentenceEmbedder
from src.embedders.openai_embedder import OpenAIEmbedder
from src.implementations.llm_query_rewriter import LLMQueryRewriter
from src.llm.llm_factory import LLMAdapterFactory
from src.llm.prompt_manager import create_default_prompt_manager
from src.loaders.text_loader import UnifiedDocumentLoader
from src.retrieval.reranker import CohereReranker, CrossEncoderReranker, NoOpReranker
from src.retrieval.retrieval_strategy import RetrievalStrategy
from src.vectorstores.chroma_store import ChromaVectorStore
from src.vectorstores.pinecone_store import PineconeVectorStore
from src.vectorstores.simple_store import FAISSVectorStore

logger = logging.getLogger(__name__)


def register_all_components(registry: ComponentRegistry | None = None) -> ComponentRegistry:
    """
    Enregistre tous les composants RAG dans un ComponentRegistry.

    Args:
        registry: Registre existant à peupler. Si None, un nouveau
            ComponentRegistry isolé est créé et retourné.

    Returns:
        Le ComponentRegistry peuplé avec tous les composants standards.
    """
    reg = registry if registry is not None else ComponentRegistry()
    reg.register("loaders", "text_loader", UnifiedDocumentLoader)
    reg.register("chunkers", "overlap_chunker", ConfigurableChunker)
    reg.register("chunkers", "semantic_chunker", SemanticChunker)
    reg.register("embedders", "sentence_transformers", LocalSentenceEmbedder)
    reg.register("embedders", "openai", OpenAIEmbedder)
    reg.register("vector_stores", "chroma", ChromaVectorStore)
    reg.register("vector_stores", "faiss", FAISSVectorStore)
    reg.register("vector_stores", "pinecone", PineconeVectorStore)
    reg.register("retrievers", "vector_retriever", RetrievalStrategy)
    reg.register("rerankers", "cross_encoder", CrossEncoderReranker)
    reg.register("rerankers", "noop", NoOpReranker)
    reg.register("rerankers", "cohere", CohereReranker)

    # LLMs
    reg.register("llms", "mistral", LLMAdapterFactory)
    reg.register("llms", "huggingface", LLMAdapterFactory)
    reg.register("llms", "openai", LLMAdapterFactory)
    reg.register("llms", "gemini", LLMAdapterFactory)
    reg.register("llms", "ollama", LLMAdapterFactory)

    # Query Rewriters
    reg.register("query_rewriters", "llm_rewriter", LLMQueryRewriter)

    # Prompt Managers
    reg.register("prompt_managers", "default", lambda: create_default_prompt_manager())

    logger.info("Composants RAG enregistrés avec succès.")
    return reg
