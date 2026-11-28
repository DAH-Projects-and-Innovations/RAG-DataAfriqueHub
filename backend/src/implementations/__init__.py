import logging

from src.chunkers.basic_chunker import ConfigurableChunker
from src.chunkers.semantic_chunker import SemanticChunker
from src.core.factory import RAGPipelineFactory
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


def register_all_components():
    f = RAGPipelineFactory
    f.register_component("loaders", "text_loader", UnifiedDocumentLoader)
    f.register_component("chunkers", "overlap_chunker", ConfigurableChunker)
    f.register_component("chunkers", "semantic_chunker", SemanticChunker)
    f.register_component("embedders", "sentence_transformers", LocalSentenceEmbedder)
    f.register_component("embedders", "openai", OpenAIEmbedder)
    f.register_component("vector_stores", "chroma", ChromaVectorStore)
    f.register_component("vector_stores", "faiss", FAISSVectorStore)
    f.register_component("vector_stores", "pinecone", PineconeVectorStore)
    f.register_component("retrievers", "vector_retriever", RetrievalStrategy)
    f.register_component("rerankers", "cross_encoder", CrossEncoderReranker)
    f.register_component("rerankers", "noop", NoOpReranker)
    f.register_component("rerankers", "cohere", CohereReranker)

    # LLMs
    f.register_component("llms", "mistral", LLMAdapterFactory)
    f.register_component("llms", "huggingface", LLMAdapterFactory)
    f.register_component("llms", "openai", LLMAdapterFactory)
    f.register_component("llms", "gemini", LLMAdapterFactory)
    f.register_component("llms", "ollama", LLMAdapterFactory)

    # Query Rewriters
    f.register_component("query_rewriters", "llm_rewriter", LLMQueryRewriter)

    # Prompt Managers
    f.register_component("prompt_managers", "default", lambda: create_default_prompt_manager())

    logger.info("Composants RAG enregistrés avec succès.")
