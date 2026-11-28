"""
Exceptions métier du pipeline RAG.

Le pipeline lève ces exceptions au lieu de transformer les échecs en réponses
« réussies » : c'est à la couche appelante (API, scripts…) de décider du statut
HTTP et de la forme de la réponse.
"""


class RAGPipelineError(Exception):
    """Erreur de base du pipeline RAG."""

    default_step: str | None = None

    def __init__(self, message: str, *, step: str | None = None) -> None:
        super().__init__(message)
        self.step = step if step is not None else self.default_step

    def to_dict(self) -> dict[str, str | None]:
        """Représentation sérialisable utilisée par la couche API."""
        return {"error": type(self).__name__, "step": self.step, "message": str(self)}


class EmbeddingError(RAGPipelineError):
    """Échec de génération d'un embedding (requête ou documents)."""

    default_step = "embedding"


class RetrievalError(RAGPipelineError):
    """Échec de la récupération de documents (retriever / vector store)."""

    default_step = "retrieval"


class GenerationError(RAGPipelineError):
    """Échec de génération de la réponse par le LLM."""

    default_step = "generation"


class VectorStoreError(RAGPipelineError):
    """Échec d'une opération sur le vector store (ex: suppression)."""

    default_step = "vector_store"
