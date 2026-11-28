"""
Dense Retriever - Récupération basée sur les embeddings vectoriels.
Pass
"""

from dataclasses import dataclass
from typing import Any

from ..core.interfaces import IEmbedder, IRetriever, IVectorStore
from ..core.models import Document, Query


@dataclass
class DenseRetrieverConfig:
    """Configuration pour le Dense Retriever."""

    top_k: int = 10
    similarity_threshold: float | None = None
    include_metadata_filter: bool = True
    normalize_scores: bool = True


class DenseRetriever(IRetriever):
    """
    Dense Retriever utilisant des embeddings vectoriels.

    Utilise un vector store pour rechercher les documents les plus similaires
    basé sur la similarité cosine des embeddings.
    """

    def __init__(
        self,
        vector_store: IVectorStore,
        embedder: IEmbedder,
        config: DenseRetrieverConfig | None = None,
    ):
        """
        Initialise le Dense Retriever.

        Args:
            vector_store: Store de vecteurs pour la recherche
            embedder: Modèle d'embedding pour encoder les requêtes
            config: Configuration du retriever
        """
        self.vector_store = vector_store
        self.embedder = embedder
        self.config = config or DenseRetrieverConfig()

    def retrieve(
        self,
        query: Query,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[Document]:
        """
        Récupère les documents les plus pertinents via dense retrieval.

        Args:
            query: Requête utilisateur
            top_k: Nombre de documents à récupérer (override config)
            filters: Filtres de métadonnées optionnels

        Returns:
            Liste de documents ordonnés par pertinence
        """
        k = top_k or self.config.top_k

        # Encoder la requête
        query_embedding = self.embedder.embed_query(query.text)

        # Appliquer les filtres de métadonnées si configuré
        search_filters = None
        if self.config.include_metadata_filter and (filters or getattr(query, "filters", None)):
            search_filters = {
                **(filters or {}),
                **(getattr(query, "filters", None) or {}),
            }

        # Recherche vectorielle — le contrat IVectorStore.search() retourne list[Document]
        documents = self.vector_store.search(
            query_embedding=query_embedding, top_k=k, filters=search_filters
        )

        # Synchroniser doc.score si le score n'est renseigné que dans metadata
        for doc in documents:
            if doc.score is None and "score" in doc.metadata:
                try:
                    doc.score = float(doc.metadata["score"])
                except (TypeError, ValueError):
                    doc.score = None

        # Filtrer par seuil de similarité si configuré
        if self.config.similarity_threshold is not None:
            documents = [
                d
                for d in documents
                if (d.score if d.score is not None else d.metadata.get("score", 0))
                >= self.config.similarity_threshold
            ]

        # Normaliser les scores si demandé
        if self.config.normalize_scores and documents:
            documents = self._normalize_scores(documents)

        return documents

    def _normalize_scores(self, documents: list[Document]) -> list[Document]:
        """
        Normalise les scores entre 0 et 1.

        Args:
            documents: Documents avec scores

        Returns:
            Documents avec scores normalisés
        """
        scores = [
            doc.score if doc.score is not None else doc.metadata.get("score", 0)
            for doc in documents
        ]
        if not scores:
            return documents

        min_score = min(scores)
        max_score = max(scores)
        score_range = max_score - min_score

        if score_range == 0:
            # Tous les scores sont identiques
            for doc in documents:
                doc.metadata["score"] = 1.0
                doc.score = 1.0
            return documents

        # Normalisation min-max
        for doc in documents:
            original_score = doc.score if doc.score is not None else doc.metadata.get("score", 0)
            normalized_score = (original_score - min_score) / score_range
            doc.metadata["score"] = normalized_score
            doc.metadata["original_score"] = original_score
            doc.score = normalized_score

        return documents

    def get_config(self) -> dict[str, Any]:
        """Retourne la configuration actuelle."""
        return {
            "type": "dense",
            "top_k": self.config.top_k,
            "similarity_threshold": self.config.similarity_threshold,
            "include_metadata_filter": self.config.include_metadata_filter,
            "normalize_scores": self.config.normalize_scores,
        }

    def update_config(self, **kwargs) -> None:
        """
        Met à jour la configuration dynamiquement.

        Args:
            **kwargs: Paramètres de configuration à mettre à jour
        """
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
