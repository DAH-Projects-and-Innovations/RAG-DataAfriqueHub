# src/core/interfaces.py
# ==========================================

from abc import ABC, abstractmethod
from typing import Any

from .models import Chunk, Document, Query


class IDocumentLoader(ABC):
    """Interface pour charger des documents depuis différentes sources"""

    @abstractmethod
    def load(self, source: str, **kwargs) -> list[Document]:
        """
        Charge des documents depuis une source

        Args:
            source: Chemin, URL ou identifiant de la source
            **kwargs: Paramètres spécifiques au loader

        Returns:
            Liste de documents
        """
        pass

    @abstractmethod
    def get_supported_formats(self) -> list[str]:
        """Retourne les formats supportés par ce loader"""
        pass


class IChunker(ABC):
    """Interface pour découper des documents en chunks"""

    @abstractmethod
    def chunk(self, documents: list[Document], **kwargs) -> list[Chunk]:
        """
        Découpe les documents en chunks

        Args:
            documents: Liste de documents à découper
            **kwargs: Paramètres de chunking (taille, overlap, etc.)

        Returns:
            Liste de chunks
        """
        pass


class IEmbedder(ABC):
    """Interface pour générer des embeddings"""

    @abstractmethod
    def embed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
        """
        Génère des embeddings pour une liste de textes

        Args:
            texts: Liste de textes
            **kwargs: Paramètres du modèle d'embedding

        Returns:
            Liste d'embeddings (vecteurs)
        """
        pass

    @abstractmethod
    def embed_query(self, query: str, **kwargs) -> list[float]:
        """
        Génère un embedding pour une requête

        Args:
            query: Texte de la requête

        Returns:
            Vecteur d'embedding
        """
        pass

    @abstractmethod
    def get_dimension(self) -> int:
        """Retourne la dimension des vecteurs"""
        pass


class IVectorStore(ABC):
    """Interface pour stocker et rechercher des vecteurs"""

    @abstractmethod
    def add_chunks(self, chunks: list[Chunk]) -> None:
        """
        Ajoute des chunks dans le vector store

        Args:
            chunks: Liste de chunks avec embeddings
        """
        pass

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[Document]:
        """
        Recherche les documents les plus similaires.

        Args:
            query_embedding: Vecteur de la requête
            top_k: Nombre de résultats à retourner
            filters: Filtres de métadonnées optionnels
                     (ex: {"source": "rapport.pdf", "lang": "fr"}).
                     ``None`` signifie aucun filtre — tous les documents sont candidats.

        Returns:
            Liste de documents ordonnés par similarité décroissante
        """
        pass

    @abstractmethod
    def delete(self, where: dict[str, Any]) -> None:
        """
        Supprime les chunks correspondant aux filtres metadata donnés.

        Args:
            where: Dictionnaire de filtres metadata (ex: {"filename": "rapport.pdf"})
        """
        pass

    @abstractmethod
    def delete_collection(self, collection_name: str) -> None:
        """Supprime une collection"""
        pass

    @abstractmethod
    def get_collection_stats(self, collection_name: str) -> dict[str, Any]:
        """Retourne les statistiques d'une collection"""
        pass

    def get_all_documents(self) -> list[Document]:
        """
        Retourne tous les documents stockés dans le vector store.

        Utilisé pour alimenter le corpus BM25/Hybrid après ingestion.
        Les implémentations qui ne supportent pas le fetch complet du corpus
        (ex: Pinecone sans index de fetch) doivent lever NotImplementedError
        avec un message explicite.

        Returns:
            Liste de tous les documents (content + metadata)
        """
        raise NotImplementedError(
            f"{type(self).__name__} ne supporte pas get_all_documents(). "
            "Le mode BM25/Hybrid nécessite un vector store local (Chroma, FAISS)."
        )


class IRetriever(ABC):
    """Interface pour la récupération de documents"""

    @abstractmethod
    def retrieve(self, query: Query, top_k: int = 5, **kwargs) -> list[Document]:
        """
        Récupère les documents pertinents pour une requête

        Args:
            query: Requête avec embedding
            top_k: Nombre de documents à retourner
            **kwargs: Paramètres de récupération

        Returns:
            Liste de documents pertinents
        """
        pass


class IReranker(ABC):
    """Interface pour réordonner les résultats"""

    @abstractmethod
    def rerank(
        self, query: Query, documents: list[Document], top_k: int = 5, **kwargs
    ) -> list[Document]:
        """
        Réordonne les documents par pertinence

        Args:
            query: Objet requête
            documents: Documents à réordonner
            top_k: Nombre de documents à retourner après reranking
            **kwargs: Paramètres du reranker

        Returns:
            Documents réordonnés
        """
        pass


class IQueryRewriter(ABC):
    """Interface pour réécrire/améliorer les requêtes"""

    @abstractmethod
    def rewrite(self, query: str, **kwargs) -> list[str]:
        """
        Réécrit ou génère des variantes d'une requête

        Args:
            query: Requête originale
            **kwargs: Paramètres de réécriture

        Returns:
            Liste de requêtes réécrites/augmentées
        """
        pass


class ILLM(ABC):
    """Interface pour les modèles de langage"""

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """
        Génère une réponse à partir d'un prompt

        Args:
            prompt: Prompt d'entrée
            **kwargs: Paramètres de génération (temperature, max_tokens, etc.)

        Returns:
            Texte généré
        """
        pass

    @abstractmethod
    def generate_with_context(self, query: str, context: list[Document], **kwargs) -> str:
        """
        Génère une réponse en utilisant le contexte

        Args:
            query: Question de l'utilisateur
            context: Documents de contexte
            **kwargs: Paramètres de génération

        Returns:
            Réponse générée
        """
        pass
