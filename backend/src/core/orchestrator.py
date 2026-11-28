import logging
from collections.abc import Callable
from typing import Any, TypeVar

from .interfaces import (
    ILLM,
    IChunker,
    IDocumentLoader,
    IEmbedder,
    IQueryRewriter,
    IReranker,
    IRetriever,
    IVectorStore,
)
from .models import Document, Query, RAGResponse

logger = logging.getLogger(__name__)
T = TypeVar("T")


class RAGPipeline:
    """
    Orchestrateur de pipeline RAG modulaire et configurable
    """

    def __init__(
        self,
        embedder: IEmbedder,
        vector_store: IVectorStore,
        retriever: IRetriever,
        llm: ILLM,
        query_rewriter: IQueryRewriter | None = None,
        reranker: IReranker | None = None,
        chunker: IChunker | None = None,
        config: dict[str, Any] | None = None,
    ):
        """
        Initialise le pipeline RAG

        Args:
            embedder: Composant pour générer les embeddings
            vector_store: Composant pour stocker/rechercher les vecteurs
            retriever: Composant pour récupérer les documents
            llm: Composant pour générer les réponses
            query_rewriter: Composant optionnel pour réécrire les requêtes
            reranker: Composant optionnel pour réordonner les résultats
            config: Configuration du pipeline
        """
        self.embedder = embedder
        self.vector_store = vector_store
        self.retriever = retriever
        self.llm = llm
        self.query_rewriter = query_rewriter
        self.reranker = reranker
        self.chunker = chunker
        self.config = config or {}

        logger.info(
            f"Pipeline RAG initialisé avec: "
            f"embedder={type(embedder).__name__}, "
            f"vector_store={type(vector_store).__name__}, "
            f"retriever={type(retriever).__name__}, "
            f"llm={type(llm).__name__}, "
            f"query_rewriter={type(query_rewriter).__name__ if query_rewriter else None}, "
            f"reranker={type(reranker).__name__ if reranker else None}"
        )

    def ingest(self, loader: IDocumentLoader, chunker: IChunker, source: str, **kwargs) -> int:
        """
        Ingère des documents dans le pipeline

        Args:
            loader: Loader pour charger les documents
            chunker: Chunker pour découper les documents
            source: Source des documents
            **kwargs: Paramètres supplémentaires

        Returns:
            Nombre de chunks ingérés
        """
        logger.info(f"Début de l'ingestion depuis: {source}")

        # 1. Chargement des documents
        documents = loader.load(source, **kwargs.get("loader_params", {}))
        logger.info(f"{len(documents)} documents chargés")

        if not documents:
            logger.warning("Aucun document chargé")
            return 0

        # 2. Chunking
        chunks = chunker.chunk(documents, **kwargs.get("chunker_params", {}))
        logger.info(f"{len(chunks)} chunks créés")

        if not chunks:
            logger.warning("Aucun chunk créé")
            return 0

        # 3. Génération des embeddings
        texts = [chunk.content for chunk in chunks]
        embeddings = self.embedder.embed_texts(texts)

        for chunk, embedding in zip(chunks, embeddings, strict=False):
            chunk.embedding = embedding

        logger.info(f"Embeddings générés pour {len(chunks)} chunks")

        # 4. Stockage dans le vector store
        self.vector_store.add_chunks(chunks)
        logger.info(f"{len(chunks)} chunks stockés dans le vector store")

        return len(chunks)

    def _run_step(
        self,
        step_name: str,
        fn: Callable[[], T],
        *,
        fallback: T | None = None,
        required: bool = False,
    ) -> T:
        """
        Exécute une étape du pipeline selon une politique d'erreur explicite.

        Args:
            step_name: Nom lisible de l'étape (utilisé dans les logs)
            fn: Callable sans argument exécutant l'étape
            fallback: Valeur retournée en cas d'échec lorsque required=False
            required: Si True, l'exception est relancée après logging

        Returns:
            Résultat de `fn()` ou `fallback` si l'étape non-critique échoue.
        """
        try:
            return fn()
        except Exception as exc:
            logger.error("Erreur lors de l'étape '%s': %s", step_name, exc)
            if required:
                raise
            return fallback  # type: ignore[return-value]

    def _rewrite_query(
        self,
        query_text: str,
        metadata: dict[str, Any],
        rewriter_params: dict[str, Any],
    ) -> list[str]:
        """Étape 1 : réécriture optionnelle de la requête en variantes."""
        if not self.query_rewriter:
            return [query_text]

        def _execute() -> list[str]:
            queries = self.query_rewriter.rewrite(query_text, **rewriter_params)
            logger.info("Requête réécrite en %d variantes", len(queries))
            metadata["steps"].append({"step": "query_rewriting", "num_queries": len(queries)})
            return queries

        return self._run_step(
            "query_rewriting",
            _execute,
            fallback=[query_text],
            required=False,
        )

    def _retrieve_for_query(
        self,
        query_text: str,
        top_k: int,
        retriever_params: dict[str, Any],
    ) -> list[Document]:
        """Encode une requête et récupère les documents correspondants."""
        query_obj = Query(text=query_text)
        query_obj.embedding = self.embedder.embed_query(query_text)
        # Embedding et retrieval restent atomiques afin qu'un échec d'embedding
        # n'appelle pas le retriever avec un Query non embeddé (fix #13).
        return self.retriever.retrieve(query_obj, top_k=top_k, **retriever_params)

    @staticmethod
    def _deduplicate_documents(documents: list[Document]) -> list[Document]:
        """
        Dédoublonne les documents par doc_id stable en préservant l'ordre (fix #9).

        Les documents sans doc_id (cas de fallback) sont conservés tels quels.
        """
        seen_ids: set[str] = set()
        unique_docs: list[Document] = []
        for doc in documents:
            if doc.doc_id is None:
                unique_docs.append(doc)
            elif doc.doc_id not in seen_ids:
                seen_ids.add(doc.doc_id)
                unique_docs.append(doc)
        return unique_docs

    def _retrieve_documents(
        self,
        queries: list[str],
        top_k: int,
        metadata: dict[str, Any],
        retriever_params: dict[str, Any],
    ) -> list[Document]:
        """Étapes 2 & 3 : embedding, retrieval sur chaque variante et dédoublonnage."""
        all_documents: list[Document] = []
        for variant in queries:
            docs = self._run_step(
                f"retrieval[{variant}]",
                lambda q=variant: self._retrieve_for_query(q, top_k, retriever_params),
                fallback=[],
                required=False,
            )
            all_documents.extend(docs)

        unique_docs = self._deduplicate_documents(all_documents)
        logger.info("%d documents uniques récupérés", len(unique_docs))
        metadata["steps"].append({"step": "retrieval", "num_docs": len(unique_docs)})
        return unique_docs

    def _rerank_documents(
        self,
        query_text: str,
        documents: list[Document],
        rerank_k: int,
        metadata: dict[str, Any],
        reranker_params: dict[str, Any],
    ) -> list[Document]:
        """Étape 4 : reranking optionnel des documents récupérés."""
        if not self.reranker or not documents:
            return documents

        def _execute() -> list[Document]:
            query_obj = Query(text=query_text)
            reranked = self.reranker.rerank(
                query_obj,
                documents,
                top_k=rerank_k,
                **reranker_params,
            )
            logger.info("Documents rerankés, top %d conservés", len(reranked))
            metadata["steps"].append({"step": "reranking", "num_docs": len(reranked)})
            return reranked

        return self._run_step(
            "reranking",
            _execute,
            fallback=documents,
            required=False,
        )

    def _generate_answer(
        self,
        query_text: str,
        documents: list[Document],
        metadata: dict[str, Any],
        llm_params: dict[str, Any],
    ) -> str:
        """Étape 5 : génération de la réponse à partir du contexte récupéré."""
        try:
            answer = self.llm.generate_with_context(query_text, documents, **llm_params)
            logger.info("Réponse générée avec succès")
            metadata["steps"].append({"step": "generation", "answer_length": len(answer)})
            return answer
        except Exception as exc:
            logger.error("Erreur lors de l'étape 'generation': %s", exc)
            return f"Erreur lors de la génération de la réponse: {exc}"

    def _apply_citations(
        self,
        answer: str,
        documents: list[Document],
        include_citations: bool,
        metadata: dict[str, Any],
    ) -> str:
        """Étape 6 : ajout optionnel des citations numérotées en fin de réponse."""
        if include_citations and documents:
            metadata["citations_added"] = True
            return self._format_with_citations(answer, documents)
        return answer

    def query(
        self, query_text: str, top_k: int = 5, rerank_top_k: int | None = None, **kwargs
    ) -> RAGResponse:
        """
        Exécute une requête sur le pipeline RAG.

        Orchestre séquentiellement : réécriture, retrieval + dédoublonnage,
        reranking, génération et formatage des citations.

        Args:
            query_text: Texte de la requête
            top_k: Nombre de documents à récupérer
            rerank_top_k: Nombre de documents après reranking
            **kwargs: Paramètres supplémentaires par étape
                (rewriter_params, retriever_params, reranker_params,
                llm_params, include_citations)

        Returns:
            Réponse RAG avec sources et métadonnées d'exécution
        """
        logger.info("Requête reçue: %s", query_text)
        metadata: dict[str, Any] = {"original_query": query_text, "steps": [], "top_k": top_k}

        queries = self._rewrite_query(query_text, metadata, kwargs.get("rewriter_params", {}))
        unique_docs = self._retrieve_documents(
            queries, top_k, metadata, kwargs.get("retriever_params", {})
        )
        unique_docs = self._rerank_documents(
            query_text,
            unique_docs,
            rerank_top_k or top_k,
            metadata,
            kwargs.get("reranker_params", {}),
        )
        answer = self._generate_answer(
            query_text, unique_docs, metadata, kwargs.get("llm_params", {})
        )
        answer = self._apply_citations(
            answer, unique_docs, bool(kwargs.get("include_citations", False)), metadata
        )

        return RAGResponse(answer=answer, sources=unique_docs, metadata=metadata, query=query_text)

    def _format_with_citations(self, answer: str, sources: list[Document]) -> str:
        """
        Ajoute des citations numérotées à la fin de la réponse

        Args:
            answer: Réponse générée
            sources: Documents sources

        Returns:
            Réponse avec citations formatées
        """
        if not sources:
            return answer

        citations = "\n\n**Sources:**\n"
        for i, doc in enumerate(sources, 1):
            # Extrait les métadonnées pertinentes
            source_info = doc.metadata.get("source", "Source inconnue")
            page = doc.metadata.get("page", "")

            citation = f"[{i}] {source_info}"
            if page:
                citation += f" (page {page})"
            # Récupérer le score de façon sûre (supporte Document ou Chunk-like)
            score_val = getattr(doc, "score", None)
            if score_val is None:
                try:
                    score_val = (
                        float(doc.metadata.get("score"))
                        if doc.metadata.get("score") is not None
                        else None
                    )
                except Exception:
                    score_val = None

            if score_val is not None:
                try:
                    citation += f" (score: {score_val:.3f})"
                except Exception:
                    citation += f" (score: {score_val})"

            citations += f"{citation}\n"

        return answer + citations

    def get_stats(self) -> dict[str, Any]:
        """Retourne les statistiques du pipeline"""
        try:
            stats = {
                "embedder": {
                    "type": type(self.embedder).__name__,
                    "dimension": self.embedder.get_dimension(),
                },
                "vector_store": {
                    "type": type(self.vector_store).__name__,
                },
                "retriever": {"type": type(self.retriever).__name__},
                "llm": {"type": type(self.llm).__name__},
                "optional_components": {
                    "query_rewriter": type(self.query_rewriter).__name__
                    if self.query_rewriter
                    else None,
                    "reranker": type(self.reranker).__name__ if self.reranker else None,
                },
                "config": self.config,
            }
            return stats
        except Exception as e:
            logger.error(f"Erreur lors de la récupération des stats: {e}")
            return {"error": str(e)}

    def delete_document(self, filename: str) -> bool:
        """
        Supprime un document du vector store en utilisant son nom de source.

        Args:
            filename: Le nom d'origine du fichier à supprimer

        Returns:
            True si la suppression a été tentée, False en cas d'erreur
        """
        logger.info(f"Demande de suppression du document: {filename}")
        try:
            # On utilise le vector_store pour supprimer les entrées.
            # La plupart des VectorStores (Chroma, Pinecone) utilisent un filtre 'where'
            # On filtre sur 'filename' (basename) — 'source' contient le chemin complet
            self.vector_store.delete(where={"filename": filename})

            logger.info(f"Document {filename} supprimé avec succès du vector store")
            return True
        except Exception as e:
            logger.error(f"Erreur lors de la suppression de {filename} dans le pipeline: {e}")
            return False
