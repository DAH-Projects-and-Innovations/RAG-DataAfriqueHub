"""
Tests d'intégration du pipeline RAG (orchestrateur).

Teste le flux complet embed → retrieve → rerank → generate avec des
mocks légers pour chaque composant — aucun modèle réel n'est chargé.

Lancement :
    cd backend
    pytest src/tests/test_integration_pipeline.py -v
"""

import os
import sys
from unittest.mock import MagicMock

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from src.core.models import Chunk, Document, RAGResponse
from src.core.orchestrator import RAGPipeline

# ─── Helpers ─────────────────────────────────────────────────────────────────


def _make_chunk(content: str, filename: str = "test.pdf") -> Chunk:
    return Chunk(
        content=content,
        doc_id="doc-1",
        metadata={"filename": filename, "source": filename},
    )


def _make_pipeline(
    llm_answer: str = "Réponse générée.",
    retrieved_docs: list[Document] | None = None,
) -> RAGPipeline:
    """Crée un pipeline avec tous les composants mockés."""
    if retrieved_docs is None:
        retrieved_docs = [
            Document(
                content="Le RAG combine recherche et génération.",
                metadata={"filename": "test.pdf"},
            ),
            Document(
                content="Les embeddings représentent le sens des phrases.",
                metadata={"filename": "test.pdf"},
            ),
        ]

    embedder = MagicMock()
    embedder.embed_texts.return_value = [[0.1] * 10] * 5
    embedder.embed_query.return_value = [0.1] * 10
    embedder.get_dimension.return_value = 10

    vector_store = MagicMock()
    vector_store.search.return_value = retrieved_docs

    retriever = MagicMock()
    retriever.retrieve.return_value = retrieved_docs

    llm = MagicMock()
    llm.generate_with_context.return_value = llm_answer

    pipeline = RAGPipeline(
        embedder=embedder,
        vector_store=vector_store,
        retriever=retriever,
        llm=llm,
        config={"models": [], "enable_caching": True},
    )
    return pipeline


# ─── Tests ingest ─────────────────────────────────────────────────────────────


class TestPipelineIngest:
    def test_ingest_calls_loader_chunker_embedder_store(self):
        pipeline = _make_pipeline()

        loader = MagicMock()
        loader.load.return_value = [
            Document(content="Texte du document de test.", metadata={"filename": "doc.txt"}),
        ]

        chunker = MagicMock()
        chunker.chunk.return_value = [
            _make_chunk("Texte du document de test."),
        ]

        count = pipeline.ingest(loader=loader, chunker=chunker, source="/fake/path")

        loader.load.assert_called_once_with("/fake/path")
        chunker.chunk.assert_called_once()
        pipeline.embedder.embed_texts.assert_called_once()
        pipeline.vector_store.add_chunks.assert_called_once()
        assert count == 1

    def test_ingest_empty_documents_returns_zero(self):
        pipeline = _make_pipeline()
        loader = MagicMock()
        loader.load.return_value = []
        chunker = MagicMock()

        count = pipeline.ingest(loader=loader, chunker=chunker, source="/empty")
        assert count == 0

    def test_ingest_empty_chunks_returns_zero(self):
        pipeline = _make_pipeline()
        loader = MagicMock()
        loader.load.return_value = [Document(content="Texte.", metadata={})]
        chunker = MagicMock()
        chunker.chunk.return_value = []

        count = pipeline.ingest(loader=loader, chunker=chunker, source="/path")
        assert count == 0


# ─── Tests query ──────────────────────────────────────────────────────────────


class TestPipelineQuery:
    def test_query_returns_rag_response(self):
        pipeline = _make_pipeline(llm_answer="Voici la réponse.")
        response = pipeline.query("Qu'est-ce que le RAG ?")
        assert isinstance(response, RAGResponse)
        assert response.answer == "Voici la réponse."

    def test_query_returns_sources(self):
        docs = [Document(content="Doc 1.", metadata={"filename": "a.pdf"})]
        pipeline = _make_pipeline(retrieved_docs=docs)
        response = pipeline.query("Question ?")
        assert len(response.sources) == 1

    def test_query_deduplication(self):
        """Les documents avec le même doc_id ne doivent apparaître qu'une fois."""
        duplicate_doc = Document(content="Identique.", metadata={})
        duplicate_doc.doc_id = "same-id"
        docs = [duplicate_doc, duplicate_doc]

        pipeline = _make_pipeline(retrieved_docs=docs)
        response = pipeline.query("Test déduplication")
        # Après déduplication, une seule source
        assert len(response.sources) == 1

    def test_query_with_reranker(self):
        pipeline = _make_pipeline()
        reranker = MagicMock()
        reranker.rerank.return_value = [
            Document(content="Top résultat.", metadata={"filename": "best.pdf"}),
        ]
        pipeline.reranker = reranker

        response = pipeline.query("Question ré-rankée ?", rerank_top_k=1)
        reranker.rerank.assert_called_once()
        assert len(response.sources) == 1

    def test_query_reranker_error_does_not_crash(self):
        """Si le reranker lève une erreur, le pipeline doit continuer sans reranking."""
        pipeline = _make_pipeline(llm_answer="Réponse sans rerank.")
        reranker = MagicMock()
        reranker.rerank.side_effect = RuntimeError("Reranker cassé")
        pipeline.reranker = reranker

        response = pipeline.query("Question ?")
        assert isinstance(response, RAGResponse)
        assert "Réponse sans rerank." == response.answer

    def test_query_metadata_contains_steps(self):
        pipeline = _make_pipeline()
        response = pipeline.query("Test metadata")
        assert "steps" in response.metadata

    def test_query_with_query_rewriter(self):
        pipeline = _make_pipeline()
        query_rewriter = MagicMock()
        query_rewriter.rewrite.return_value = ["Version 1", "Version 2"]
        pipeline.query_rewriter = query_rewriter

        response = pipeline.query("Question originale")
        query_rewriter.rewrite.assert_called_once()
        assert isinstance(response, RAGResponse)


# ─── Tests unitaires isolés des étapes de query() (issue #28) ────────────────


class TestPipelineQuerySteps:
    """Vérifie chaque étape extraite de RAGPipeline.query() en isolation."""

    def test_run_step_returns_fallback_when_optional(self):
        pipeline = _make_pipeline()
        result = pipeline._run_step(
            "optional_step",
            lambda: (_ for _ in ()).throw(RuntimeError("boom")),
            fallback=["default"],
            required=False,
        )
        assert result == ["default"]

    def test_run_step_reraises_when_required(self):
        import pytest

        pipeline = _make_pipeline()
        with pytest.raises(RuntimeError, match="fatal"):
            pipeline._run_step(
                "critical_step",
                lambda: (_ for _ in ()).throw(RuntimeError("fatal")),
                required=True,
            )

    def test_rewrite_query_falls_back_on_error(self):
        pipeline = _make_pipeline()
        pipeline.query_rewriter = MagicMock()
        pipeline.query_rewriter.rewrite.side_effect = RuntimeError("rewriter down")
        metadata: dict = {"steps": []}

        queries = pipeline._rewrite_query("Question ?", metadata, {})
        assert queries == ["Question ?"]
        assert metadata["steps"] == []

    def test_deduplicate_documents_preserves_order_and_none_ids(self):
        d1 = Document(content="A", metadata={}, doc_id="id-1")
        d1_dup = Document(content="A dup", metadata={}, doc_id="id-1")
        d2 = Document(content="B", metadata={}, doc_id="id-2")
        d_none = Document(content="No ID", metadata={})
        d_none.doc_id = None

        unique = RAGPipeline._deduplicate_documents([d1, d2, d1_dup, d_none])
        assert unique == [d1, d2, d_none]

    def test_retrieve_documents_skips_failed_variant_only(self):
        doc_ok = Document(content="OK", metadata={}, doc_id="ok-1")
        pipeline = _make_pipeline(retrieved_docs=[doc_ok])
        pipeline.embedder.embed_query.side_effect = [RuntimeError("embed fail"), [0.1] * 10]
        metadata: dict = {"steps": []}

        docs = pipeline._retrieve_documents(["bad variant", "good variant"], 5, metadata, {})
        assert docs == [doc_ok]
        # Le retriever ne doit être appelé que pour la variante qui a réussi l'embedding
        assert pipeline.retriever.retrieve.call_count == 1
        assert metadata["steps"] == [{"step": "retrieval", "num_docs": 1}]

    def test_apply_citations_appends_sources_when_enabled(self):
        pipeline = _make_pipeline()
        docs = [Document(content="Texte", metadata={"source": "rapport.pdf", "page": 3}, score=0.9)]
        metadata: dict = {"steps": []}

        with_cit = pipeline._apply_citations("Réponse.", docs, True, metadata)
        assert "**Sources:**" in with_cit
        assert "rapport.pdf (page 3)" in with_cit
        assert metadata.get("citations_added") is True

        metadata_off: dict = {"steps": []}
        without_cit = pipeline._apply_citations("Réponse.", docs, False, metadata_off)
        assert without_cit == "Réponse."
        assert "citations_added" not in metadata_off


# ─── Tests exceptions métier au lieu de faux succès (issue #29) ──────────────


class TestPipelineDomainErrors:
    """Les échecs critiques lèvent des exceptions métier au lieu d'être masqués."""

    def test_generation_failure_raises_generation_error(self):
        import pytest

        from src.core.exceptions import GenerationError

        pipeline = _make_pipeline()
        pipeline.llm.generate_with_context.side_effect = RuntimeError("LLM hors service")

        with pytest.raises(GenerationError, match="LLM hors service") as exc_info:
            pipeline.query("Question ?")
        assert exc_info.value.step == "generation"
        assert isinstance(exc_info.value.__cause__, RuntimeError)

    def test_embedding_failure_on_all_variants_raises_embedding_error(self):
        import pytest

        from src.core.exceptions import EmbeddingError

        pipeline = _make_pipeline()
        pipeline.embedder.embed_query.side_effect = RuntimeError("embedder down")

        with pytest.raises(EmbeddingError):
            pipeline.query("Question ?")
        pipeline.retriever.retrieve.assert_not_called()

    def test_retriever_failure_on_all_variants_raises_retrieval_error(self):
        import pytest

        from src.core.exceptions import RetrievalError

        pipeline = _make_pipeline()
        pipeline.retriever.retrieve.side_effect = RuntimeError("store down")

        with pytest.raises(RetrievalError):
            pipeline.query("Question ?")

    def test_partial_variant_failure_is_reported_as_warning(self):
        doc = Document(content="OK", metadata={}, doc_id="ok-1")
        pipeline = _make_pipeline(retrieved_docs=[doc])
        pipeline.query_rewriter = MagicMock()
        pipeline.query_rewriter.rewrite.return_value = ["v1", "v2"]
        pipeline.embedder.embed_query.side_effect = [RuntimeError("fail v1"), [0.1] * 10]

        response = pipeline.query("Question ?")

        assert response.sources == [doc]
        warnings = response.metadata["warnings"]
        assert len(warnings) == 1
        assert warnings[0]["step"] == "embedding"
        assert warnings[0]["degraded"] is True

    def test_reranker_failure_is_reported_as_warning(self):
        pipeline = _make_pipeline(llm_answer="Réponse.")
        pipeline.reranker = MagicMock()
        pipeline.reranker.rerank.side_effect = RuntimeError("Reranker cassé")

        response = pipeline.query("Question ?")

        assert response.answer == "Réponse."
        assert response.metadata["warnings"][0]["step"] == "reranking"

    def test_healthy_query_has_no_warnings(self):
        response = _make_pipeline().query("Question ?")
        assert "warnings" not in response.metadata


# ─── Tests delete_document ────────────────────────────────────────────────────


class TestPipelineDeleteDocument:
    def test_delete_calls_vector_store_delete(self):
        pipeline = _make_pipeline()
        pipeline.vector_store.delete = MagicMock()

        result = pipeline.delete_document("rapport.pdf")
        pipeline.vector_store.delete.assert_called_once_with(where={"filename": "rapport.pdf"})
        assert result is True

    def test_delete_raises_vector_store_error_on_failure(self):
        """Une erreur du store ne doit plus être confondue avec « document introuvable »."""
        import pytest

        from src.core.exceptions import VectorStoreError

        pipeline = _make_pipeline()
        pipeline.vector_store.delete = MagicMock(side_effect=RuntimeError("Erreur store"))

        with pytest.raises(VectorStoreError, match="fichier.pdf"):
            pipeline.delete_document("fichier.pdf")


# ─── Tests get_stats ──────────────────────────────────────────────────────────


class TestPipelineGetStats:
    def test_get_stats_raises_pipeline_error_instead_of_error_dict(self):
        import pytest

        from src.core.exceptions import RAGPipelineError

        pipeline = _make_pipeline()
        pipeline.embedder.get_dimension.side_effect = RuntimeError("modèle indisponible")

        with pytest.raises(RAGPipelineError, match="statistiques"):
            pipeline.get_stats()

    def test_get_stats_returns_dict(self):
        pipeline = _make_pipeline()
        stats = pipeline.get_stats()
        assert isinstance(stats, dict)
        assert "embedder" in stats
        assert "vector_store" in stats
        assert "retriever" in stats
        assert "llm" in stats

    def test_get_stats_shows_optional_components(self):
        pipeline = _make_pipeline()
        stats = pipeline.get_stats()
        assert "optional_components" in stats
        assert stats["optional_components"]["reranker"] is None
        assert stats["optional_components"]["query_rewriter"] is None


# ─── Lancement direct ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    import subprocess

    subprocess.run(
        ["pytest", __file__, "-v", "--tb=short"],
        cwd=BACKEND_DIR,
    )
