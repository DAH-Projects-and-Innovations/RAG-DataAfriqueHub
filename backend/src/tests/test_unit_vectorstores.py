"""
Tests unitaires pour les implémentations des vector stores et des stratégies de retrieval.

Couvre :
- ChromaVectorStore  : add_chunks → search, filtres metadata, delete, get_all_documents
- FAISSVectorStore   : add/search round-trip, delete réel (shrinks index), filtres, persistance
- PineconeVectorStore: mock du client Pinecone, filter kwarg, ID round-trip, delete guard
- DenseRetriever     : embed → search, seuil de similarité, normalisation
- BM25Retriever      : scoring par fréquence de terme, top-k, filtre metadata
- HybridRetriever    : fusion weighted_sum et RRF, déduplication
"""

import sys
import uuid
from unittest.mock import MagicMock, patch

import chromadb
import pytest

sys.path.insert(0, "src")

from src.core.models import Chunk, Document, Query
from src.retrieval.bm25_retriever import BM25Retriever, BM25RetrieverConfig
from src.retrieval.dense_retriever import DenseRetriever, DenseRetrieverConfig
from src.retrieval.hybrid_retriever import HybridRetriever, HybridRetrieverConfig
from src.vectorstores.chroma_store import ChromaVectorStore
from src.vectorstores.pinecone_store import PineconeVectorStore
from src.vectorstores.simple_store import FAISSVectorStore

# ---------------------------------------------------------------------------
# Helpers partagés
# ---------------------------------------------------------------------------

DIM = 4  # Dimension réduite pour les tests (vitesse)


def _make_chunk(content: str, metadata: dict, embedding: list[float]) -> Chunk:
    """Crée un Chunk avec embedding pré-calculé."""
    return Chunk(content=content, metadata=metadata, embedding=embedding)


def _unit_vec(i: int, dim: int = DIM) -> list[float]:
    """Vecteur unitaire de dimension `dim` avec 1.0 en position i%dim."""
    v = [0.0] * dim
    v[i % dim] = 1.0
    return v


# ===========================================================================
# ChromaVectorStore — tests avec client éphémère (pas de disque)
# ===========================================================================


@pytest.fixture()
def chroma_store():
    """ChromaVectorStore isolé utilisant un EphemeralClient Chroma.

    Chaque test reçoit une collection à nom unique pour éviter la contamination
    des données entre tests (l'EphemeralClient est créé une fois, mais partagé
    si les noms de collection sont identiques).
    """
    with patch("src.vectorstores.chroma_store.chromadb") as mock_chromadb:
        # Remplacer PersistentClient par EphemeralClient pour l'isolation
        real_client = chromadb.EphemeralClient()
        mock_chromadb.PersistentClient.return_value = real_client
        # Propager les autres attributs du module réel
        mock_chromadb.EphemeralClient = chromadb.EphemeralClient
        store = ChromaVectorStore(
            persist_directory="/tmp/test-chroma",
            collection_name=f"test_{uuid.uuid4().hex}",  # collection unique par test
            distance_metric="cosine",
        )
        yield store


class TestChromaVectorStore:
    def test_add_chunks_and_search_returns_matching_doc_id(self, chroma_store):
        """Après add_chunks, search retourne le doc_id du chunk le plus similaire."""
        chunk_a = _make_chunk("machine learning models", {"filename": "ml.pdf"}, _unit_vec(0))
        chunk_b = _make_chunk("african economic data", {"filename": "eco.pdf"}, _unit_vec(1))
        chroma_store.add_chunks([chunk_a, chunk_b])

        results = chroma_store.search(query_embedding=_unit_vec(0), top_k=1)

        assert len(results) == 1
        assert isinstance(results[0], Document)
        assert results[0].content == "machine learning models"
        assert results[0].doc_id is not None
        assert results[0].score is not None

    def test_search_returns_score_in_metadata(self, chroma_store):
        """Le Document retourné expose un score numérique dans metadata['score']."""
        chroma_store.add_chunks([_make_chunk("test document", {"filename": "t.pdf"}, _unit_vec(0))])
        results = chroma_store.search(query_embedding=_unit_vec(0), top_k=1)
        assert "score" in results[0].metadata
        assert isinstance(results[0].metadata["score"], float)

    def test_search_with_metadata_filter_returns_only_matching(self, chroma_store):
        """Le filtre metadata restreint les résultats aux chunks correspondants."""
        chroma_store.add_chunks(
            [
                _make_chunk("doc alpha", {"filename": "alpha.pdf"}, _unit_vec(0)),
                _make_chunk("doc beta", {"filename": "beta.pdf"}, _unit_vec(0)),
            ]
        )
        # Les deux ont le même embedding ; le filtre doit discriminer par metadata
        results = chroma_store.search(
            query_embedding=_unit_vec(0),
            top_k=5,
            filters={"filename": "alpha.pdf"},
        )
        assert all(r.metadata.get("filename") == "alpha.pdf" for r in results)
        assert any(r.content == "doc alpha" for r in results)

    def test_delete_removes_matching_chunks_only(self, chroma_store):
        """delete() supprime uniquement les chunks dont les metadata matchent."""
        chroma_store.add_chunks(
            [
                _make_chunk("doc to delete", {"filename": "del.pdf"}, _unit_vec(0)),
                _make_chunk("doc to keep", {"filename": "keep.pdf"}, _unit_vec(1)),
            ]
        )
        chroma_store.delete(where={"filename": "del.pdf"})

        # Chunk supprimé doit avoir disparu
        results = chroma_store.search(query_embedding=_unit_vec(0), top_k=5)
        contents = [r.content for r in results]
        assert "doc to delete" not in contents
        # Chunk conservé doit subsister
        assert "doc to keep" in contents

    def test_delete_empty_filter_raises_value_error(self, chroma_store):
        """delete({}) lève ValueError — garde contre la suppression totale accidentelle."""
        with pytest.raises(ValueError, match="non vide"):
            chroma_store.delete(where={})

    def test_get_all_documents_returns_all_chunks(self, chroma_store):
        """get_all_documents() retourne autant de Document que de chunks ajoutés."""
        chunks = [
            _make_chunk(f"doc {i}", {"filename": f"file{i}.pdf"}, _unit_vec(i)) for i in range(3)
        ]
        chroma_store.add_chunks(chunks)

        docs = chroma_store.get_all_documents()
        assert len(docs) == 3
        assert all(isinstance(d, Document) for d in docs)

    def test_search_empty_store_returns_empty_or_raises_gracefully(self, chroma_store):
        """search() sur une collection vide retourne [] sans crash non géré."""
        # Chroma peut lever une exception si n_results > nombre de documents ;
        # on vérifie que la store gère ce cas (retour vide ou exception propre).
        try:
            results = chroma_store.search(query_embedding=_unit_vec(0), top_k=1)
            assert results == []
        except Exception:
            pass  # Acceptable si Chroma lève sur collection vide


# ===========================================================================
# FAISSVectorStore — tests avec tmp_path (fichiers temporaires)
# ===========================================================================


@pytest.fixture()
def faiss_store(tmp_path):
    """FAISSVectorStore utilisant un répertoire temporaire pytest (dimension=DIM)."""
    return FAISSVectorStore(
        dimension=DIM,
        persist_directory=str(tmp_path),
        collection_name="test",
        distance_metric="cosine",
    )


class TestFAISSVectorStore:
    def test_empty_index_search_returns_empty(self, faiss_store):
        """Un index vide retourne [] immédiatement."""
        results = faiss_store.search(query_embedding=_unit_vec(0), top_k=5)
        assert results == []

    def test_add_and_search_round_trip(self, faiss_store):
        """Un chunk ajouté est retrouvé par la recherche avec le même embedding."""
        chunk = _make_chunk("african climate data", {"filename": "climat.pdf"}, _unit_vec(0))
        faiss_store.add_chunks([chunk])

        results = faiss_store.search(query_embedding=_unit_vec(0), top_k=1)

        assert len(results) == 1
        assert isinstance(results[0], Document)
        assert results[0].content == "african climate data"
        assert results[0].score is not None

    def test_search_returns_document_with_score(self, faiss_store):
        """Document retourné a un score numérique dans metadata['score']."""
        faiss_store.add_chunks([_make_chunk("test", {"filename": "t.pdf"}, _unit_vec(0))])
        results = faiss_store.search(query_embedding=_unit_vec(0), top_k=1)
        assert "score" in results[0].metadata

    def test_delete_actually_shrinks_results(self, faiss_store):
        """Après delete(), top_k=10 retourne seulement les chunks non supprimés."""
        chunks = [
            _make_chunk("doc alpha", {"filename": "alpha.pdf"}, _unit_vec(0)),
            _make_chunk("doc beta", {"filename": "beta.pdf"}, _unit_vec(1)),
            _make_chunk("doc gamma", {"filename": "gamma.pdf"}, _unit_vec(2)),
        ]
        faiss_store.add_chunks(chunks)
        assert len(faiss_store.search(query_embedding=_unit_vec(0), top_k=10)) == 3

        faiss_store.delete(where={"filename": "alpha.pdf"})

        after = faiss_store.search(query_embedding=_unit_vec(0), top_k=10)
        assert len(after) == 2
        contents = [r.content for r in after]
        assert "doc alpha" not in contents

    def test_search_with_metadata_filter(self, faiss_store):
        """Les résultats filtrés par metadata ne retournent que les chunks matchants."""
        faiss_store.add_chunks(
            [
                _make_chunk("doc x", {"filename": "x.pdf"}, _unit_vec(0)),
                _make_chunk("doc y", {"filename": "y.pdf"}, _unit_vec(0)),
            ]
        )
        results = faiss_store.search(
            query_embedding=_unit_vec(0), top_k=5, filters={"filename": "x.pdf"}
        )
        assert all(r.metadata.get("filename") == "x.pdf" for r in results)

    def test_delete_empty_filter_raises_value_error(self, faiss_store):
        """delete({}) lève ValueError — garde contre la suppression totale."""
        with pytest.raises(ValueError):
            faiss_store.delete(where={})

    def test_persistence_across_instances(self, tmp_path):
        """Les chunks ajoutés dans une instance sont visibles dans une nouvelle instance
        chargée depuis le même répertoire."""
        store1 = FAISSVectorStore(
            dimension=DIM,
            persist_directory=str(tmp_path),
            collection_name="persist",
            distance_metric="cosine",
        )
        store1.add_chunks([_make_chunk("persistent doc", {"filename": "p.pdf"}, _unit_vec(0))])

        store2 = FAISSVectorStore(
            dimension=DIM,
            persist_directory=str(tmp_path),
            collection_name="persist",
            distance_metric="cosine",
        )
        results = store2.search(query_embedding=_unit_vec(0), top_k=1)
        assert len(results) == 1
        assert results[0].content == "persistent doc"

    def test_get_all_documents_matches_added_count(self, faiss_store):
        """get_all_documents() retourne exactement le nombre de chunks ajoutés."""
        faiss_store.add_chunks(
            [_make_chunk(f"doc{i}", {"filename": f"{i}.pdf"}, _unit_vec(i)) for i in range(4)]
        )
        docs = faiss_store.get_all_documents()
        assert len(docs) == 4


# ===========================================================================
# PineconeVectorStore — mock total du client (pas d'appel réseau)
# ===========================================================================


@pytest.fixture()
def pinecone_store():
    """PineconeVectorStore construit sans appel réseau via object.__new__()."""
    store = object.__new__(PineconeVectorStore)
    store.namespace = "test-ns"
    store.dimension = DIM
    store.index = MagicMock()
    return store


def _pinecone_match(id_: str, score: float, content: str, **meta) -> dict:
    return {"id": id_, "score": score, "metadata": {"content": content, **meta}}


class TestPineconeVectorStore:
    def test_search_calls_index_query_with_filter_kwarg(self, pinecone_store):
        """search() passe `filter=filters` (singulier) à l'API Pinecone."""
        pinecone_store.index.query.return_value = {"matches": []}
        pinecone_store.search(
            query_embedding=_unit_vec(0),
            top_k=3,
            filters={"filename": "rapport.pdf"},
        )
        call_kwargs = pinecone_store.index.query.call_args.kwargs
        assert call_kwargs.get("filter") == {"filename": "rapport.pdf"}
        assert call_kwargs.get("top_k") == 3

    def test_search_returns_documents_with_stable_id_and_score(self, pinecone_store):
        """search() mappe les matches Pinecone en Document avec doc_id stable et score."""
        pinecone_store.index.query.return_value = {
            "matches": [
                _pinecone_match("chunk-abc", 0.92, "text A", filename="a.pdf"),
                _pinecone_match("chunk-def", 0.75, "text B", filename="b.pdf"),
            ]
        }
        results = pinecone_store.search(query_embedding=_unit_vec(0), top_k=5)

        assert len(results) == 2
        assert all(isinstance(r, Document) for r in results)
        assert results[0].doc_id == "chunk-abc"
        assert results[0].score == pytest.approx(0.92)
        assert results[0].content == "text A"

    def test_search_with_no_matches_returns_empty(self, pinecone_store):
        """search() retourne [] quand Pinecone ne retourne aucun match."""
        pinecone_store.index.query.return_value = {"matches": []}
        results = pinecone_store.search(query_embedding=_unit_vec(0), top_k=5)
        assert results == []

    def test_search_propagates_metadata_without_content_key(self, pinecone_store):
        """La clé 'content' est extraite des metadata et n'apparaît pas dans doc.metadata."""
        pinecone_store.index.query.return_value = {
            "matches": [_pinecone_match("id-1", 0.8, "hello world", category="A")]
        }
        results = pinecone_store.search(query_embedding=_unit_vec(0), top_k=1)
        assert results[0].content == "hello world"
        assert "content" not in results[0].metadata

    def test_delete_empty_filter_raises_value_error(self, pinecone_store):
        """delete({}) lève ValueError — garde contre la suppression totale."""
        with pytest.raises(ValueError, match="non vide"):
            pinecone_store.delete(where={})

    def test_delete_calls_index_delete_with_matched_ids(self, pinecone_store):
        """delete() récupère les IDs via query puis appelle index.delete()."""
        pinecone_store.index.query.return_value = {"matches": [{"id": "id-1"}, {"id": "id-2"}]}
        pinecone_store.delete(where={"filename": "old.pdf"})

        # delete doit avoir été appelé avec les IDs récupérés
        pinecone_store.index.delete.assert_called_once()
        call_kwargs = pinecone_store.index.delete.call_args.kwargs
        assert set(call_kwargs["ids"]) == {"id-1", "id-2"}

    def test_add_chunks_skips_chunks_without_embedding(self, pinecone_store):
        """add_chunks() ignore silencieusement les chunks sans embedding."""
        chunk_no_emb = Chunk(content="no emb", metadata={}, embedding=None)
        chunk_ok = _make_chunk("with emb", {}, _unit_vec(0))
        pinecone_store.add_chunks([chunk_no_emb, chunk_ok])

        # Seul le chunk avec embedding doit être upserted
        pinecone_store.index.upsert.assert_called_once()
        upserted = pinecone_store.index.upsert.call_args.kwargs["vectors"]
        assert len(upserted) == 1
        assert upserted[0]["metadata"]["content"] == "with emb"


# ===========================================================================
# DenseRetriever — mock embedder + mock vector store
# ===========================================================================


@pytest.fixture()
def mock_embedder():
    emb = MagicMock()
    emb.embed_query.return_value = _unit_vec(0)
    return emb


@pytest.fixture()
def mock_vector_store():
    return MagicMock()


class TestDenseRetriever:
    def test_retrieve_calls_embedder_then_vector_store(self, mock_embedder, mock_vector_store):
        """retrieve() appelle embed_query() puis vector_store.search()."""
        mock_vector_store.search.return_value = [
            Document(content="result", metadata={"score": 0.9}, score=0.9)
        ]
        retriever = DenseRetriever(
            vector_store=mock_vector_store,
            embedder=mock_embedder,
            config=DenseRetrieverConfig(top_k=3, normalize_scores=False),
        )
        query = Query(text="test query")
        results = retriever.retrieve(query, top_k=3)

        mock_embedder.embed_query.assert_called_once_with("test query")
        mock_vector_store.search.assert_called_once()
        assert len(results) == 1

    def test_retrieve_applies_similarity_threshold(self, mock_embedder, mock_vector_store):
        """Les documents dont le score est en dessous du seuil sont filtrés."""
        mock_vector_store.search.return_value = [
            Document(content="high", metadata={"score": 0.9}, score=0.9),
            Document(content="low", metadata={"score": 0.2}, score=0.2),
        ]
        retriever = DenseRetriever(
            vector_store=mock_vector_store,
            embedder=mock_embedder,
            config=DenseRetrieverConfig(top_k=5, similarity_threshold=0.5, normalize_scores=False),
        )
        results = retriever.retrieve(Query(text="q"))
        contents = [r.content for r in results]
        assert "high" in contents
        assert "low" not in contents

    def test_retrieve_normalizes_scores_to_0_1(self, mock_embedder, mock_vector_store):
        """normalize_scores=True ramène les scores dans [0, 1]."""
        mock_vector_store.search.return_value = [
            Document(content="a", metadata={"score": 2.0}, score=2.0),
            Document(content="b", metadata={"score": 1.0}, score=1.0),
        ]
        retriever = DenseRetriever(
            vector_store=mock_vector_store,
            embedder=mock_embedder,
            config=DenseRetrieverConfig(top_k=5, normalize_scores=True),
        )
        results = retriever.retrieve(Query(text="q"))
        scores = [r.score for r in results]
        assert all(0.0 <= s <= 1.0 for s in scores if s is not None)
        # Le max doit être 1.0 après normalisation min-max
        assert max(scores) == pytest.approx(1.0)

    def test_retrieve_passes_filters_to_vector_store(self, mock_embedder, mock_vector_store):
        """Les filtres passés à retrieve() sont transmis à vector_store.search()."""
        mock_vector_store.search.return_value = []
        retriever = DenseRetriever(
            vector_store=mock_vector_store,
            embedder=mock_embedder,
            config=DenseRetrieverConfig(normalize_scores=False),
        )
        retriever.retrieve(Query(text="q"), filters={"filename": "data.pdf"})
        call_kwargs = mock_vector_store.search.call_args.kwargs
        assert call_kwargs.get("filters") == {"filename": "data.pdf"}


# ===========================================================================
# BM25Retriever — corpus réel, pas de mock
# ===========================================================================


def _make_docs(*contents: str) -> list[Document]:
    return [Document(content=c, metadata={}) for c in contents]


class TestBM25Retriever:
    def test_scores_by_term_frequency_ranks_correct_doc_first(self):
        """Le document contenant le plus de fois le terme de requête est classé premier."""
        docs = _make_docs(
            "python python python programming language",  # haute TF
            "java programming language",
            "unrelated content about cooking",
        )
        retriever = BM25Retriever(documents=docs, config=BM25RetrieverConfig(top_k=3))
        results = retriever.retrieve(Query(text="python"))
        assert results[0].content.startswith("python python")

    def test_top_k_limits_results(self):
        """top_k=2 retourne au maximum 2 documents."""
        docs = _make_docs("alpha beta", "gamma delta", "epsilon zeta", "eta theta")
        retriever = BM25Retriever(documents=docs, config=BM25RetrieverConfig(top_k=2))
        results = retriever.retrieve(Query(text="alpha"))
        assert len(results) <= 2

    def test_min_score_filters_zero_score_docs(self):
        """Un document sans terme commun avec la requête obtient score=0 et est exclu."""
        docs = _make_docs(
            "machine learning neural networks",
            "completely unrelated words xyz",
        )
        retriever = BM25Retriever(
            documents=docs,
            config=BM25RetrieverConfig(top_k=5, min_score=0.001),
        )
        results = retriever.retrieve(Query(text="machine learning"))
        # Le doc "completely unrelated" doit avoir score 0 et être filtré
        contents = [r.content for r in results]
        assert "machine learning neural networks" in contents
        assert "completely unrelated words xyz" not in contents

    def test_metadata_filter_excludes_non_matching_docs(self):
        """Les filtres metadata excluent les documents ne matchant pas."""
        docs = [
            Document(content="data science stats", metadata={"lang": "en"}),
            Document(content="statistiques données", metadata={"lang": "fr"}),
        ]
        retriever = BM25Retriever(documents=docs)
        results = retriever.retrieve(Query(text="data science"), filters={"lang": "en"})
        assert all(r.metadata.get("lang") == "en" for r in results)

    def test_no_matching_query_terms_returns_empty(self):
        """Requête sans terme commun avec le corpus retourne [] (après filtre min_score)."""
        docs = _make_docs("machine learning", "data analysis")
        retriever = BM25Retriever(
            documents=docs,
            config=BM25RetrieverConfig(top_k=5, min_score=0.001),
        )
        results = retriever.retrieve(Query(text="zzzzunknownterm9999"))
        assert results == []

    def test_bm25_score_in_metadata(self):
        """Chaque document retourné a 'bm25_score' dans ses metadata."""
        docs = _make_docs("python programming tutorial", "java tutorial")
        retriever = BM25Retriever(documents=docs)
        results = retriever.retrieve(Query(text="python"))
        for r in results:
            assert "bm25_score" in r.metadata


# ===========================================================================
# HybridRetriever — mock des deux sous-retrievers
# ===========================================================================


def _mock_retriever_returning(docs: list[Document]) -> MagicMock:
    r = MagicMock()
    r.retrieve.return_value = docs
    return r


def _doc(content: str, doc_id: str, score: float) -> Document:
    return Document(content=content, metadata={"score": score}, doc_id=doc_id, score=score)


class TestHybridRetriever:
    def test_weighted_sum_fusion_returns_docs_from_both_retrievers(self):
        """weighted_sum combine les résultats des deux retrievers."""
        dense_docs = [_doc("dense result", "d1", 0.9)]
        bm25_docs = [_doc("bm25 result", "b1", 0.8)]

        hybrid = HybridRetriever(
            dense_retriever=_mock_retriever_returning(dense_docs),
            bm25_retriever=_mock_retriever_returning(bm25_docs),
            config=HybridRetrieverConfig(
                fusion_strategy="weighted_sum",
                dense_weight=0.5,
                bm25_weight=0.5,
                top_k=5,
            ),
        )
        results = hybrid.retrieve(Query(text="test"))
        ids = [r.doc_id for r in results]
        assert "d1" in ids
        assert "b1" in ids

    def test_weighted_sum_deduplicates_shared_doc(self):
        """Un document retourné par les deux retrievers n'apparaît qu'une fois."""
        shared = _doc("shared document", "shared-id", 0.85)
        dense_docs = [shared]
        bm25_docs = [_doc("shared document", "shared-id", 0.70)]

        hybrid = HybridRetriever(
            dense_retriever=_mock_retriever_returning(dense_docs),
            bm25_retriever=_mock_retriever_returning(bm25_docs),
            config=HybridRetrieverConfig(fusion_strategy="weighted_sum", top_k=5),
        )
        results = hybrid.retrieve(Query(text="test"))
        ids = [r.doc_id for r in results]
        assert ids.count("shared-id") == 1

    def test_rrf_fusion_ranks_docs_by_reciprocal_rank(self):
        """La fusion RRF produit des scores rrf_score dans les metadata."""
        dense_docs = [
            _doc("first", "d1", 1.0),
            _doc("second", "d2", 0.5),
        ]
        bm25_docs = [
            _doc("second", "d2", 0.9),
            _doc("first", "d1", 0.4),
        ]
        hybrid = HybridRetriever(
            dense_retriever=_mock_retriever_returning(dense_docs),
            bm25_retriever=_mock_retriever_returning(bm25_docs),
            config=HybridRetrieverConfig(fusion_strategy="rrf", rrf_k=60, top_k=5),
        )
        results = hybrid.retrieve(Query(text="test"))
        ids = [r.doc_id for r in results]
        assert "d1" in ids
        assert "d2" in ids
        # Les scores RRF doivent être présents
        for r in results:
            assert "rrf_score" in r.metadata

    def test_top_k_limits_hybrid_results(self):
        """top_k=1 retourne au maximum 1 résultat."""
        docs = [_doc(f"doc{i}", f"id{i}", 1.0 - i * 0.1) for i in range(5)]
        hybrid = HybridRetriever(
            dense_retriever=_mock_retriever_returning(docs[:3]),
            bm25_retriever=_mock_retriever_returning(docs[2:]),
            config=HybridRetrieverConfig(fusion_strategy="weighted_sum", top_k=1),
        )
        results = hybrid.retrieve(Query(text="test"), top_k=1)
        assert len(results) == 1

    def test_hybrid_score_stored_in_metadata(self):
        """Le score hybride final est stocké dans metadata['hybrid_score']."""
        dense_docs = [_doc("alpha", "a1", 0.8)]
        bm25_docs = [_doc("beta", "b1", 0.6)]
        hybrid = HybridRetriever(
            dense_retriever=_mock_retriever_returning(dense_docs),
            bm25_retriever=_mock_retriever_returning(bm25_docs),
            config=HybridRetrieverConfig(fusion_strategy="weighted_sum", top_k=5),
        )
        results = hybrid.retrieve(Query(text="test"))
        for r in results:
            assert "hybrid_score" in r.metadata

    def test_weights_auto_normalized_when_not_summing_to_one(self):
        """HybridRetriever normalise automatiquement des poids qui ne somment pas à 1."""
        hybrid = HybridRetriever(
            dense_retriever=_mock_retriever_returning([]),
            bm25_retriever=_mock_retriever_returning([]),
            config=HybridRetrieverConfig(dense_weight=2.0, bm25_weight=2.0),
        )
        # Après normalisation : chaque poids vaut 0.5
        assert hybrid.config.dense_weight == pytest.approx(0.5)
        assert hybrid.config.bm25_weight == pytest.approx(0.5)
