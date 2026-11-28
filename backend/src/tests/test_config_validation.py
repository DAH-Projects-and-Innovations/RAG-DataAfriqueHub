"""
Tests de validation des configurations YAML via Pydantic.

Vérifie que :
- les configs valides passent sans erreur
- les champs obligatoires manquants lèvent une ValueError au chargement
- les variables d'environnement sont correctement substituées
- le SemanticChunker et les nouvelles fonctionnalités de l'interface IVectorStore sont testés

Lancement :
    cd backend
    pytest src/tests/test_config_validation.py -v
"""

import os
import sys
import tempfile

import pytest

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from src.core.config_schema import (
    ComponentConfig,
    PipelineConfigSchema,
)
from src.core.factory import RAGPipelineFactory

# ─── Config minimale valide ───────────────────────────────────────────────────

VALID_CONFIG = {
    "embedder": {"name": "sentence_transformers", "params": {"model_name": "test"}},
    "vector_store": {"name": "chroma", "params": {}},
    "retriever": {"name": "vector_retriever", "params": {}},
    "llm": {"name": "mistral", "params": {"api_key": "fake"}},
    "prompt_managers": {"name": "default", "params": {}},
}


# ─── Tests ComponentConfig ────────────────────────────────────────────────────


class TestComponentConfig:
    def test_valid_component(self):
        c = ComponentConfig(name="test_component", params={"key": "value"})
        assert c.name == "test_component"
        assert c.params == {"key": "value"}

    def test_empty_name_raises(self):
        with pytest.raises(Exception):
            ComponentConfig(name="", params={})

    def test_whitespace_name_stripped(self):
        c = ComponentConfig(name="  my_component  ")
        assert c.name == "my_component"

    def test_params_defaults_to_empty_dict(self):
        c = ComponentConfig(name="comp")
        assert c.params == {}


# ─── Tests PipelineConfigSchema ───────────────────────────────────────────────


class TestPipelineConfigSchema:
    def test_valid_config_passes(self):
        schema = PipelineConfigSchema(**VALID_CONFIG)
        assert schema.embedder.name == "sentence_transformers"
        assert schema.llm.name == "mistral"

    def test_missing_embedder_raises(self):
        config = {k: v for k, v in VALID_CONFIG.items() if k != "embedder"}
        with pytest.raises(Exception):
            PipelineConfigSchema(**config)

    def test_missing_llm_raises(self):
        config = {k: v for k, v in VALID_CONFIG.items() if k != "llm"}
        with pytest.raises(Exception):
            PipelineConfigSchema(**config)

    def test_missing_vector_store_raises(self):
        config = {k: v for k, v in VALID_CONFIG.items() if k != "vector_store"}
        with pytest.raises(Exception):
            PipelineConfigSchema(**config)

    def test_optional_reranker_absent_is_none(self):
        schema = PipelineConfigSchema(**VALID_CONFIG)
        assert schema.reranker is None

    def test_optional_query_rewriter_absent_is_none(self):
        schema = PipelineConfigSchema(**VALID_CONFIG)
        assert schema.query_rewriter is None

    def test_reranker_present(self):
        config = {
            **VALID_CONFIG,
            "reranker": {"name": "cross_encoder", "params": {"model_name": "test"}},
        }
        schema = PipelineConfigSchema(**config)
        assert schema.reranker.name == "cross_encoder"

    def test_models_list_defaults_to_empty(self):
        schema = PipelineConfigSchema(**VALID_CONFIG)
        assert schema.models == []

    def test_models_list_populated(self):
        config = {
            **VALID_CONFIG,
            "models": [
                {
                    "id": "gpt-4o-mini",
                    "label": "GPT-4o mini",
                    "provider": "openai",
                    "default": True,
                }
            ],
        }
        schema = PipelineConfigSchema(**config)
        assert len(schema.models) == 1
        assert schema.models[0].id == "gpt-4o-mini"
        assert schema.models[0].default is True

    def test_retriever_with_vector_store_in_params_raises(self):
        """vector_store ne doit pas être défini dans retriever.params du YAML."""
        config = {
            **VALID_CONFIG,
            "retriever": {
                "name": "vector_retriever",
                "params": {"vector_store": "chroma"},
            },
        }
        with pytest.raises(Exception, match="vector_store"):
            PipelineConfigSchema(**config)

    def test_retriever_with_embedder_in_params_raises(self):
        """embedder ne doit pas être défini dans retriever.params du YAML."""
        config = {
            **VALID_CONFIG,
            "retriever": {"name": "vector_retriever", "params": {"embedder": "bert"}},
        }
        with pytest.raises(Exception, match="embedder"):
            PipelineConfigSchema(**config)


# ─── Tests factory._replace_env_vars ─────────────────────────────────────────


class TestEnvVarSubstitution:
    def test_replaces_existing_env_var(self):
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("MY_TEST_KEY", "my_value_123")
            result = RAGPipelineFactory._replace_env_vars("${MY_TEST_KEY}")
            assert result == "my_value_123"

    def test_returns_raw_if_env_var_not_set(self):
        # Variable non définie → retourne la valeur brute ${...}
        with pytest.MonkeyPatch.context() as mp:
            mp.delenv("NONEXISTENT_VAR_XYZ", raising=False)
            result = RAGPipelineFactory._replace_env_vars("${NONEXISTENT_VAR_XYZ}")
            assert result == "${NONEXISTENT_VAR_XYZ}"

    def test_nested_dict_substitution(self):
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("MY_MODEL", "gpt-4o")
            config = {"llm": {"params": {"model": "${MY_MODEL}", "key": "plain"}}}
            result = RAGPipelineFactory._replace_env_vars(config)
            assert result["llm"]["params"]["model"] == "gpt-4o"
            assert result["llm"]["params"]["key"] == "plain"

    def test_list_substitution(self):
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("VAL", "substituted")
            result = RAGPipelineFactory._replace_env_vars(["${VAL}", "literal"])
            assert result == ["substituted", "literal"]

    def test_non_env_string_untouched(self):
        result = RAGPipelineFactory._replace_env_vars("just a plain string")
        assert result == "just a plain string"


# ─── Tests factory.load_config ────────────────────────────────────────────────


class TestLoadConfig:
    def _write_yaml(self, content: str) -> str:
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8")
        f.write(content)
        f.close()
        return f.name

    def test_load_valid_yaml(self):
        yaml_content = """
embedder:
  name: sentence_transformers
  params: {}
vector_store:
  name: chroma
  params: {}
retriever:
  name: vector_retriever
  params: {}
llm:
  name: mistral
  params:
    api_key: fake
prompt_managers:
  name: default
  params: {}
"""
        path = self._write_yaml(yaml_content)
        try:
            config = RAGPipelineFactory.load_config(path)
            assert config["embedder"]["name"] == "sentence_transformers"
            assert config["llm"]["name"] == "mistral"
        finally:
            os.unlink(path)

    def test_load_missing_required_field_raises(self):
        yaml_content = """
vector_store:
  name: chroma
  params: {}
retriever:
  name: vector_retriever
  params: {}
llm:
  name: mistral
  params: {}
prompt_managers:
  name: default
  params: {}
"""
        path = self._write_yaml(yaml_content)
        try:
            with pytest.raises(ValueError, match="invalide"):
                RAGPipelineFactory.load_config(path)
        finally:
            os.unlink(path)

    def test_load_nonexistent_file_raises(self):
        with pytest.raises(FileNotFoundError):
            RAGPipelineFactory.load_config("/chemin/inexistant/config.yaml")


# ─── Tests factory.create_from_config ────────────────────────────────────────────────


class TestCreateFromConfig:
    def test_create_from_config_does_not_mutate_input_config(self):
        from copy import deepcopy
        from unittest.mock import patch

        config = deepcopy(VALID_CONFIG)
        original_config = deepcopy(config)
        factory = RAGPipelineFactory()

        with patch.object(factory, "_create_component") as mock_create:
            mock_create.return_value = object()
            factory.create_from_config(config)

        assert config == original_config


# ─── Tests ComponentRegistry & isolation de RAGPipelineFactory (issue #26) ───


class TestComponentRegistry:
    """Vérifie l'isolation et l'injection de dépendances du registre de composants."""

    def test_factory_has_no_global_mutable_class_registry(self):
        assert not hasattr(RAGPipelineFactory, "_registry")

    def test_factory_instances_have_isolated_registries(self):
        class DummyA:
            pass

        class DummyB:
            pass

        factory_a = RAGPipelineFactory()
        factory_b = RAGPipelineFactory()

        factory_a.register_component("embedders", "only_in_a", DummyA)
        factory_b.register_component("embedders", "only_in_b", DummyB)

        assert factory_a.list_components("embedders") == {"embedders": ["only_in_a"]}
        assert factory_b.list_components("embedders") == {"embedders": ["only_in_b"]}
        with pytest.raises(ValueError, match="Composant non enregistré"):
            factory_a.registry.get("embedders", "only_in_b")

    def test_injected_registry_creates_component(self):
        from src.core.registry import ComponentRegistry

        class CustomEmbedder:
            def __init__(self, dim: int = 128):
                self.dim = dim

        registry = ComponentRegistry()
        registry.register("embedders", "custom", CustomEmbedder)

        factory = RAGPipelineFactory(registry=registry)
        instance = factory._create_component("embedders", {"name": "custom", "params": {"dim": 64}})
        assert isinstance(instance, CustomEmbedder)
        assert instance.dim == 64

    def test_registry_copy_is_independent(self):
        from src.core.registry import ComponentRegistry

        class CompA:
            pass

        class CompB:
            pass

        base = ComponentRegistry()
        base.register("embedders", "a", CompA)

        cloned = base.copy()
        cloned.register("embedders", "b", CompB)

        assert base.list_components("embedders") == {"embedders": ["a"]}
        assert cloned.list_components("embedders") == {"embedders": ["a", "b"]}

    def test_registry_unknown_type_raises(self):
        from src.core.registry import ComponentRegistry

        registry = ComponentRegistry()
        with pytest.raises(ValueError, match="Type de composant inconnu"):
            registry.register("unknown_type", "foo", object)
        with pytest.raises(ValueError, match="Type inconnu"):
            registry.list_components("unknown_type")

    def test_register_all_components_returns_fresh_isolated_registries(self):
        from src.implementations import register_all_components

        reg1 = register_all_components()
        reg2 = register_all_components()

        assert reg1 is not reg2
        assert "chroma" in reg1.list_components("vector_stores")["vector_stores"]

        # Muter reg1 ne doit pas affecter reg2
        reg1.register("vector_stores", "ephemeral_test_store", object)
        assert "ephemeral_test_store" in reg1.list_components("vector_stores")["vector_stores"]
        assert "ephemeral_test_store" not in reg2.list_components("vector_stores")["vector_stores"]


# ─── Tests IVectorStore.delete ────────────────────────────────────────────────


class TestChromaVectorStoreDelete:
    """Teste la méthode delete() de ChromaVectorStore avec un mock de collection."""

    def test_delete_calls_collection_delete(self):
        from unittest.mock import MagicMock, patch

        from src.vectorstores.chroma_store import ChromaVectorStore

        with patch("src.vectorstores.chroma_store.chromadb") as mock_chroma:
            mock_client = MagicMock()
            mock_collection = MagicMock()
            mock_chroma.PersistentClient.return_value = mock_client
            mock_client.get_or_create_collection.return_value = mock_collection

            store = ChromaVectorStore()
            store.delete(where={"filename": "test.pdf"})

            mock_collection.delete.assert_called_once_with(where={"filename": "test.pdf"})

    def test_delete_empty_filter_raises(self):
        from unittest.mock import MagicMock, patch

        from src.vectorstores.chroma_store import ChromaVectorStore

        with patch("src.vectorstores.chroma_store.chromadb") as mock_chroma:
            mock_client = MagicMock()
            mock_collection = MagicMock()
            mock_chroma.PersistentClient.return_value = mock_client
            mock_client.get_or_create_collection.return_value = mock_collection

            store = ChromaVectorStore()
            with pytest.raises(ValueError, match="filtre"):
                store.delete(where={})


# ─── Tests SemanticChunker ────────────────────────────────────────────────────


class TestSemanticChunker:
    """Teste le SemanticChunker avec un embedder mocké."""

    def _get_chunker_with_mock_model(self):
        from unittest.mock import MagicMock

        import numpy as np

        from src.chunkers.semantic_chunker import SemanticChunker

        chunker = SemanticChunker(breakpoint_threshold=0.5, max_chunk_size=200, min_chunk_size=10)

        # Mock du modèle : retourne des embeddings aléatoires
        mock_model = MagicMock()
        mock_model.encode.side_effect = lambda sentences, **kw: np.random.rand(len(sentences), 10)
        chunker._model = mock_model
        return chunker

    def test_chunks_non_empty_text(self):
        from src.core.models import Document

        chunker = self._get_chunker_with_mock_model()
        doc = Document(
            content=(
                "Le RAG est une technique d'IA. "
                "Elle combine la recherche de documents avec la génération de texte. "
                "Les embeddings jouent un rôle clé dans ce processus. "
                "Le modèle trouve les passages pertinents avant de répondre."
            ),
            metadata={"filename": "test.pdf"},
        )
        chunks = chunker.chunk([doc])
        assert len(chunks) >= 1
        for chunk in chunks:
            assert chunk.doc_id == doc.doc_id
            assert len(chunk.content) > 0
            assert chunk.metadata.get("chunker") == "semantic"

    def test_empty_document_skipped(self):
        from src.core.models import Document

        chunker = self._get_chunker_with_mock_model()
        doc = Document(content="", metadata={})
        chunks = chunker.chunk([doc])
        assert chunks == []

    def test_very_short_text_returns_one_chunk(self):
        from src.core.models import Document

        chunker = self._get_chunker_with_mock_model()
        doc = Document(content="Phrase courte.", metadata={})
        chunks = chunker.chunk([doc])
        # Le texte est trop court pour être découpé en phrases → 1 seul chunk
        assert len(chunks) <= 1

    def test_fallback_on_embed_error(self):
        from src.chunkers.semantic_chunker import SemanticChunker
        from src.core.models import Document

        chunker = SemanticChunker(max_chunk_size=100, min_chunk_size=5)
        # Forcer une erreur d'embedding
        from unittest.mock import MagicMock

        mock_model = MagicMock()
        mock_model.encode.side_effect = RuntimeError("GPU indisponible")
        chunker._model = mock_model

        doc = Document(
            content="Phrase 1. Phrase 2. Phrase 3. Phrase 4. Phrase 5.",
            metadata={"filename": "doc.pdf"},
        )
        # Ne doit pas lever d'exception grâce au fallback sliding-window
        chunks = chunker.chunk([doc])
        assert len(chunks) >= 1


# ─── Tests enregistrement FAISSVectorStore (issue #23) ───────────────────────


class TestFAISSVectorStoreRegistration:
    """Vérifie que FAISSVectorStore est enregistré et sélectionnable via YAML."""

    def test_faiss_is_registered_in_factory(self):
        from src.implementations import register_all_components
        from src.vectorstores.simple_store import FAISSVectorStore

        registry = register_all_components()
        factory = RAGPipelineFactory(registry=registry)
        registered = factory.list_components("vector_stores")["vector_stores"]
        assert "faiss" in registered
        assert registry.get("vector_stores", "faiss") is FAISSVectorStore

    def test_create_faiss_component_via_factory(self, tmp_path):
        from src.implementations import register_all_components
        from src.vectorstores.simple_store import FAISSVectorStore

        registry = register_all_components()
        factory = RAGPipelineFactory(registry=registry)
        store = factory._create_component(
            "vector_stores",
            {
                "name": "faiss",
                "params": {
                    "dimension": 8,
                    "persist_directory": str(tmp_path),
                    "collection_name": "test_faiss",
                },
            },
        )
        assert isinstance(store, FAISSVectorStore)
        assert store.dimension == 8
        assert store.get_collection_stats("test_faiss") == {"total_vectors": 0}

    def test_load_yaml_with_faiss_vector_store(self):
        yaml_content = """
embedder:
  name: sentence_transformers
  params: {}
vector_store:
  name: faiss
  params:
    dimension: 1024
    persist_directory: ./data/faiss_db
    collection_name: documents
retriever:
  name: vector_retriever
  params: {}
llm:
  name: mistral
  params:
    api_key: fake
prompt_managers:
  name: default
  params: {}
"""
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8")
        f.write(yaml_content)
        f.close()
        try:
            config = RAGPipelineFactory.load_config(f.name)
            assert config["vector_store"]["name"] == "faiss"
            assert config["vector_store"]["params"]["dimension"] == 1024
        finally:
            os.unlink(f.name)


# ─── Tests contrat LSP IVectorStore.search() -> list[Document] (issue #27) ───


class TestVectorStoreSearchContract:
    """Vérifie que toutes les implémentations d'IVectorStore respectent list[Document]."""

    def test_all_implementations_declare_list_document_return_type(self):
        from typing import get_type_hints

        from src.core.interfaces import IVectorStore
        from src.core.models import Document
        from src.vectorstores.chroma_store import ChromaVectorStore
        from src.vectorstores.pinecone_store import PineconeVectorStore
        from src.vectorstores.simple_store import FAISSVectorStore

        for cls in (IVectorStore, ChromaVectorStore, PineconeVectorStore, FAISSVectorStore):
            hints = get_type_hints(cls.search)
            assert hints["return"] == list[Document], (
                f"{cls.__name__}.search() doit retourner list[Document], reçu {hints['return']}"
            )

    def test_faiss_search_returns_documents_with_score_and_filters(self, tmp_path):
        from src.core.models import Chunk, Document
        from src.vectorstores.simple_store import FAISSVectorStore

        store = FAISSVectorStore(
            dimension=4, persist_directory=str(tmp_path), collection_name="lsp_test"
        )
        # Index vide → retourne []
        assert store.search([1.0, 0.0, 0.0, 0.0], top_k=5) == []

        chunks = [
            Chunk(
                content="Document sur le Sénégal",
                metadata={"filename": "senegal.pdf"},
                chunk_id="chunk-sn-1",
                embedding=[1.0, 0.0, 0.0, 0.0],
            ),
            Chunk(
                content="Document sur la Côte d'Ivoire",
                metadata={"filename": "ci.pdf"},
                chunk_id="chunk-ci-1",
                embedding=[0.0, 1.0, 0.0, 0.0],
            ),
        ]
        store.add_chunks(chunks)

        results = store.search([1.0, 0.0, 0.0, 0.0], top_k=2)
        assert len(results) == 2
        assert all(isinstance(doc, Document) for doc in results)
        assert results[0].doc_id == "chunk-sn-1"
        assert results[0].content == "Document sur le Sénégal"
        assert isinstance(results[0].score, float)
        assert results[0].metadata["score"] == results[0].score

        filtered = store.search([1.0, 0.0, 0.0, 0.0], top_k=5, filters={"filename": "ci.pdf"})
        assert len(filtered) == 1
        assert isinstance(filtered[0], Document)
        assert filtered[0].doc_id == "chunk-ci-1"

    def test_chroma_search_returns_documents_with_score(self):
        from unittest.mock import MagicMock, patch

        from src.core.models import Document
        from src.vectorstores.chroma_store import ChromaVectorStore

        with patch("src.vectorstores.chroma_store.chromadb") as mock_chroma:
            mock_client = MagicMock()
            mock_collection = MagicMock()
            mock_chroma.PersistentClient.return_value = mock_client
            mock_client.get_or_create_collection.return_value = mock_collection
            mock_collection.query.return_value = {
                "documents": [["Texte chroma"]],
                "metadatas": [[{"filename": "a.pdf"}]],
                "ids": [["chroma-1"]],
                "distances": [[0.85]],
            }

            store = ChromaVectorStore()
            results = store.search([0.1, 0.2], top_k=1)

        assert len(results) == 1
        assert isinstance(results[0], Document)
        assert results[0].doc_id == "chroma-1"
        assert results[0].score == pytest.approx(0.85)
        assert results[0].metadata["score"] == pytest.approx(0.85)

    def test_pinecone_search_returns_documents_with_score(self):
        from unittest.mock import MagicMock

        from src.core.models import Document
        from src.vectorstores.pinecone_store import PineconeVectorStore

        store = object.__new__(PineconeVectorStore)
        store.namespace = ""
        store.index = MagicMock()
        store.index.query.return_value = {
            "matches": [
                {
                    "id": "pine-1",
                    "score": 0.92,
                    "metadata": {"content": "Texte pinecone", "filename": "b.pdf"},
                }
            ]
        }

        results = store.search([0.1, 0.2], top_k=1)

        assert len(results) == 1
        assert isinstance(results[0], Document)
        assert results[0].doc_id == "pine-1"
        assert results[0].content == "Texte pinecone"
        assert results[0].score == pytest.approx(0.92)
        assert results[0].metadata["score"] == pytest.approx(0.92)


# ─── Tests ConfigurableChunker boundary-aware (fix #33) ──────────────────────


class TestConfigurableChunkerBoundaryAware:
    """Vérifie que ConfigurableChunker n'éclate plus les mots ni les phrases
    quand boundary_aware=True (défaut, fix #33)."""

    from src.chunkers.basic_chunker import ConfigurableChunker
    from src.core.models import Document

    def _make_doc(self, text: str) -> "Document":
        from src.core.models import Document

        return Document(content=text, doc_id="test-doc", metadata={})

    def test_does_not_cut_mid_word(self):
        """Les coupures de fin de chunk doivent tomber sur une frontière de mot.

        Avec boundary_aware=True et overlap=0, chaque chunk se termine sur un
        espace ou un caractère de ponctuation — jamais au milieu d'un mot.
        """
        from src.chunkers.basic_chunker import ConfigurableChunker

        # Texte sans ponctuation, overlap=0 pour des coupures nettes
        text = " ".join(["motlong"] * 80)  # ~639 chars de mots identiques
        chunker = ConfigurableChunker(chunk_size=100, chunk_overlap=0, boundary_aware=True)
        chunks = chunker.chunk([self._make_doc(text)])

        assert len(chunks) >= 2, "Il faut au moins 2 chunks pour vérifier la coupure"
        for chunk in chunks[:-1]:  # tous sauf le dernier (peut être tronqué)
            content = chunk.content
            # Le DERNIER caractère du chunk doit être un séparateur (espace ou ponctuation)
            # car le texte est composé uniquement de mots séparés par des espaces
            assert content[-1].isspace() or content[-1] in ".!?\n", (
                f"Chunk non-terminal se termine au milieu d'un mot.\n"
                f"Dernier char : {content[-1]!r}\n"
                f"Chunk : {content!r}"
            )

    def test_does_not_cut_mid_sentence(self):
        """Les coupures doivent privilégier la fin d'une phrase (.!?\\n)."""
        from src.chunkers.basic_chunker import ConfigurableChunker

        # Phrases courtes séparées par des points
        text = "Voici une première phrase. Voici une deuxième phrase. Et une troisième."
        chunker = ConfigurableChunker(chunk_size=40, chunk_overlap=0, boundary_aware=True)
        chunks = chunker.chunk([self._make_doc(text)])

        for chunk in chunks:
            content = chunk.content.strip()
            # Chaque chunk doit se terminer par un caractère de phrase ou être le dernier
            if content != text.strip():
                assert content[-1] in ".!?\n" or content[-1].isspace(), (
                    f"Chunk ne se termine pas à une frontière de phrase : {content!r}"
                )

    def test_boundary_aware_false_cuts_exactly(self):
        """boundary_aware=False doit couper exactement à chunk_size (comportement legacy)."""
        from src.chunkers.basic_chunker import ConfigurableChunker

        text = "a" * 300  # pas d'espaces ni de ponctuation → boundary ne peut pas aider
        chunker = ConfigurableChunker(chunk_size=100, chunk_overlap=0, boundary_aware=False)
        chunks = chunker.chunk([self._make_doc(text)])

        # Avec chunk_size=100, overlap=0 et 300 chars : 3 chunks de 100 chars
        assert len(chunks) == 3
        for chunk in chunks:
            assert len(chunk.content) == 100

    def test_all_text_covered_no_data_loss(self):
        """Tout le texte original doit apparaître dans au moins un chunk (pas de perte)."""
        from src.chunkers.basic_chunker import ConfigurableChunker

        text = (
            "Le RAG (Retrieval-Augmented Generation) améliore les LLMs. "
            "Il combine la recherche documentaire et la génération de texte. "
            "Les résultats sont plus précis et vérifiables."
        )
        chunker = ConfigurableChunker(chunk_size=60, chunk_overlap=10, boundary_aware=True)
        chunks = chunker.chunk([self._make_doc(text)])

        # Vérifie que l'union ordonnée des chunks couvre le texte entier :
        # on reconstruit le texte en déduisant l'overlap entre chunks consécutifs.
        assert len(chunks) >= 1
        reconstructed = chunks[0].content
        for i in range(1, len(chunks)):
            prev, curr = chunks[i - 1].content, chunks[i].content
            # Trouver le préfixe du chunk courant qui est déjà dans le précédent
            overlap_len = 0
            for k in range(min(len(prev), len(curr)), 0, -1):
                if prev.endswith(curr[:k]):
                    overlap_len = k
                    break
            reconstructed += curr[overlap_len:]

        # Le texte original doit être une sous-chaîne du texte reconstruit
        # (tolérance : normalisation des espaces multiples)
        import re

        norm_original = re.sub(r"\s+", " ", text).strip()
        norm_reconstructed = re.sub(r"\s+", " ", reconstructed).strip()
        assert norm_original in norm_reconstructed, (
            f"Le texte original n'est pas couvert par la reconstruction.\n"
            f"Original    : {norm_original!r}\n"
            f"Reconstruit : {norm_reconstructed!r}"
        )

    def test_overlap_produces_shared_content(self):
        """Avec overlap > 0, des chunks consécutifs doivent partager du contenu."""
        from src.chunkers.basic_chunker import ConfigurableChunker

        text = "mot " * 60  # 240 chars d'espace
        chunker = ConfigurableChunker(chunk_size=50, chunk_overlap=20, boundary_aware=True)
        chunks = chunker.chunk([self._make_doc(text)])

        assert len(chunks) >= 2, "Il faut au moins 2 chunks pour vérifier l'overlap"
        # Le début du chunk n+1 doit se trouver dans la fin du chunk n
        for i in range(len(chunks) - 1):
            tail = chunks[i].content[-30:].strip()
            head = chunks[i + 1].content[:30].strip()
            # Au moins un token commun entre la fin et le début des chunks adjacents
            tail_words = set(tail.split())
            head_words = set(head.split())
            assert tail_words & head_words, (
                f"Aucun mot commun entre chunk {i} et chunk {i + 1} malgré l'overlap"
            )

    def test_metadata_contains_boundary_aware_flag(self):
        """Les métadonnées du chunk doivent exposer le flag boundary_aware."""
        from src.chunkers.basic_chunker import ConfigurableChunker

        text = "Un texte quelconque pour tester les métadonnées du chunk."
        for flag in (True, False):
            chunker = ConfigurableChunker(chunk_size=200, chunk_overlap=0, boundary_aware=flag)
            chunks = chunker.chunk([self._make_doc(text)])
            assert len(chunks) >= 1
            assert chunks[0].metadata["boundary_aware"] == flag

    def test_empty_document_returns_no_chunks(self):
        """Un document vide ne doit produire aucun chunk."""
        from src.chunkers.basic_chunker import ConfigurableChunker

        chunker = ConfigurableChunker(chunk_size=100, chunk_overlap=10)
        chunks = chunker.chunk([self._make_doc("")])
        assert chunks == []

    def test_short_text_returns_one_chunk(self):
        """Un texte plus court que chunk_size doit produire exactement 1 chunk."""
        from src.chunkers.basic_chunker import ConfigurableChunker

        text = "Court."
        chunker = ConfigurableChunker(chunk_size=200, chunk_overlap=10)
        chunks = chunker.chunk([self._make_doc(text)])
        assert len(chunks) == 1
        assert chunks[0].content == text


# ─── Lancement direct ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    import subprocess

    subprocess.run(
        ["pytest", __file__, "-v", "--tb=short"],
        cwd=BACKEND_DIR,
    )
