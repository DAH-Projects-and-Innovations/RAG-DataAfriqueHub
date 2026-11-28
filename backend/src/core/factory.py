import json
import logging
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from src.retrieval.reranker import RerankerConfig

from .config_schema import PipelineConfigSchema
from .orchestrator import RAGPipeline
from .registry import ComponentRegistry

logger = logging.getLogger(__name__)


class RAGPipelineFactory:
    """
    Factory pour créer des pipelines RAG à partir de configurations.

    Utilise un ComponentRegistry injecté par instance plutôt qu'un état global
    mutable de classe, facilitant l'injection de dépendances et l'isolation des tests.
    """

    def __init__(self, registry: ComponentRegistry | None = None) -> None:
        """
        Initialise la factory avec un registre de composants dédié.

        Args:
            registry: Instance de ComponentRegistry à utiliser. Si None, un
                registre vide est créé pour cette instance.
        """
        self.registry = registry if registry is not None else ComponentRegistry()

    def register_component(self, component_type: str, name: str, component_class: Any) -> None:
        """
        Enregistre une implémentation de composant dans le registre de cette factory.

        Args:
            component_type: Type de composant (embedders, vector_stores, etc.)
            name: Nom de l'implémentation
            component_class: Classe ou callable à enregistrer
        """
        self.registry.register(component_type, name, component_class)

    @staticmethod
    def load_config(config_path: str) -> dict[str, Any]:
        """
        Charge une configuration depuis un fichier YAML ou JSON.

        Args:
            config_path: Chemin vers le fichier de configuration

        Returns:
            Dictionnaire de configuration
        """
        path = Path(config_path)

        if not path.exists():
            raise FileNotFoundError(f"Fichier de configuration introuvable: {config_path}")

        with open(path, encoding="utf-8") as f:
            if path.suffix in [".yaml", ".yml"]:
                config = yaml.safe_load(f)
            elif path.suffix == ".json":
                config = json.load(f)
            else:
                raise ValueError(f"Format non supporté: {path.suffix}")

        # Remplacement des variables d'environnement
        config = RAGPipelineFactory._replace_env_vars(config)

        # Validation du schéma avec Pydantic (erreur claire au démarrage)
        try:
            PipelineConfigSchema(**config)
            logger.info("Validation du schéma de configuration réussie")
        except ValidationError as exc:
            errors = "\n".join(
                f"  • {' → '.join(str(loc) for loc in e['loc'])}: {e['msg']}" for e in exc.errors()
            )
            raise ValueError(f"Configuration invalide dans '{config_path}':\n{errors}") from exc

        logger.info("Configuration chargée depuis: %s", config_path)
        return config

    @staticmethod
    def _replace_env_vars(config: Any) -> Any:
        """Remplace les variables d'environnement dans la configuration."""
        if isinstance(config, dict):
            return {k: RAGPipelineFactory._replace_env_vars(v) for k, v in config.items()}
        elif isinstance(config, list):
            return [RAGPipelineFactory._replace_env_vars(item) for item in config]
        elif isinstance(config, str) and config.startswith("${") and config.endswith("}"):
            env_var = config[2:-1]
            return os.getenv(env_var, config)
        return config

    def create_from_config(self, config: dict[str, Any]) -> RAGPipeline:
        """
        Crée un pipeline RAG à partir d'une configuration.

        Args:
            config: Dictionnaire de configuration

        Returns:
            Pipeline RAG configuré
        """
        logger.info("Création du pipeline depuis la configuration")

        # Création des composants obligatoires
        embedder = self._create_component("embedders", config["embedder"])
        vector_store = self._create_component("vector_stores", config["vector_store"])

        retriever_config = config["retriever"].copy()
        retriever_config["params"] = config["retriever"]["params"].copy()

        retriever_config["params"]["vector_store"] = vector_store
        retriever_config["params"]["embedder"] = embedder

        # Fix issue #22: inject document corpus for BM25 / Hybrid modes.
        # The retriever params may declare search_type="bm25"|"hybrid", or the
        # top-level retrieval mode may be one of those — in both cases we need to
        # hand the full in-memory corpus to the retriever so BM25Retriever can
        # build its index.  We attempt get_all_documents() on the vector store;
        # if it raises NotImplementedError (e.g. Pinecone) we log a clear warning
        # and fall back to an empty list, which will surface as a ValueError in
        # _get_bm25_retriever() if the mode is actually used.
        _retrieval_mode = retriever_config["params"].get("search_type", "similarity")
        if _retrieval_mode in ("bm25", "hybrid"):
            try:
                retriever_config["params"]["documents"] = vector_store.get_all_documents()
                logger.info(
                    "BM25/Hybrid mode: %d documents loaded from vector store",
                    len(retriever_config["params"]["documents"]),
                )
            except NotImplementedError as exc:
                logger.warning(
                    "BM25/Hybrid mode requested but vector store does not support "
                    "get_all_documents(): %s — 'documents' will be empty. "
                    "Switch to a local vector store (Chroma, FAISS) to use BM25/Hybrid.",
                    exc,
                )
                retriever_config["params"]["documents"] = []

        retriever = self._create_component("retrievers", retriever_config)

        # 1. Créer le PromptManager d'abord
        prompt_manager = self._create_component("prompt_managers", config["prompt_managers"])

        # 2. Passer le prompt_manager aux params du LLM avant création
        llm_config = config["llm"].copy()
        llm_config["params"] = config["llm"]["params"].copy()

        llm_config["params"]["prompt_manager"] = prompt_manager
        llm_config["params"]["provider"] = llm_config["name"]  # ex: 'ollama'

        llm = self._create_component("llms", llm_config)
        # Chunker optionnel (si absent, la route ingest utilisera ConfigurableChunker par défaut)
        chunker = None
        if "chunker" in config:
            chunker = self._create_component("chunkers", config["chunker"])

        # Création des composants optionnels
        query_rewriter = None
        if "query_rewriter" in config:
            # Passer le LLM aux params du query_rewriter
            query_rewriter_config = config["query_rewriter"].copy()
            query_rewriter_config["params"] = config["query_rewriter"]["params"].copy()

            query_rewriter_config["params"]["llm"] = llm
            query_rewriter = self._create_component("query_rewriters", query_rewriter_config)
        reranker = None
        if "reranker" in config:
            reranker = self._create_component("rerankers", config["reranker"])
        # Création du pipeline — on fusionne pipeline_config et models pour exposition via /models
        pipeline_cfg = dict(config.get("pipeline_config", {}))
        pipeline_cfg["models"] = config.get("models", [])

        pipeline = RAGPipeline(
            embedder=embedder,
            vector_store=vector_store,
            retriever=retriever,
            llm=llm,
            query_rewriter=query_rewriter,
            reranker=reranker,
            chunker=chunker,
            config=pipeline_cfg,
        )

        logger.info("Pipeline créé avec succès")
        return pipeline

    def _create_component(self, component_type: str, component_config: dict[str, Any]):
        """
        Crée un composant à partir de sa configuration.

        Args:
            component_type: Type de composant
            component_config: Configuration du composant

        Returns:
            Instance du composant
        """
        name = component_config["name"]
        params = component_config.get("params", {}).copy()  # Copier pour ne pas modifier l'original

        component_class = self.registry.get(component_type, name)
        logger.debug("Création du composant: %s/%s", component_type, name)

        try:
            # Gérer les rerankers spécialement pour convertir top_n en RerankerConfig
            if component_type == "rerankers":
                top_n = params.pop("top_n", None)
                if top_n is not None:
                    params["config"] = RerankerConfig(top_k=top_n)

            return component_class(**params)
        except Exception as e:
            logger.error("Erreur lors de la création de %s/%s: %s", component_type, name, e)
            raise

    def list_components(self, component_type: str | None = None) -> dict[str, list[str]]:
        """
        Liste les composants enregistrés dans le registre de cette factory.

        Args:
            component_type: Type spécifique ou None pour tous

        Returns:
            Dictionnaire des composants disponibles
        """
        return self.registry.list_components(component_type)
