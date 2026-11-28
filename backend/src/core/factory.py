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

logger = logging.getLogger(__name__)


class RAGPipelineFactory:
    """Factory pour créer des pipelines RAG à partir de configurations"""

    # Registre des implémentations disponibles
    _registry: dict[str, dict[str, type]] = {
        "embedders": {},
        "vector_stores": {},
        "retrievers": {},
        "rerankers": {},
        "query_rewriters": {},
        "llms": {},
        "loaders": {},
        "chunkers": {},
        "prompt_managers": {},
    }

    @classmethod
    def register_component(cls, component_type: str, name: str, component_class: type):
        """
        Enregistre une implémentation de composant

        Args:
            component_type: Type de composant (embedders, vector_stores, etc.)
            name: Nom de l'implémentation
            component_class: Classe à enregistrer
        """
        if component_type not in cls._registry:
            raise ValueError(f"Type de composant inconnu: {component_type}")

        cls._registry[component_type][name] = component_class
        logger.info(f"Composant enregistré: {component_type}/{name}")

    @classmethod
    def load_config(cls, config_path: str) -> dict[str, Any]:
        """
        Charge une configuration depuis un fichier YAML ou JSON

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
        config = cls._replace_env_vars(config)

        # Validation du schéma avec Pydantic (erreur claire au démarrage)
        try:
            PipelineConfigSchema(**config)
            logger.info("Validation du schéma de configuration réussie")
        except ValidationError as exc:
            errors = "\n".join(
                f"  • {' → '.join(str(loc) for loc in e['loc'])}: {e['msg']}" for e in exc.errors()
            )
            raise ValueError(f"Configuration invalide dans '{config_path}':\n{errors}") from exc

        logger.info(f"Configuration chargée depuis: {config_path}")
        return config

    @classmethod
    def _replace_env_vars(cls, config: Any) -> Any:
        """Remplace les variables d'environnement dans la configuration"""
        if isinstance(config, dict):
            return {k: cls._replace_env_vars(v) for k, v in config.items()}
        elif isinstance(config, list):
            return [cls._replace_env_vars(item) for item in config]
        elif isinstance(config, str) and config.startswith("${") and config.endswith("}"):
            env_var = config[2:-1]
            return os.getenv(env_var, config)
        return config

    @classmethod
    def create_from_config(cls, config: dict[str, Any]) -> RAGPipeline:
        """
        Crée un pipeline RAG à partir d'une configuration

        Args:
            config: Dictionnaire de configuration

        Returns:
            Pipeline RAG configuré
        """
        logger.info("Création du pipeline depuis la configuration")

        # Création des composants obligatoires
        embedder = cls._create_component("embedders", config["embedder"])
        vector_store = cls._create_component("vector_stores", config["vector_store"])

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

        retriever = cls._create_component("retrievers", retriever_config)

        # 1. Créer le PromptManager d'abord
        prompt_manager = cls._create_component("prompt_managers", config["prompt_managers"])

        # 2. Passer le prompt_manager aux params du LLM avant création
        llm_config = config["llm"].copy()
        llm_config["params"] = config["llm"]["params"].copy()

        llm_config["params"]["prompt_manager"] = prompt_manager
        llm_config["params"]["provider"] = llm_config["name"]  # ex: 'ollama'

        llm = cls._create_component("llms", llm_config)
        # Chunker optionnel (si absent, la route ingest utilisera ConfigurableChunker par défaut)
        chunker = None
        if "chunker" in config:
            chunker = cls._create_component("chunkers", config["chunker"])

        # Création des composants optionnels
        query_rewriter = None
        if "query_rewriter" in config:
            # Passer le LLM aux params du query_rewriter
            query_rewriter_config = config["query_rewriter"].copy()
            query_rewriter_config["params"] = config["query_rewriter"]["params"].copy()

            query_rewriter_config["params"]["llm"] = llm
            query_rewriter = cls._create_component("query_rewriters", query_rewriter_config)
        reranker = None
        if "reranker" in config:
            reranker = cls._create_component("rerankers", config["reranker"])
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

    @classmethod
    def _create_component(cls, component_type: str, component_config: dict[str, Any]):
        """
        Crée un composant à partir de sa configuration

        Args:
            component_type: Type de composant
            component_config: Configuration du composant

        Returns:
            Instance du composant
        """

        name = component_config["name"]
        params = component_config.get("params", {}).copy()  # Copier pour ne pas modifier l'original

        if name not in cls._registry[component_type]:
            available = ", ".join(cls._registry[component_type].keys())
            raise ValueError(
                f"Composant non enregistré: {component_type}/{name}. Disponibles: {available}"
            )

        component_class = cls._registry[component_type][name]
        logger.debug(f"Création du composant: {component_type}/{name}")

        try:
            # Gérer les rerankers spécialement pour convertir top_n en RerankerConfig
            if component_type == "rerankers":
                top_n = params.pop("top_n", None)
                if top_n is not None:
                    params["config"] = RerankerConfig(top_k=top_n)

            return component_class(**params)
        except Exception as e:
            logger.error(f"Erreur lors de la création de {component_type}/{name}: {e}")
            raise

    @classmethod
    def list_components(cls, component_type: str | None = None) -> dict[str, list]:
        """
        Liste les composants enregistrés

        Args:
            component_type: Type spécifique ou None pour tous

        Returns:
            Dictionnaire des composants disponibles
        """
        if component_type:
            if component_type not in cls._registry:
                raise ValueError(f"Type inconnu: {component_type}")
            return {component_type: list(cls._registry[component_type].keys())}

        return {k: list(v.keys()) for k, v in cls._registry.items()}
