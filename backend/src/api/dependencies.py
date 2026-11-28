import functools
import os
import secrets
import threading

from dotenv import load_dotenv
from fastapi import Header, HTTPException

from src.core.factory import RAGPipelineFactory
from src.implementations import register_all_components

# Charger le .env le plus tôt possible, avant toute lecture d'os.getenv()
load_dotenv()

_pipeline_lock = threading.Lock()


def verify_api_key(x_api_key: str = Header(default=None)) -> None:
    """
    Vérifie la clé API si la variable d'environnement API_KEY est définie.
    Si API_KEY n'est pas définie, l'authentification est désactivée (mode local).

    La comparaison utilise secrets.compare_digest() (temps constant) pour
    éviter les timing attacks — une comparaison naïve avec != révèle combien
    de caractères de la clé sont corrects via le temps de réponse.

    Header requis quand API_KEY est défini :
        X-API-Key: <votre_clé>
    """
    expected = os.getenv("API_KEY")
    if expected and not secrets.compare_digest(x_api_key or "", expected):
        raise HTTPException(
            status_code=401,
            detail="Clé API manquante ou invalide. Fournissez le header X-API-Key.",
        )


@functools.lru_cache(maxsize=1)
def _build_pipeline():
    register_all_components()

    # Choisir la configuration via la variable d'environnement RAG_CONFIG.
    # Valeurs acceptées : "free" | "hybrid" | "premium"
    config_name = os.getenv("RAG_CONFIG", "hybrid").strip().lower()
    config_path = f"configs/{config_name}.yaml"

    config = RAGPipelineFactory.load_config(config_path)
    return RAGPipelineFactory.create_from_config(config)


def get_pipeline():
    """
    Retourne le pipeline RAG mis en cache de manière thread-safe.

    Protège le cold start par un verrou (threading.Lock) afin d'éviter que
    plusieurs requêtes concurrentes n'initialisent simultanément le pipeline
    (et notamment chromadb.PersistentClient sur le même répertoire).
    """
    with _pipeline_lock:
        return _build_pipeline()


# Conserver la compatibilité avec l'interface lru_cache (ex: tests)
get_pipeline.cache_clear = _build_pipeline.cache_clear
get_pipeline.cache_info = _build_pipeline.cache_info
