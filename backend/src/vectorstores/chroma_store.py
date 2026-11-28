import logging
from typing import Any

import chromadb

from src.core.interfaces import IVectorStore
from src.core.models import Chunk, Document

logger = logging.getLogger(__name__)


class ChromaVectorStore(IVectorStore):
    def __init__(
        self,
        persist_directory: str = "./data/chroma_db",
        collection_name: str = "documents",
        distance_metric: str = "cosine",  # Chroma utilise 'cosine', 'l2' ou 'ip'
        **kwargs,
    ):
        # Initialisation du client persistant
        self.client = chromadb.PersistentClient(path=persist_directory)

        # Mappage de la métrique de distance (Chroma utilise "hnsw:space")
        # Les valeurs possibles sont "l2", "ip" ou "cosine"
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": distance_metric}
        )

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return

        # Chroma attend des listes séparées pour les IDs, embeddings, documents et métadonnées
        self.collection.add(
            ids=[getattr(c, "chunk_id", f"id_{i}_{hash(c.content)}") for i, c in enumerate(chunks)],
            embeddings=[c.embedding for c in chunks],
            metadatas=[c.metadata if hasattr(c, "metadata") else {} for c in chunks],
            documents=[c.content for c in chunks],
        )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[Document]:
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
        }
        # Chroma accepte nativement un dict de filtres via le paramètre `where`
        if filters:
            query_kwargs["where"] = filters

        results = self.collection.query(**query_kwargs)

        # Reconstruction des objets Document à partir des résultats
        docs: list[Document] = []
        if results.get("documents"):
            docs_list = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            # fix #9: lire les IDs stables de Chroma pour la déduplication
            ids = results.get("ids", [[]])[0]
            embeddings = (
                results.get("embeddings", [[]])[0]
                if results.get("embeddings")
                else [None] * len(docs_list)
            )
            distances = (
                results.get("distances", [[]])[0]
                if results.get("distances")
                else [None] * len(docs_list)
            )

            for i in range(len(docs_list)):
                meta = metadatas[i] if i < len(metadatas) else {}
                score: float | None = None
                # assigner le score depuis distances si disponible
                if distances and i < len(distances) and distances[i] is not None:
                    score = float(distances[i])
                    meta = {**meta, "score": score}

                # fix #9: passer l'ID stable du vector store pour que la
                # déduplication dans l'orchestrateur fonctionne correctement
                stable_id = ids[i] if i < len(ids) else None
                doc = Document(content=docs_list[i], metadata=meta, doc_id=stable_id, score=score)
                # si embedding fourni, on peut l'attacher comme attribut custom
                if embeddings and i < len(embeddings):
                    doc.embedding = embeddings[i]

                docs.append(doc)

        return docs

    def delete(self, where: dict[str, Any]) -> None:
        """
        Supprime les chunks dont les métadonnées correspondent aux filtres.

        Args:
            where: Filtres metadata ChromaDB (ex: {"filename": "rapport.pdf"})

        Raises:
            ValueError: Si aucun filtre n'est fourni (évite la suppression totale accidentelle)
        """
        if not where:
            raise ValueError(
                "Un filtre 'where' non vide est requis pour éviter la suppression totale."
            )
        try:
            self.collection.delete(where=where)
            logger.info(f"Chunks supprimés avec le filtre: {where}")
        except Exception as e:
            logger.error(f"Erreur lors de la suppression avec filtre {where}: {e}")
            raise

    def get_all_documents(self) -> list[Document]:
        """
        Retourne tous les documents de la collection Chroma.

        Utilisé pour alimenter le corpus BM25/Hybrid après ingestion.
        """
        # Note : les IDs sont toujours retournés par Chroma ; on n'a pas à
        # les inclure dans `include` (seuls documents/embeddings/metadatas/distances sont valides).
        result = self.collection.get(include=["documents", "metadatas"])
        docs: list[Document] = []
        for content, meta, stable_id in zip(
            result.get("documents") or [],
            result.get("metadatas") or [],
            result.get("ids") or [],
            strict=False,
        ):
            docs.append(Document(content=content, metadata=meta or {}, doc_id=stable_id))
        logger.debug("get_all_documents(): %d documents récupérés depuis Chroma", len(docs))
        return docs

    def delete_collection(self, collection_name: str) -> None:
        try:
            self.client.delete_collection(name=collection_name)
        except Exception as e:
            logger.error(f"Erreur lors de la suppression de la collection : {e}")

    def get_collection_stats(self, collection_name: str) -> dict[str, Any]:
        return {"total_vectors": self.collection.count()}
