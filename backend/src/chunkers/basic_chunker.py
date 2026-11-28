"""
ConfigurableChunker — fenêtre glissante avec alignement sur les frontières de mots/phrases.

Paramètres YAML :
    chunk_size      : taille cible d'un chunk en caractères (défaut : 500)
    chunk_overlap   : chevauchement entre chunks consécutifs (défaut : 50)
    boundary_aware  : si True (défaut), recule la coupure jusqu'à la frontière
                      de phrase (. ! ? \\n) ou de mot (espace) la plus proche ;
                      si False, coupe exactement à chunk_size (comportement legacy).

Fixes :
    #10 — validation dès __init__ pour détecter une mauvaise config YAML
    #33 — boundary_aware=True évite de couper un mot ou une phrase en plein milieu
"""

from src.core.interfaces import IChunker
from src.core.models import Chunk, Document

# Nombre maximal de caractères remontés en arrière pour chercher une frontière.
# Doit être strictement inférieur à (chunk_size - chunk_overlap) pour garantir
# qu'aucun contenu n'est sauté entre deux chunks consécutifs.
# Avec les defaults (size=500, overlap=50 → avancement=450), 30 chars est sûr.
_MAX_LOOKBACK = 30


def _validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    """Vérifie que les paramètres de chunking sont cohérents.

    Raises:
        ValueError: Si chunk_overlap >= chunk_size, ce qui provoquerait
                    une boucle infinie dans le sliding-window chunker (fix #10).
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size doit être strictement positif, reçu : {chunk_size}")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap doit être >= 0, reçu : {chunk_overlap}")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) doit être strictement inférieur à "
            f"chunk_size ({chunk_size}). Sinon le curseur de départ n'avance plus "
            "et la boucle devient infinie."
        )


def _snap_to_boundary(text: str, pos: int) -> int:
    """Recule depuis *pos* vers la frontière de phrase ou de mot la plus proche.

    Algorithme (fix #33) :
    1. Si pos dépasse la fin du texte, retourne len(text).
    2. Si text[pos] est déjà un séparateur (espace, ponctuation de fin de phrase),
       retourne pos immédiatement — aucun recul nécessaire.
    3. Cherche d'abord une frontière de phrase (.  !  ?  \\n) dans la fenêtre
       [pos - _MAX_LOOKBACK, pos).  Retourne l'indice juste après le caractère
       trouvé (pour inclure la ponctuation dans le chunk).
    4. Si aucune, cherche un espace (frontière de mot) dans la même fenêtre.
    5. Sinon retourne pos tel quel (fallback : même comportement que legacy).

    Args:
        text: Texte complet.
        pos:  Position de coupure souhaitée (exclusive).

    Returns:
        Position de coupure ajustée (exclusive).
    """
    if pos >= len(text):
        return len(text)

    # Pas besoin de reculer si on est déjà sur un séparateur
    if text[pos] in " .!?\n" or pos == 0:
        return pos

    # Fenêtre de recherche arrière (limitée pour éviter de sauter dans une phrase précédente)
    low = max(pos - _MAX_LOOKBACK, 0)

    # Passe 1 : frontière de phrase (retourne juste APRÈS le caractère de ponctuation)
    for i in range(pos - 1, low - 1, -1):
        if text[i] in ".!?\n":
            return i + 1  # inclut le caractère de ponctuation dans le chunk

    # Passe 2 : frontière de mot — espace (retourne juste APRÈS l'espace)
    for i in range(pos - 1, low - 1, -1):
        if text[i].isspace():
            return i + 1  # inclut l'espace dans le chunk courant

    # Passe 3 : fallback — position exacte
    return pos


class ConfigurableChunker(IChunker):
    """Chunker à fenêtre glissante avec alignement optionnel sur les frontières
    de mots et de phrases (fix #33).

    Params YAML :
        chunk_size     : taille cible en caractères (défaut : 500)
        chunk_overlap  : chevauchement en caractères  (défaut : 50)
        boundary_aware : alignement sur frontières    (défaut : True)
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        boundary_aware: bool = True,
        **kwargs,
    ):
        # fix #10 : validation dès la construction pour détecter une mauvaise config YAML
        _validate_chunk_params(chunk_size, chunk_overlap)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.boundary_aware = boundary_aware

    def chunk(self, documents: list[Document], **kwargs) -> list[Chunk]:
        size = kwargs.get("chunk_size", self.chunk_size)
        overlap = kwargs.get("chunk_overlap", self.chunk_overlap)
        boundary_aware = kwargs.get("boundary_aware", self.boundary_aware)

        # fix #10 : on revalide ici car chunk() peut recevoir des kwargs qui
        # contournent la validation faite dans __init__.
        _validate_chunk_params(size, overlap)

        all_chunks = []

        for doc in documents:
            text = doc.content
            start = 0

            while start < len(text):
                # Calcul de la position de fin brute
                raw_end = start + size

                if boundary_aware:
                    # fix #33 : aligner la coupure sur une frontière naturelle
                    end = _snap_to_boundary(text, raw_end)
                    # Garantie d'avancement : end doit toujours dépasser start
                    if end <= start:
                        end = raw_end
                else:
                    end = raw_end

                chunk_text = text[start:end]

                # Pour créer le chunk en liant le doc_id du parent
                new_chunk = Chunk(
                    content=chunk_text,
                    doc_id=doc.doc_id,
                    metadata={
                        **doc.metadata,
                        "chunk_size": len(chunk_text),
                        "boundary_aware": boundary_aware,
                    },
                )
                all_chunks.append(new_chunk)

                # Calcul du prochain départ avec overlap.
                # On se base sur `end` (position effective après snap) et non sur
                # `start + size` pour éviter de sauter du contenu entre la position
                # snappée et la position brute (fix #33 — data-loss après snap).
                next_start = end - overlap
                # Garantie d'avancement absolu : next_start doit dépasser start
                # pour éviter une boucle infinie sur les très courts textes.
                if next_start <= start:
                    next_start = start + max(1, size - overlap)
                start = next_start

        return all_chunks
