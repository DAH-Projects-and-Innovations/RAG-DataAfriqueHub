import logging
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_COMPONENT_TYPES: tuple[str, ...] = (
    "embedders",
    "vector_stores",
    "retrievers",
    "rerankers",
    "query_rewriters",
    "llms",
    "loaders",
    "chunkers",
    "prompt_managers",
)


class ComponentRegistry:
    """
    Registre instance-based des composants RAG.

    Remplace l'état mutable de classe sur RAGPipelineFactory afin de permettre
    l'injection de dépendances explicite et l'isolation complète entre instances
    (notamment dans les tests unitaires).
    """

    def __init__(self, component_types: tuple[str, ...] = DEFAULT_COMPONENT_TYPES) -> None:
        self._components: dict[str, dict[str, Any]] = {
            comp_type: {} for comp_type in component_types
        }

    def register(self, component_type: str, name: str, component_class: Any) -> None:
        """
        Enregistre une implémentation de composant.

        Args:
            component_type: Catégorie de composant (embedders, vector_stores, etc.)
            name: Nom de l'implémentation tel qu'utilisé dans les configs YAML
            component_class: Classe ou callable factory à enregistrer
        """
        if component_type not in self._components:
            raise ValueError(f"Type de composant inconnu: {component_type}")

        self._components[component_type][name] = component_class
        logger.info("Composant enregistré: %s/%s", component_type, name)

    def get(self, component_type: str, name: str) -> Any:
        """
        Récupère la classe/factory enregistrée pour un composant donné.

        Raises:
            ValueError: Si la catégorie ou le nom du composant est inconnu.
        """
        if component_type not in self._components:
            raise ValueError(f"Type de composant inconnu: {component_type}")

        if name not in self._components[component_type]:
            available = ", ".join(self._components[component_type].keys())
            raise ValueError(
                f"Composant non enregistré: {component_type}/{name}. Disponibles: {available}"
            )

        return self._components[component_type][name]

    def list_components(self, component_type: str | None = None) -> dict[str, list[str]]:
        """
        Liste les composants enregistrés.

        Args:
            component_type: Type spécifique ou None pour tous les types.

        Returns:
            Dictionnaire {type: [noms enregistrés]}
        """
        if component_type:
            if component_type not in self._components:
                raise ValueError(f"Type inconnu: {component_type}")
            return {component_type: list(self._components[component_type].keys())}

        return {k: list(v.keys()) for k, v in self._components.items()}

    def copy(self) -> "ComponentRegistry":
        """Retourne une copie indépendante de ce registre."""
        cloned = ComponentRegistry(component_types=tuple(self._components.keys()))
        for comp_type, entries in self._components.items():
            cloned._components[comp_type] = dict(entries)
        return cloned

    def clear(self) -> None:
        """Vide tous les composants enregistrés dans cette instance."""
        for entries in self._components.values():
            entries.clear()
