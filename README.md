# RAG-DataAfriqueHub

Moteur RAG (Retrieval-Augmented Generation) modulaire et configurable. Le projet fournit un backend FastAPI et une interface React pour interroger des documents en langage naturel. Trois modes de déploiement sont disponibles : `free` (embedding local + Gemini Flash gratuit), `hybrid` (embedding local + Mistral AI + Cohere, mode par défaut) et `premium` (tout cloud OpenAI + Pinecone + Cohere).

---

## Table des matières

1. [Architecture](#architecture)
2. [Prérequis](#prérequis)
3. [Installation locale (développement)](#installation-locale-développement)
4. [Lancement avec Docker](#lancement-avec-docker)
   - [Mode free](#mode-free)
   - [Mode hybrid](#mode-hybrid)
   - [Mode premium](#mode-premium)
5. [Comparaison des modes](#comparaison-des-modes)
6. [Structure du projet](#structure-du-projet)
7. [API REST](#api-rest)
8. [Configuration YAML](#configuration-yaml)
9. [Ajouter un composant personnalisé](#ajouter-un-composant-personnalisé)
10. [Tests et qualité de code](#tests-et-qualité-de-code)
11. [Variables d'environnement](#variables-denvironnement)

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Frontend (React)                      │
│   Upload PDF/TXT/MD  ──►  POST /ingest                       │
│   Supprimer un doc   ──►  DELETE /ingest/{filename}          │
│   Poser une question ──►  POST /query  ◄── chat_history      │
│   Modèles disponibles ─►  GET  /models                       │
│   Santé du service   ──►  GET  /health                       │
└────────────────────────────┬────────────────────────────────┘
                             │ HTTP
┌────────────────────────────▼────────────────────────────────┐
│                       Backend (FastAPI)                      │
│                                                              │
│   POST /ingest                                               │
│     └─ UnifiedDocumentLoader ──► Chunker ──► Embedder        │
│                                          └──► VectorStore    │
│                                                              │
│   POST /query                                                │
│     └─ [QueryRewriter] ──► Embedder(query) ──► Retriever     │
│               └──► [Reranker] ──► LLM.generate_with_context()│
│                                           └──► RAGResponse   │
└─────────────────────────────────────────────────────────────┘
```

### Composants abstraits (8 interfaces)

| Interface | Rôle |
|-----------|------|
| `IDocumentLoader` | Charge des fichiers (PDF, TXT, MD) |
| `IChunker` | Découpe les documents en chunks |
| `IEmbedder` | Génère des vecteurs d'embedding |
| `IVectorStore` | Stocke et recherche les vecteurs |
| `IRetriever` | Interroge le vector store |
| `IReranker` | Trie les résultats par pertinence |
| `IQueryRewriter` | Reformule la requête utilisateur |
| `ILLM` | Génère la réponse finale |

Chaque interface est interchangeable via configuration YAML, sans modifier le code du pipeline.

---

## Prérequis

| Outil | Version minimale |
|-------|-----------------|
| Python | 3.12 |
| [uv](https://docs.astral.sh/uv/) | 0.4+ |
| Node.js | 20+ |
| Docker + Docker Compose | 24+ / 2.20+ |

---

## Installation locale (développement)

### 1. Cloner le dépôt

```bash
git clone https://github.com/DAH-Projects-and-Innovations/RAG-DataAfriqueHub.git
cd RAG-DataAfriqueHub
```

### 2. Configurer les variables d'environnement

```bash
cp .env.example .env
# Éditer .env avec vos clés API selon le mode choisi
```

### 3. Lancer le backend

```bash
cd backend
uv sync          # installe les dépendances
uv run uvicorn src.api.main:app --reload --port 8000
```

L'API est disponible sur `http://localhost:8000`.
La documentation interactive Swagger est sur `http://localhost:8000/docs`.

### 4. Lancer le frontend

```bash
cd frontend/rag-afrique-hub
npm install
npm run dev      # démarre sur http://localhost:5173
```

> **Note :** Le frontend lit `VITE_API_URL` (par défaut `http://localhost:8000`). Pour changer la cible backend, modifiez `.env` avant `npm run dev`.

---

## Lancement avec Docker

Docker Compose orchestre les deux services. Le frontend est servi par Nginx sur le port `5173` et le backend sur le port `8000`.

```bash
# Copier et remplir le .env
cp .env.example .env
```

### Mode free

**Coût :** 0 € — embedding local (SentenceTransformers `BAAI/bge-large-en-v1.5`), vector DB locale (ChromaDB), chunking par fenêtre glissante boundary-aware (`overlap_chunker`), reranker local Cross-Encoder (`ms-marco-MiniLM-L-6-v2`), LLM Gemini Flash via Google AI Studio (tier gratuit, sans carte bancaire).

**Clé requise :** `GOOGLE_API_KEY`

```bash
# .env
RAG_CONFIG=free
GOOGLE_API_KEY=AIza...

# Lancer
docker compose up --build
```

> Des alternatives commentées sont prêtes dans `backend/configs/free.yaml` : **Ollama** (100 % local sans clé API), **Cerebras** (`CEREBRAS_API_KEY`) et **HuggingFace Inference API** (`HF_TOKEN`).
> Le premier démarrage télécharge les modèles locaux d'embedding et de reranking. Les démarrages suivants sont rapides grâce au volume `rag_data`.

### Mode hybrid *(défaut)*

**Coût :** ~5–30 $/mois — embedding local (`BAAI/bge-large-en-v1.5`), vector DB locale (ChromaDB), chunking sémantique (`semantic_chunker`), LLM Mistral AI (`mistral-small-latest` / `mistral-large-latest`), reranking Cohere.

**Clés requises :** `MISTRAL_API_KEY`, `COHERE_API_KEY`

```bash
# .env
RAG_CONFIG=hybrid
MISTRAL_API_KEY=...
COHERE_API_KEY=...

# Lancer
docker compose up --build
```

Obtenez une clé Mistral AI sur [console.mistral.ai](https://console.mistral.ai) et une clé Cohere sur [cohere.com](https://cohere.com). Une configuration alternative avec **Gemini** (`GOOGLE_API_KEY`) est également commentée dans `backend/configs/hybrid.yaml`.

### Mode premium

**Coût :** ~50–500 $/mois — embedding OpenAI (`text-embedding-3-large`), vector DB Pinecone (managée), chunking sémantique (`semantic_chunker`), LLM GPT-4o (`gpt-4o`, `gpt-4-turbo`, `gpt-3.5-turbo`), reranking Cohere.

**Clés requises :** `OPENAI_API_KEY`, `COHERE_API_KEY`, `PINECONE_API_KEY`, `PINECONE_ENVIRONMENT`

```bash
# .env
RAG_CONFIG=premium
OPENAI_API_KEY=sk-...
COHERE_API_KEY=...
PINECONE_API_KEY=...
PINECONE_ENVIRONMENT=us-east-1-aws

# Lancer
docker compose up --build
```

> Pinecone : créez un compte sur [pinecone.io](https://www.pinecone.io). L'index `rag-documents` est créé automatiquement au premier démarrage si `create_index_if_missing: true` est activé dans `premium.yaml`.

### Accès après démarrage

Une fois `docker compose up` terminé (attendre que le backend soit healthy) :

| Service | URL |
|---------|-----|
| **Interface web** (chat + upload) | http://localhost:5173 |
| **API backend** | http://localhost:8000 |
| **Documentation Swagger** | http://localhost:8000/docs |
| **Health check** | http://localhost:8000/health |

> Le frontend peut mettre quelques secondes à s'afficher le temps que le backend passe à l'état `healthy`. Si le navigateur affiche une erreur 502, attendez 10 secondes et rechargez.

### Commandes utiles

```bash
# Voir les logs en temps réel
docker compose logs -f

# Vérifier l'état des containers
docker compose ps

# Arrêter sans supprimer les volumes (données conservées)
docker compose stop

# Arrêter et supprimer les données
docker compose down -v

# Rebuild uniquement le backend
docker compose up --build backend-rag
```

---

## Comparaison des modes

| Critère | free | hybrid *(défaut)* | premium |
|---------|------|-------------------|---------|
| **Coût mensuel** | 0 € | 5–30 $ | 50–500 $ |
| **Embedding** | SentenceTransformers (local) | SentenceTransformers (local) | OpenAI `text-embedding-3-large` |
| **Vector DB** | ChromaDB (locale) | ChromaDB (locale) | Pinecone (cloud) |
| **Chunker** | `overlap_chunker` | `semantic_chunker` | `semantic_chunker` |
| **LLM** | Gemini 3.8 Flash (ou Ollama / HF) | Mistral Small (ou Gemini) | GPT-4o |
| **Reranker** | Cross-Encoder (local) | Cohere (cloud) | Cohere (cloud) |
| **Qualité réponse** | ★★★☆☆ | ★★★★☆ | ★★★★★ |
| **Vitesse** | moyenne (CPU local) | rapide | très rapide |
| **Scalabilité** | locale | locale | élevée |
| **GPU requis** | non | non | non |
| **Idéal pour** | dev/tests | production légère | production intensive |

> **Vector store alternatif :** `FAISSVectorStore` (`name: "faiss"`) est également enregistré et sélectionnable dans n'importe quelle configuration YAML à la place de `chroma` ou `pinecone`.

---

## Structure du projet

```
RAG-DataAfriqueHub/
├── .github/workflows/ci.yml        # CI GitHub Actions (ruff, pytest, eslint, build)
├── .env.example                    # Template des variables d'environnement
├── .pre-commit-config.yaml         # Hooks pre-commit (ruff)
├── CONTRIBUTING.md                 # Guide de contribution
├── CODE_OF_CONDUCT.md
├── docker-compose.yml              # Orchestration Docker
├── README.md
│
├── backend/
│   ├── Dockerfile
│   ├── pyproject.toml              # Dépendances Python (uv) et configuration ruff
│   ├── configs/
│   │   ├── free.yaml               # Config mode free
│   │   ├── hybrid.yaml             # Config mode hybrid (défaut)
│   │   ├── premium.yaml            # Config mode premium
│   │   ├── rag/                    # Exemples de configs RAG (simple, citations, secure)
│   │   └── retrieval/              # Exemples de configs retrieval (dense, bm25, hybrid)
│   └── src/
│       ├── api/
│       │   ├── main.py             # Application FastAPI, CORS, limite upload 50 MB, GET /health
│       │   ├── dependencies.py     # get_pipeline() (lru_cache), verify_api_key()
│       │   ├── schemas/
│       │   │   └── request.py      # Modèles Pydantic (QueryRequest, IngestRequest)
│       │   └── routes/
│       │       ├── query.py        # POST /query
│       │       ├── ingest.py       # POST /ingest, DELETE /ingest/{file_name}
│       │       └── models.py       # GET /models
│       ├── core/
│       │   ├── interfaces.py       # 8 interfaces abstraites
│       │   ├── models.py           # Document, Chunk, Query, RAGResponse
│       │   ├── orchestrator.py     # RAGPipeline (ingest, query, dedup, rerank, delete)
│       │   ├── factory.py          # RAGPipelineFactory (chargement YAML + injection)
│       │   └── config_schema.py    # Validation Pydantic des YAML au démarrage
│       ├── implementations/
│       │   ├── __init__.py         # register_all_components() — registre des composants
│       │   └── llm_query_rewriter.py  # LLMQueryRewriter
│       ├── embedders/
│       │   ├── dummy_embedder.py   # LocalSentenceEmbedder (SentenceTransformers)
│       │   └── openai_embedder.py  # OpenAIEmbedder (text-embedding-3-large)
│       ├── vectorstores/
│       │   ├── chroma_store.py     # ChromaVectorStore (name: "chroma")
│       │   ├── simple_store.py     # FAISSVectorStore persistant via IndexIDMap (name: "faiss")
│       │   └── pinecone_store.py   # PineconeVectorStore (name: "pinecone")
│       ├── loaders/
│       │   └── text_loader.py      # UnifiedDocumentLoader (PDF, TXT, MD)
│       ├── chunkers/
│       │   ├── basic_chunker.py    # ConfigurableChunker (sliding window boundary-aware, fix #33)
│       │   └── semantic_chunker.py # SemanticChunker (cosine breakpoints)
│       ├── retrieval/
│       │   ├── retrieval_strategy.py  # RetrievalStrategy (dense, bm25, hybrid)
│       │   ├── dense_retriever.py     # DenseRetriever
│       │   ├── bm25_retriever.py      # BM25Retriever
│       │   ├── hybrid_retriever.py    # HybridRetriever
│       │   └── reranker.py            # CohereReranker, CrossEncoderReranker, NoOpReranker
│       ├── llm/
│       │   ├── base_llm.py         # Implémentations LLM (Mistral, HF, OpenAI, Gemini, Ollama)
│       │   ├── llm_adapter.py      # LLMAdapter (ILLM → génération RAG)
│       │   ├── llm_factory.py      # LLMAdapterFactory
│       │   └── prompt_manager.py   # Gestionnaire de templates de prompts
│       └── tests/
│           ├── test_integration_api.py       # 17 tests API (routes, auth, erreurs)
│           ├── test_integration_pipeline.py  # 14 tests pipeline (ingest, query, dedup, delete)
│           └── test_config_validation.py     # 41 tests config, enregistrement composants, stores, chunkers (boundary-aware)
│
└── frontend/
    └── rag-afrique-hub/
        ├── Dockerfile
        ├── package.json
        └── src/
            ├── App.jsx             # Interface principale (chat, streaming, upload, sources)
            └── services/
                └── api.js          # Client HTTP (query, ingest, delete, models)
```

---

## API REST

L'API complète est documentée sur `http://localhost:8000/docs` (Swagger UI).

### `POST /query`

Pose une question au pipeline RAG.

**Corps de la requête :**
```json
{
  "question": "Quels sont les indicateurs économiques du Sénégal en 2023 ?",
  "chat_history": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "top_k": 5,
  "rerank_top_k": 5,
  "llm_params": {
    "model": "mistral-small-latest",
    "temperature": 0.7
  }
}
```

**Réponse :**
```json
{
  "query": "Quels sont les indicateurs économiques du Sénégal en 2023 ?",
  "answer": "Selon les documents, le PIB du Sénégal...",
  "sources": [
    {
      "content": "...",
      "metadata": {
        "filename": "rapport_2023.pdf",
        "source": "/app/data/rapport_2023.pdf",
        "page": 12,
        "score": 0.87
      }
    }
  ],
  "metadata": {
    "original_query": "Quels sont les indicateurs économiques du Sénégal en 2023 ?",
    "top_k": 5,
    "steps": [
      {"step": "retrieval", "num_docs": 5},
      {"step": "reranking", "num_docs": 5},
      {"step": "generation", "answer_length": 412}
    ]
  }
}
```

---

### `POST /ingest`

Indexe un ou plusieurs fichiers dans le vector store (taille maximale : **50 MB** par fichier / requête).

**Form-data :**
- `files` : un ou plusieurs fichiers (`.pdf`, `.txt`, `.md`)

**Réponse (`200 OK`) :**
```json
{
  "status": "success",
  "documents_processed": 2,
  "chunks_ingested_total": 59,
  "files": ["rapport.pdf", "notes.md"]
}
```

---

### `DELETE /ingest/{file_name}`

Supprime tous les chunks d'un document du vector store.

**Exemple :** `DELETE /ingest/rapport.pdf`

**Réponse (`200 OK`) :**
```json
{
  "status": "success",
  "message": "Document rapport.pdf supprimé."
}
```

Retourne `404 Not Found` si le document n'est pas trouvé dans l'index.

---

### `GET /health`

Vérifie l'état du backend, le mode de configuration actif et les composants chargés dans le pipeline.

**Réponse (`200 OK`) :**
```json
{
  "status": "up",
  "config": "hybrid",
  "stats": {
    "embedder": {"type": "LocalSentenceEmbedder", "dimension": 1024},
    "vector_store": {"type": "ChromaVectorStore"},
    "retriever": {"type": "RetrievalStrategy"},
    "llm": {"type": "LLMAdapter"},
    "optional_components": {
      "query_rewriter": null,
      "reranker": "CohereReranker"
    },
    "config": { ... }
  }
}
```

---

### `GET /models`

Retourne la liste des modèles LLM disponibles déclarés dans le fichier YAML actif.

**Réponse (mode `hybrid` par défaut) :**
```json
[
  {"id": "mistral-small-latest", "label": "Mistral Small (Mistral AI)", "provider": "mistral", "default": true},
  {"id": "mistral-large-latest", "label": "Mistral Large (Mistral AI)", "provider": "mistral", "default": false}
]
```

---

### Authentification (optionnelle)

Si `API_KEY` est définie dans `.env`, toutes les routes requièrent le header :

```
X-API-Key: <votre_clé>
```

La vérification est effectuée en temps constant (`secrets.compare_digest`) pour prévenir les timing attacks. Sans ce header (ou avec une clé incorrecte), l'API retourne `401 Unauthorized`.

Pour désactiver l'auth en développement local, laisser `API_KEY=` vide dans `.env`.

> **Sécurité :** `API_KEY` est un secret backend uniquement — ne jamais le définir en tant que variable `VITE_*` côté frontend.

---

## Configuration YAML

Chaque mode est décrit par un fichier YAML dans `backend/configs/`. Le mode actif est sélectionné via la variable d'environnement `RAG_CONFIG` (`free`, `hybrid` par défaut, ou `premium`).

La configuration est validée au démarrage via Pydantic — toute erreur de clé ou de type produit un message d'erreur clair avant de lancer le serveur.

### Structure générale

```yaml
embedder:
  name: "sentence_transformers"   # "sentence_transformers" | "openai"
  params:
    model_name: "BAAI/bge-large-en-v1.5"

vector_store:
  name: "chroma"                  # "chroma" | "faiss" | "pinecone"
  params:
    collection_name: "documents"
    persist_directory: "./data/chroma_db"

chunker:                          # Optionnel (défaut: overlap_chunker)
  name: "overlap_chunker"         # "overlap_chunker" | "semantic_chunker"
  params:
    chunk_size: 500               # Taille cible d'un chunk en caractères
    chunk_overlap: 50             # Chevauchement entre chunks consécutifs
    boundary_aware: true          # true (défaut) : coupe à la frontière de mot/phrase
                                  # false : coupe exactement à chunk_size (legacy)

retriever:
  name: "vector_retriever"
  params:
    search_type: "similarity"
    top_k: 20

reranker:                         # Optionnel
  name: "cohere"                  # "cohere" | "cross_encoder" | "noop"
  params:
    api_key: "${COHERE_API_KEY}"  # Substitution automatique de l'env var
    top_n: 5

prompt_managers:
  name: "default"
  params: {}

llm:
  name: "mistral"                 # "mistral" | "gemini" | "openai" | "huggingface" | "ollama"
  params:
    api_key: "${MISTRAL_API_KEY}"
    model: "mistral-small-latest"

models:                           # Liste exposée via GET /models
  - id: "mistral-small-latest"
    label: "Mistral Small (Mistral AI)"
    provider: "mistral"
    default: true

pipeline_config:
  name: "my_pipeline"
  default_top_k: 10
  default_rerank_top_k: 5
  enable_caching: true
  log_level: "INFO"
```

#### Exemple avec `FAISSVectorStore`

Pour utiliser FAISS localement avec persistance sur disque (`IndexIDMap` + `pickle`) :

```yaml
vector_store:
  name: "faiss"
  params:
    dimension: 1024               # Doit correspondre à l'embedder (ex: 1024 pour BGE-large)
    persist_directory: "./data/faiss_db"
    collection_name: "documents"
    distance_metric: "cosine"     # "cosine" | "l2"
```

> Les valeurs `"${VAR_NAME}"` sont automatiquement remplacées par la valeur de la variable d'environnement correspondante au chargement du fichier.

---

## Ajouter un composant personnalisé

**Exemple : ajouter un embedder Cohere**

### 1. Implémenter l'interface

```python
# backend/src/embedders/cohere_embedder.py
import logging
import cohere
from src.core.interfaces import IEmbedder

logger = logging.getLogger(__name__)

class CohereEmbedder(IEmbedder):
    def __init__(self, api_key: str, model: str = "embed-multilingual-v3.0", **kwargs):
        self.client = cohere.Client(api_key)
        self.model = model

    def embed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
        response = self.client.embed(texts=texts, model=self.model, input_type="search_document")
        return response.embeddings

    def embed_query(self, query: str, **kwargs) -> list[float]:
        response = self.client.embed(texts=[query], model=self.model, input_type="search_query")
        return response.embeddings[0]

    def get_dimension(self) -> int:
        return 1024  # embed-multilingual-v3.0
```

### 2. Enregistrer le composant

```python
# backend/src/implementations/__init__.py
from src.embedders.cohere_embedder import CohereEmbedder

def register_all_components():
    # ...
    f.register_component("embedders", "cohere", CohereEmbedder)
```

### 3. Utiliser dans un YAML

```yaml
embedder:
  name: "cohere"
  params:
    api_key: "${COHERE_API_KEY}"
    model: "embed-multilingual-v3.0"
```

C'est tout — aucune modification du pipeline ou de l'API n'est nécessaire.

---

## Tests et qualité de code

Les tests se trouvent dans `backend/src/tests/`.

```bash
cd backend

# Lancer tous les tests
uv run pytest src/tests/ -v

# Lancer avec rapport de couverture
uv run pytest src/tests/ --cov=src --cov-report=term-missing

# Lancer uniquement les tests API
uv run pytest src/tests/test_integration_api.py -v

# Lancer uniquement les tests pipeline
uv run pytest src/tests/test_integration_pipeline.py -v

# Vérification lint & formatage (CI)
uv run ruff check .
uv run ruff format --check .
```

Côté frontend :

```bash
cd frontend/rag-afrique-hub
npm run lint
npm run build
```

| Fichier | Tests | Couverture |
|---------|-------|-----------|
| `test_integration_api.py` | 17 | Routes `/health`, `/models`, `/query`, `/ingest` (succès, erreurs, auth) |
| `test_integration_pipeline.py` | 14 | Ingest, query, déduplication, reranker, query rewriter, delete, stats |
| `test_config_validation.py` | 33 | Validation Pydantic, substitution env vars, `ChromaVectorStore`, `FAISSVectorStore`, `SemanticChunker` |

Les tests utilisent `dependency_overrides` pour mocker le pipeline FastAPI — aucune clé API réelle n'est nécessaire pour les exécuter.

---

## Variables d'environnement

Toutes les variables sont documentées dans [`.env.example`](.env.example).

| Variable | Mode | Requis | Description |
|----------|------|--------|-------------|
| `RAG_CONFIG` | tous | oui | Mode actif : `free`, `hybrid` *(défaut)*, `premium` |
| `GOOGLE_API_KEY` | free, hybrid (alt.) | oui (free) | Clé Google AI Studio (Gemini) |
| `HF_TOKEN` | free (alt.) | non | Token HuggingFace Inference API (alternative à Gemini) |
| `MISTRAL_API_KEY` | hybrid | oui (hybrid) | Clé Mistral AI (LLM par défaut du mode hybrid) |
| `COHERE_API_KEY` | hybrid, premium | oui | Clé Cohere (reranking) |
| `OPENAI_API_KEY` | premium | oui | Clé OpenAI (embedding + LLM) |
| `PINECONE_API_KEY` | premium | oui | Clé Pinecone |
| `PINECONE_ENVIRONMENT` | premium | oui | Région Pinecone (ex: `us-east-1-aws`) |
| `API_KEY` | tous | non | Clé d'auth backend pour l'API (header `X-API-Key`) |
| `CORS_ORIGINS` | tous | non | Origines CORS autorisées séparées par des virgules (défaut: `http://localhost,http://localhost:5173`) |
| `VITE_API_URL` | frontend | non | URL du backend vue par le navigateur (défaut: `http://localhost:8000`) |
