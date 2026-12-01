from __future__ import annotations

from pathlib import Path
import json
import os
from typing import Any

from .config import ROOT, ARTIFACTS_DIR

KNOWLEDGE_PATH = ROOT / "data" / "defect_knowledge_base.json"

_CLASS_ALIASES = {
    "dustparticle": "dust particle",
    "plasticparticle": "plastic particle",
    "waterbubble": "water bubble",
    "waterlayer": "water layer",
    "overfill": "overfill over-filled headspace",
    "underfill": "underfill under-filled low fill level",
}


def _expand_class_name(name: str) -> str:
    clean = str(name or "").strip().lower()
    alias = _CLASS_ALIASES.get(clean)
    return f"{clean} {alias}" if alias else clean


def load_knowledge_documents(
    path: Path = KNOWLEDGE_PATH
) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class DefectRetriever:
    def __init__(
        self,
        knowledge_path: Path = KNOWLEDGE_PATH,
        persist_dir: Path = ARTIFACTS_DIR / "chroma",
        prefer_chroma: bool = True
    ):
        self.documents = load_knowledge_documents(knowledge_path)
        self.persist_dir = Path(persist_dir)
        self.backend = "tfidf"
        self.backend_note = "Using local TF-IDF retrieval fallback."

        self.collection = None
        self.embedding_model = None
        self.vectorizer = None
        self.matrix = None

        if prefer_chroma:
            try:
                import chromadb
                from sentence_transformers import SentenceTransformer

                model_name = os.getenv(
                    "EMBEDDING_MODEL",
                    "sentence-transformers/all-MiniLM-L6-v2"
                )

                self.embedding_model = SentenceTransformer(model_name)
                self.persist_dir.mkdir(parents=True, exist_ok=True)

                client = chromadb.PersistentClient(
                    path=str(self.persist_dir)
                )

                self.collection = client.get_or_create_collection(
                    name="dairyfusion_defects",
                    metadata={"hnsw:space": "cosine"}
                )

                texts = [
                    self._document_text(doc)
                    for doc in self.documents
                ]

                embeddings = self.embedding_model.encode(
                    texts,
                    normalize_embeddings=True
                ).tolist()

                self.collection.upsert(
                    ids=[str(doc["id"]) for doc in self.documents],
                    documents=texts,
                    metadatas=[
                        {
                            "name": doc["name"],
                            "category": doc["category"]
                        }
                        for doc in self.documents
                    ],
                    embeddings=embeddings
                )

                self.backend = "chroma_sentence_transformers"
                self.backend_note = (
                    f"Semantic embeddings: {model_name}; "
                    "Chroma persistent vector store."
                )
                return

            except Exception as exc:
                self.backend_note = (
                    f"Chroma unavailable ({type(exc).__name__}); "
                    "using TF-IDF fallback."
                )

        self._build_tfidf()

    @staticmethod
    def _document_text(doc: dict[str, Any]) -> str:
        name = doc.get("name", "")
        return " ".join([
            _expand_class_name(name),
            doc.get("category", ""),
            doc.get("description", ""),
            doc.get("visual_cues", ""),
            doc.get("inspection_guidance", "")
        ])

    def _build_tfidf(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        texts = [
            self._document_text(doc)
            for doc in self.documents
        ]

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        self.matrix = self.vectorizer.fit_transform(texts)

    def retrieve(
        self,
        query: str,
        top_k: int = 4
    ) -> list[dict[str, Any]]:

        query = (query or "").strip()

        if not query:
            return []

        top_k = max(1, min(int(top_k), len(self.documents)))

        if (
            self.backend == "chroma_sentence_transformers"
            and self.collection is not None
        ):
            embedding = self.embedding_model.encode(
                [query],
                normalize_embeddings=True
            ).tolist()

            result = self.collection.query(
                query_embeddings=embedding,
                n_results=top_k,
                include=["metadatas", "distances"]
            )

            docs = {
                str(doc["id"]): doc
                for doc in self.documents
            }

            output = []

            for i, doc_id in enumerate(result["ids"][0]):
                item = docs.get(str(doc_id))

                if item:
                    row = dict(item)
                    row["retrieval_score"] = float(
                        1 - result["distances"][0][i]
                    )
                    output.append(row)

            return output

        from sklearn.metrics.pairwise import cosine_similarity

        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(
            query_vector,
            self.matrix
        ).ravel()

        indices = scores.argsort()[::-1][:top_k]

        return [
            dict(
                self.documents[i],
                retrieval_score=float(scores[i])
            )
            for i in indices
            if scores[i] > 0
        ]

    def retrieve_for_detections(
        self,
        detections: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant KB documents via semantic search for detected classes."""
        if not detections:
            return self.retrieve(query_from_detections(detections), top_k=top_k)

        unique_classes: list[str] = []
        for item in detections:
            name = str(item.get("class_name", "")).strip()
            if name and name not in unique_classes:
                unique_classes.append(name)

        defect_classes = [name for name in unique_classes if name.lower() != "cup"]
        ordered_classes = defect_classes + ([c for c in unique_classes if c.lower() == "cup"])

        selected: dict[str, dict[str, Any]] = {}
        for class_name in ordered_classes:
            hits = self.retrieve(_expand_class_name(class_name), top_k=2)
            for hit in hits:
                doc_id = str(hit.get("id", hit.get("name", "")))
                if doc_id not in selected:
                    selected[doc_id] = hit
                    break

        combined_hits = self.retrieve(query_from_detections(detections), top_k=top_k)
        for hit in combined_hits:
            if len(selected) >= top_k:
                break
            doc_id = str(hit.get("id", hit.get("name", "")))
            if doc_id not in selected:
                selected[doc_id] = hit

        return list(selected.values())[:top_k]


def query_from_detections(
    detections: list[dict[str, Any]]
) -> str:

    if not detections:
        return "yoghurt cup inspection no defect classes detected"

    counts: dict[str, int] = {}
    for item in detections:
        name = str(item.get("class_name", "unknown"))
        counts[name] = counts.get(name, 0) + 1

    defect_items = {k: v for k, v in counts.items() if k.lower() != "cup"}
    target_items = defect_items if defect_items else counts

    details = "; ".join(
        f"{_expand_class_name(name)}: {count}"
        for name, count in target_items.items()
    )

    return "Detected inspection classes: " + details
