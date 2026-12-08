"""
GLiNER zero-shot NER baseline.
Zaratiana et al., "GLiNER: Generalist Model for Named Entity Recognition
using Bidirectional Transformer", NAACL 2024.

Runs GLiNER on the same documents and with the same entity type labels
as the SemantiGraph system, enabling a direct fair comparison.
"""

import logging
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

# SciERC entity type labels used in the prompt (same as SemantiGraph)
SCIERC_ENTITY_TYPES = [
    "task",
    "method",
    "metric",
    "material",
    "other scientific term",
    "generic term",
]

# DocRED entity type labels
DOCRED_ENTITY_TYPES = [
    "person",
    "organization",
    "location",
    "time",
    "number",
    "miscellaneous",
]


class GLiNERBaseline:
    """
    GLiNER zero-shot NER baseline.
    Uses the same entity type labels as SemantiGraph for a fair comparison.
    """

    MODEL_ID = "urchade/gliner_large-v2.1"          # ~440 MB, best quality
    MODEL_ID_SMALL = "urchade/gliner_small-v2.1"    # ~77 MB, faster fallback

    def __init__(self, dataset: str = "scierc", use_small: bool = False, threshold: float = 0.4):
        self.dataset = dataset
        self.threshold = threshold
        self.model_id = self.MODEL_ID_SMALL if use_small else self.MODEL_ID
        self._model = None

        if dataset == "scierc":
            self.entity_types = SCIERC_ENTITY_TYPES
        elif dataset == "docred":
            self.entity_types = DOCRED_ENTITY_TYPES
        else:
            self.entity_types = SCIERC_ENTITY_TYPES

    def _load_model(self):
        if self._model is None:
            from gliner import GLiNER
            logger.info(f"Loading GLiNER model: {self.model_id}")
            self._model = GLiNER.from_pretrained(self.model_id)
            logger.info("GLiNER model loaded.")
        return self._model

    def extract_entities(self, text: str) -> List[Tuple[str, str]]:
        """
        Extract entities from text.
        Returns: list of (entity_name, entity_type) tuples.
        """
        model = self._load_model()

        # GLiNER works best with chunked text (max ~512 tokens)
        # For longer docs, chunk and deduplicate
        max_chars = 1800  # ~450 tokens at avg 4 chars/token — safe for DeBERTa
        if len(text) > max_chars:
            chunks = self._chunk_text(text, max_chars, overlap=200)
        else:
            chunks = [text]

        seen = set()
        results = []
        for chunk in chunks:
            entities = model.predict_entities(chunk, self.entity_types,
                                              threshold=self.threshold)
            for e in entities:
                name = e["text"].strip()
                etype = e["label"]
                key = name.lower()
                if key not in seen and len(name) > 1:
                    seen.add(key)
                    results.append((name, etype))
        return results

    def _chunk_text(self, text: str, max_chars: int, overlap: int) -> List[str]:
        """Split text into overlapping chunks."""
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            # Try to break at sentence boundary
            if end < len(text):
                last_period = text.rfind(". ", start, end)
                if last_period > start + max_chars // 2:
                    end = last_period + 1
            chunks.append(text[start:end])
            if end >= len(text):
                break
            start = end - overlap
        return chunks
