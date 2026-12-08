"""
spaCy NER + dependency-based relation extraction baseline.
"""

import logging
from typing import List, Tuple

logger = logging.getLogger(__name__)


class SpaCyBaseline:
    """spaCy-based entity and relation extraction."""

    def __init__(self, model_name: str = "en_core_web_sm"):
        self.model_name = model_name
        self._nlp = None

    def _load(self):
        if self._nlp is not None:
            return
        import spacy
        try:
            self._nlp = spacy.load(self.model_name)
        except OSError:
            logger.info(f"Downloading spaCy model: {self.model_name}")
            from spacy.cli import download
            download(self.model_name)
            self._nlp = spacy.load(self.model_name)

    def extract_entities(self, text: str) -> List[Tuple[str, str]]:
        """Extract named entities. Returns [(entity_text, entity_type)]."""
        self._load()
        doc = self._nlp(text[:100000])  # spaCy limit
        entities = []
        seen = set()
        for ent in doc.ents:
            key = ent.text.lower().strip()
            if key and key not in seen and len(key) > 1:
                entities.append((ent.text.strip(), ent.label_))
                seen.add(key)
        return entities

    def extract_relations(self, text: str) -> List[Tuple[str, str, str]]:
        """
        Extract relations via dependency parsing.
        Finds (subject, verb, object) patterns where subject/object are entities.
        Returns: [(subject, relation, object)]
        """
        self._load()
        doc = self._nlp(text[:100000])

        # Build entity span lookup
        entity_spans = {}
        for ent in doc.ents:
            for token in ent:
                entity_spans[token.i] = ent.text.strip()

        triples = []
        seen = set()

        for token in doc:
            if token.dep_ == "ROOT" and token.pos_ == "VERB":
                # Find subject
                subjects = [child for child in token.children
                            if child.dep_ in ("nsubj", "nsubjpass")]
                # Find objects
                objects = [child for child in token.children
                           if child.dep_ in ("dobj", "pobj", "attr")]

                for subj in subjects:
                    subj_text = entity_spans.get(subj.i, subj.text)
                    for obj in objects:
                        obj_text = entity_spans.get(obj.i, obj.text)
                        key = (subj_text.lower(), token.lemma_.lower(), obj_text.lower())
                        if key not in seen and subj_text != obj_text:
                            triples.append((subj_text, token.lemma_, obj_text))
                            seen.add(key)

        return triples

    def extract_all(self, text: str) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str, str]]]:
        """Extract both entities and relations."""
        entities = self.extract_entities(text)
        relations = self.extract_relations(text)
        return entities, relations
