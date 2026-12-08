"""
LLM-based entity and relationship extraction using OpenAI GPT-4o-mini.
"""

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from openai import OpenAI

logger = logging.getLogger(__name__)


@dataclass
class ExtractedEntity:
    name: str
    type: str
    description: str = ""
    confidence: float = 0.9


@dataclass
class ExtractedRelation:
    subject: str
    predicate: str
    object: str
    confidence: float = 0.9


@dataclass
class ExtractionResult:
    doc_id: str
    entities: List[ExtractedEntity] = field(default_factory=list)
    relations: List[ExtractedRelation] = field(default_factory=list)
    topics: List[str] = field(default_factory=list)


SYSTEM_PROMPT_GENERAL = """You are an expert at extracting structured knowledge from text.
Extract named entities and relationships between them. Be thorough and precise.
Return ONLY valid JSON, no markdown."""

SYSTEM_PROMPT_SCIENTIFIC = """You are an expert at extracting structured knowledge from scientific papers.
Focus on: methods/models, tasks/problems, datasets, evaluation metrics, and scientific contributions.
Return ONLY valid JSON, no markdown."""

USER_PROMPT_TEMPLATE = """Analyze this text and extract structured information:

{text}

Return a JSON object with exactly this structure:
{{
    "entities": [
        {{"name": "entity name", "type": "one of: method, dataset, metric, task, material, model, architecture, person, organization, concept", "description": "brief description"}}
    ],
    "relationships": [
        {{"subject": "entity1", "predicate": "relationship_type", "object": "entity2", "confidence": 0.9}}
    ],
    "topics": ["topic1", "topic2"]
}}

Use specific relationship types: uses, extends, improves, based_on, evaluated_on, trained_on, applied_to, outperforms, contains, part_of, is_a, compared_to.
Do NOT use generic "related_to"."""

# DocRED-specific prompts using the DocRED entity schema.
#
# The generic prompt above offers a scientific-domain type list (method, dataset,
# metric, ...) which does not contain three of DocRED's six types. Extracting DocRED
# with it produced 59.7% "concept" and zero location/time/number/miscellaneous
# entities, so the resulting comparison measured a schema mismatch of our own making
# rather than any property of the approach. These prompts supply DocRED's actual
# vocabulary, matching the conditioning the trained baselines already receive.

# NOTE: this lowercase-typed variant is retained for reference only and is deliberately
# NOT wired into DATASET_CONFIGS. The active DocRED prompt is defined further down and
# uses DocRED's own uppercase tags (PER/ORG/LOC/TIME/NUM/MISC), which match the gold
# annotation strings directly and therefore allow type-aware scoring without an alias
# table. Two live definitions of the same name previously shadowed each other, which is
# how a prompt mismatch can go unnoticed; the suffix below makes the inactive one explicit.
SYSTEM_PROMPT_DOCRED_LOWERCASE_UNUSED = """You are a precise annotator following the DocRED annotation schema.
Extract entities and relations from Wikipedia-style text.
CRITICAL: Copy entity names as EXACT spans verbatim from the input text. Never paraphrase or normalize.
Return ONLY valid JSON."""

USER_PROMPT_DOCRED_LOWERCASE_UNUSED = """Extract entities and relations from this text following the DocRED schema.

ENTITY TYPES - extract MINIMAL noun-phrase spans, verbatim from the text:
- person: individual people, real or fictional (e.g., "Albert Einstein", "Hermione Granger")
- organization: companies, institutions, teams, bands, agencies, political parties
- location: countries, cities, regions, geographic and administrative places, buildings
- time: dates, years, centuries, periods (e.g., "1918", "12 March 1990", "the 1960s")
- number: counts, quantities, ordinals, measurements (e.g., "three", "42", "second")
- miscellaneous: named things that are none of the above (e.g., works, events, products,
  nationalities, languages, awards, species)

SPAN RULES:
1. Copy spans VERBATIM from the text; do not paraphrase or normalize
2. Use the SHORTEST clear span that names the entity
3. Include the full proper name where one is given ("United States Army", not "Army")

RELATION TYPES: use a short readable predicate naming the relation between two extracted
entities (for example: country, located in, member of, founded by, date of birth,
publication date, part of, owned by, spouse, parent, employer, capital, currency).

Now extract from:
{text}

Return JSON: {{"entities": [...], "relationships": [...], "topics": [...]}}
Each entity: {{"name": ..., "type": ...}}. Each relationship: {{"subject": ..., "predicate": ..., "object": ...}}
Remember: SHORTEST verbatim spans, and use ONLY the six entity type names listed above."""

# SciERC-specific prompts using the exact SciERC annotation schema
# This dramatically improves NER/RE alignment with the SciERC ground truth

SYSTEM_PROMPT_SCIERC = """You are a precise scientific NLP annotator following the SciERC annotation schema.
Extract entities and relations from AI/ML paper text.
CRITICAL: Copy entity names as EXACT spans verbatim from the input text. Never paraphrase or normalize.
Return ONLY valid JSON."""

USER_PROMPT_SCIERC = """Extract entities and relations from this scientific text following the SciERC schema.

ENTITY TYPES — extract MINIMAL noun-phrase spans, verbatim from the text:
- Task: Research problems/goals (e.g., "named entity recognition", "machine translation", "morphological analysis")
- Method: Techniques, algorithms, models, systems (e.g., "BiLSTM-CRF", "attention mechanism", "random forest")
- Metric: Evaluation measures (e.g., "F1", "BLEU", "accuracy", "precision", "recall")
- Material: Datasets, corpora, benchmarks (e.g., "CoNLL-2003", "Penn Treebank", "ImageNet")
- OtherScientificTerm: Scientific concepts not fitting above (e.g., "embedding", "regularization")
- Generic: General reference terms (e.g., "model", "system", "approach", "framework")

SPAN RULES:
1. Copy spans VERBATIM from the text — do not paraphrase or normalize
2. Use the SHORTEST clear span: "morphological analysis" not "morphological analysis in Japanese text"
3. Stop the span before prepositions that add context: "named entity recognition" not "named entity recognition in Japanese"
4. Named systems/models can be short acronyms: "BERT", "GPT", "CNN"

RELATION TYPES (use these exact strings only):
- USED-FOR: A is used to perform/solve/implement B
- FEATURE-OF: A is a feature/component/property of B
- HYPONYM-OF: A is a specific type/instance of B
- EVALUATE-FOR: A (metric/dataset) is used to evaluate B
- PART-OF: A is a structural part of B
- COMPARE: A and B are explicitly compared or contrasted
- CONJUNCTION: A and B are listed together as co-occurring or alternative items

EXAMPLE:
Input: "We apply BiLSTM-CRF to named entity recognition and evaluate on CoNLL-2003 using F1."
Output: {{"entities": [{{"name": "BiLSTM-CRF", "type": "Method", "description": "sequence labeling model"}}, {{"name": "named entity recognition", "type": "Task", "description": "NLP task"}}, {{"name": "CoNLL-2003", "type": "Material", "description": "NER dataset"}}, {{"name": "F1", "type": "Metric", "description": "harmonic mean metric"}}], "relationships": [{{"subject": "BiLSTM-CRF", "predicate": "USED-FOR", "object": "named entity recognition"}}, {{"subject": "CoNLL-2003", "predicate": "EVALUATE-FOR", "object": "named entity recognition"}}, {{"subject": "F1", "predicate": "EVALUATE-FOR", "object": "named entity recognition"}}], "topics": ["named entity recognition", "sequence labeling"]}}

Now extract from:
{text}

Return JSON: {{"entities": [...], "relationships": [...], "topics": [...]}}
Remember: SHORTEST verbatim spans, EXACT relation type names."""

# DocRED-specific prompts.
#
# Earlier revisions routed DocRED through the generic scientific prompt, which offered
# types such as "method", "dataset" and "concept" and never mentioned DocRED's actual
# schema. The result was that ~60% of predictions were labelled "concept" and the
# system emitted zero LOC/TIME/NUM/MISC entities, because it was never told those types
# existed. That made the DocRED comparison a measurement of a misaligned prompt rather
# than of the pipeline. This prompt supplies DocRED's six types verbatim, mirroring the
# structure of the SciERC prompt so both benchmarks are conditioned identically.
SYSTEM_PROMPT_DOCRED = """You are a precise annotator following the DocRED annotation schema.
Extract entities and relations from Wikipedia-style text.
CRITICAL: Copy entity names as EXACT spans verbatim from the input text. Never paraphrase or normalize.
Return ONLY valid JSON."""

USER_PROMPT_DOCRED = """Extract entities and relations from this text following the DocRED schema.

ENTITY TYPES — extract MINIMAL noun-phrase spans, verbatim from the text:
- PER: people, individually named persons (e.g., "Albert Einstein", "Merkel")
- ORG: organizations, companies, institutions, bands, teams, agencies
- LOC: locations, countries, cities, regions, geographic and political places
- TIME: dates, years, periods, temporal expressions (e.g., "1994", "3 March 2001")
- NUM: numeric quantities, counts, measurements, ordinals
- MISC: named entities that fit none of the above (e.g., events, works, nationalities, products)

SPAN RULES:
1. Copy spans VERBATIM from the text; do not paraphrase or normalize
2. Use the SHORTEST clear span that names the entity
3. Include the full proper name where one is given
4. Do not extract pronouns or generic descriptions

EXAMPLE:
Input: "The Varnholt Institute, founded in Bremen in 1957, was led for twelve years by Elsa Hartig, a Danish geologist."
Output: {{"entities": [{{"name": "Varnholt Institute", "type": "ORG"}}, {{"name": "Bremen", "type": "LOC"}}, {{"name": "1957", "type": "TIME"}}, {{"name": "twelve", "type": "NUM"}}, {{"name": "Elsa Hartig", "type": "PER"}}, {{"name": "Danish", "type": "MISC"}}], "relationships": [{{"subject": "Varnholt Institute", "predicate": "headquarters location", "object": "Bremen"}}, {{"subject": "Varnholt Institute", "predicate": "inception", "object": "1957"}}, {{"subject": "Elsa Hartig", "predicate": "employer", "object": "Varnholt Institute"}}, {{"subject": "Elsa Hartig", "predicate": "country of citizenship", "object": "Danish"}}], "topics": ["research institute", "geology"]}}

Now extract from:
{text}

Return JSON: {{"entities": [...], "relationships": [...], "topics": [...]}}
Use readable relation names (for example "country", "date of birth", "member of").
Remember: SHORTEST verbatim spans, entity types exactly from the six listed above."""

# Dataset-specific configurations
DATASET_CONFIGS = {
    "scierc": {"system": SYSTEM_PROMPT_SCIERC, "user": USER_PROMPT_SCIERC},
    "docred": {"system": SYSTEM_PROMPT_DOCRED, "user": USER_PROMPT_DOCRED},
    "webnlg": {"system": SYSTEM_PROMPT_GENERAL, "user": USER_PROMPT_TEMPLATE},
    "default": {"system": SYSTEM_PROMPT_GENERAL, "user": USER_PROMPT_TEMPLATE},
}

USER_PROMPT_SCIENTIFIC = USER_PROMPT_SCIERC  # backwards compat alias

# Backwards compat alias
SYSTEM_PROMPT = SYSTEM_PROMPT_GENERAL


class EntityExtractor:
    """Extract entities and relations from text using LLM."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini", temperature: float = 0.1,
                 chunk_size: int = 7000, chunk_overlap: int = 500, dataset: str = "default"):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        cfg = DATASET_CONFIGS.get(dataset, DATASET_CONFIGS["default"])
        self.system_prompt = cfg["system"]
        self.user_prompt_template = cfg["user"]

    def extract(self, text: str, doc_id: str) -> ExtractionResult:
        """Extract entities and relations from text."""
        if len(text) <= self.chunk_size:
            return self._extract_chunk(text, doc_id)

        # Process in chunks with overlap
        chunks = self._chunk_text(text)
        all_entities = []
        all_relations = []
        all_topics = []

        for i, chunk in enumerate(chunks):
            try:
                result = self._extract_chunk(chunk, f"{doc_id}_chunk{i}")
                all_entities.extend(result.entities)
                all_relations.extend(result.relations)
                all_topics.extend(result.topics)
            except Exception as e:
                logger.warning(f"Chunk {i} of {doc_id} failed: {e}")

        # Deduplicate
        entities = self._dedup_entities(all_entities)
        relations = self._dedup_relations(all_relations)
        topics = list(set(all_topics))

        return ExtractionResult(doc_id=doc_id, entities=entities, relations=relations, topics=topics)

    def _extract_chunk(self, text: str, doc_id: str) -> ExtractionResult:
        """Extract from a single chunk."""
        prompt = self.user_prompt_template.format(text=text[:8000])

        for attempt in range(3):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=4096,
                )
                content = response.choices[0].message.content
                data = json.loads(content)
                return self._parse_response(data, doc_id)

            except json.JSONDecodeError as e:
                logger.warning(f"JSON parse error on attempt {attempt + 1}: {e}")
            except Exception as e:
                if "rate_limit" in str(e).lower():
                    time.sleep(2 ** attempt)
                else:
                    raise

        logger.error(f"All extraction attempts failed for {doc_id}")
        return ExtractionResult(doc_id=doc_id)

    def _parse_response(self, data: dict, doc_id: str) -> ExtractionResult:
        """Parse LLM JSON response into structured objects."""
        entities = []
        for e in data.get("entities", []):
            if isinstance(e, dict) and e.get("name"):
                entities.append(ExtractedEntity(
                    name=e["name"],
                    type=e.get("type", "concept"),
                    description=e.get("description", ""),
                    confidence=float(e.get("confidence", 0.9)),
                ))

        relations = []
        for r in data.get("relationships", data.get("relations", [])):
            if isinstance(r, dict) and r.get("subject") and r.get("object"):
                relations.append(ExtractedRelation(
                    subject=r["subject"],
                    predicate=r.get("predicate", r.get("relation", "related_to")),
                    object=r["object"],
                    confidence=float(r.get("confidence", 0.9)),
                ))

        topics = [str(t) for t in data.get("topics", []) if t]

        return ExtractionResult(doc_id=doc_id, entities=entities, relations=relations, topics=topics)

    def _chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks."""
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunks.append(text[start:end])
            start = end - self.chunk_overlap
        return chunks

    def _dedup_entities(self, entities: List[ExtractedEntity]) -> List[ExtractedEntity]:
        """Remove duplicate entities by lowercase name."""
        seen = {}
        for e in entities:
            key = e.name.lower().strip()
            if key not in seen:
                seen[key] = e
        return list(seen.values())

    def _dedup_relations(self, relations: List[ExtractedRelation]) -> List[ExtractedRelation]:
        """Remove duplicate relations by (subject, predicate, object) tuple."""
        seen = {}
        for r in relations:
            key = (r.subject.lower().strip(), r.predicate.lower().strip(), r.object.lower().strip())
            if key not in seen:
                seen[key] = r
        return list(seen.values())

    def extract_batch(self, documents: List[dict], max_docs: Optional[int] = None) -> List[ExtractionResult]:
        """Extract from multiple documents with progress tracking."""
        from tqdm import tqdm

        docs = documents[:max_docs] if max_docs else documents
        results = []
        for doc in tqdm(docs, desc="Extracting entities"):
            result = self.extract(doc["text"], doc["doc_id"])
            results.append(result)
        return results
