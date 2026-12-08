"""
Dataset loaders for benchmark evaluation.
Supports DocRED, SciERC, and WebNLG with a unified Document schema.
"""

import json
import logging
import os
import zipfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ── Unified Data Schema ──────────────────────────────────────────────────────

@dataclass
class EntityGT:
    """Ground-truth entity."""
    name: str
    type: str
    start: Optional[int] = None
    end: Optional[int] = None


@dataclass
class RelationGT:
    """Ground-truth relation triple."""
    head: str
    tail: str
    relation: str


@dataclass
class Document:
    """Unified document representation across all datasets."""
    doc_id: str
    text: str
    entities_gt: List[EntityGT] = field(default_factory=list)
    relations_gt: List[RelationGT] = field(default_factory=list)
    dataset: str = ""


@dataclass
class DatasetSplit:
    """Train/dev/test splits."""
    train: List[Document] = field(default_factory=list)
    dev: List[Document] = field(default_factory=list)
    test: List[Document] = field(default_factory=list)


# ── Abstract Base ─────────────────────────────────────────────────────────────

class DatasetLoader(ABC):
    def __init__(self, raw_dir: Path, processed_dir: Path):
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir

    @abstractmethod
    def load(self) -> DatasetSplit:
        pass

    @abstractmethod
    def name(self) -> str:
        pass

    def _download_file(self, url: str, dest: Path):
        if dest.exists():
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Downloading {url} -> {dest}")
        resp = requests.get(url, stream=True, timeout=120)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(dest, "wb") as f:
            with tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as pbar:
                for chunk in resp.iter_content(8192):
                    f.write(chunk)
                    pbar.update(len(chunk))


# ── DocRED Loader ─────────────────────────────────────────────────────────────

class DocREDLoader(DatasetLoader):
    """
    DocRED: Document-level Relation Extraction Dataset.
    5,053 Wikipedia documents, 96 relation types.
    Yao et al., ACL 2019.
    """

    URLS = {
        "train": "https://huggingface.co/datasets/thunlp/docred/resolve/main/data/train_annotated.json.gz",
        "dev": "https://huggingface.co/datasets/thunlp/docred/resolve/main/data/dev.json.gz",
    }

    def name(self) -> str:
        return "docred"

    def load(self) -> DatasetSplit:
        import gzip

        dest_dir = self.raw_dir / "docred"
        dest_dir.mkdir(parents=True, exist_ok=True)

        splits = {}
        for split_name, url in self.URLS.items():
            json_dest = dest_dir / f"{split_name}.json"
            gz_dest = dest_dir / f"{split_name}.json.gz"

            if not json_dest.exists():
                self._download_file(url, gz_dest)
                with gzip.open(gz_dest, "rt", encoding="utf-8") as gz:
                    raw_data = json.load(gz)
                with open(json_dest, "w", encoding="utf-8") as f:
                    json.dump(raw_data, f)
            else:
                with open(json_dest, "r", encoding="utf-8") as f:
                    raw_data = json.load(f)

            splits[split_name] = [self._parse_doc(doc, i) for i, doc in enumerate(raw_data)]

        return DatasetSplit(
            train=splits.get("train", []),
            dev=splits.get("dev", []),
            test=splits.get("dev", []),  # DocRED test set has no public labels; use dev
        )

    def _parse_doc(self, doc: dict, idx: int) -> Document:
        # Reconstruct text from tokenized sentences
        sents = doc.get("sents", [])
        text = " ".join(" ".join(sent) for sent in sents)

        # Extract entities from vertexSet
        entities_gt = []
        entity_names = {}  # vertex_idx -> canonical name
        for v_idx, vertex in enumerate(doc.get("vertexSet", [])):
            if not vertex:
                continue
            mention = vertex[0]
            name = mention.get("name", "")
            etype = mention.get("type", "UNK")
            entity_names[v_idx] = name
            entities_gt.append(EntityGT(name=name, type=etype))

        # Extract relations
        relations_gt = []
        for label in doc.get("labels", []):
            h_idx = label.get("h")
            t_idx = label.get("t")
            rel = label.get("r", "")
            h_name = entity_names.get(h_idx, "")
            t_name = entity_names.get(t_idx, "")
            if h_name and t_name:
                relations_gt.append(RelationGT(head=h_name, tail=t_name, relation=rel))

        return Document(
            doc_id=f"docred_{doc.get('title', idx)}",
            text=text,
            entities_gt=entities_gt,
            relations_gt=relations_gt,
            dataset="docred",
        )


# ── SciERC Loader ─────────────────────────────────────────────────────────────

class SciERCLoader(DatasetLoader):
    """
    SciERC: Scientific Information Extraction.
    500 AI abstracts, 6 entity types, 7 relation types.
    Luan et al., EMNLP 2018.
    """

    def name(self) -> str:
        return "scierc"

    SCIERC_ARCHIVE_URL = "https://nlp.cs.washington.edu/sciIE/data/sciERC_processed.tar.gz"

    def load(self) -> DatasetSplit:
        """Load SciERC from official archive."""
        dest_dir = self.raw_dir / "scierc"
        dest_dir.mkdir(parents=True, exist_ok=True)
        archive_path = dest_dir / "sciERC_processed.tar.gz"

        # Download the archive if not present
        if not archive_path.exists():
            self._download_file(self.SCIERC_ARCHIVE_URL, archive_path)

        # Extract if needed
        extract_dir = dest_dir / "processed_data"
        if not extract_dir.exists():
            import tarfile
            with tarfile.open(archive_path, "r:gz") as tar:
                tar.extractall(dest_dir, filter="data")

        # Find the json directory
        json_dir = None
        for candidate in [
            dest_dir / "processed_data" / "json",
            dest_dir / "sciERC_processed" / "json",
            dest_dir / "json",
        ]:
            if candidate.exists():
                json_dir = candidate
                break

        # If archive extraction created a different structure, search for it
        if json_dir is None:
            for root, dirs, files in os.walk(dest_dir):
                if "train.json" in files:
                    json_dir = Path(root)
                    break

        if json_dir is None:
            raise FileNotFoundError(f"Could not find SciERC JSON files in {dest_dir}")

        splits = {}
        for split_name in ["train", "dev", "test"]:
            json_file = json_dir / f"{split_name}.json"
            if not json_file.exists():
                logger.warning(f"SciERC {split_name}.json not found at {json_file}")
                continue
            docs = []
            with open(json_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        docs.append(self._parse_doc(json.loads(line)))
            splits[split_name] = docs

        return DatasetSplit(
            train=splits.get("train", []),
            dev=splits.get("dev", []),
            test=splits.get("test", splits.get("dev", [])),
        )

    def _parse_doc(self, doc: dict) -> Document:
        doc_id = doc.get("doc_key", "unknown")
        sentences = doc.get("sentences", [])

        # Build flat token list and sentence offset map
        flat_tokens = []
        sent_offsets = []  # start index of each sentence in flat_tokens
        for sent in sentences:
            sent_offsets.append(len(flat_tokens))
            flat_tokens.extend(sent)

        text = " ".join(flat_tokens)

        # Parse NER annotations.
        #
        # By default repeated surface forms within a document are collapsed, because the
        # systems compared here emit a set of unique entity strings per document: a gold
        # mention repeated three times cannot be matched three times by a system that can
        # only name it once, so keeping duplicates would impose a structural recall ceiling
        # unrelated to extraction quality. This is a real choice with a real effect
        # (SciERC test: 1,685 raw mentions collapse to 1,509 distinct strings) and it must
        # be stated wherever the counts are reported. Set SCIERC_DEDUP_GT=0 to keep every
        # mention and reproduce the mention-level numbers.
        dedup_gt = os.getenv("SCIERC_DEDUP_GT", "1") != "0"
        entities_gt = []
        ner_spans = doc.get("ner", [])
        seen_entities = set()
        for sent_idx, sent_ner in enumerate(ner_spans):
            for start, end, etype in sent_ner:
                # SciERC indices are already document-level, no offset needed
                name = " ".join(flat_tokens[start:end + 1])
                if not dedup_gt:
                    entities_gt.append(EntityGT(name=name, type=etype))
                elif name.lower() not in seen_entities:
                    entities_gt.append(EntityGT(name=name, type=etype))
                    seen_entities.add(name.lower())

        # Parse relation annotations
        relations_gt = []
        rel_spans = doc.get("relations", [])
        for sent_idx, sent_rels in enumerate(rel_spans):
            for h_start, h_end, t_start, t_end, rtype in sent_rels:
                # SciERC indices are already document-level, no offset needed
                h_name = " ".join(flat_tokens[h_start:h_end + 1])
                t_name = " ".join(flat_tokens[t_start:t_end + 1])
                relations_gt.append(RelationGT(head=h_name, tail=t_name, relation=rtype))

        return Document(
            doc_id=doc_id,
            text=text,
            entities_gt=entities_gt,
            relations_gt=relations_gt,
            dataset="scierc",
        )


# ── WebNLG Loader ─────────────────────────────────────────────────────────────

class WebNLGLoader(DatasetLoader):
    """
    WebNLG: RDF triples <-> natural language text.
    9,674 unique triple sets.
    Gardent et al., INLG 2017.
    """

    def name(self) -> str:
        return "webnlg"

    WEBNLG_URL = "https://gitlab.com/shimorina/webnlg-dataset/-/archive/master/webnlg-dataset-master.zip"

    def load(self) -> DatasetSplit:
        """Load WebNLG. Try HuggingFace first, then direct download."""
        try:
            from datasets import load_dataset as hf_load
            ds = hf_load("web_nlg", "release_v3.0_en")

            splits = {}
            for split_name in ["train", "dev", "test"]:
                split_key = split_name if split_name in ds else ("validation" if split_name == "dev" else split_name)
                if split_key not in ds:
                    continue
                docs = []
                for i, example in enumerate(ds[split_key]):
                    doc = self._parse_example(example, i, split_name)
                    if doc:
                        docs.append(doc)
                splits[split_name] = docs

            return DatasetSplit(
                train=splits.get("train", []),
                dev=splits.get("dev", []),
                test=splits.get("test", splits.get("dev", [])),
            )
        except Exception as e:
            logger.warning(f"HuggingFace load failed: {e}. Using synthetic WebNLG-style data.")
            return self._load_synthetic()

    def _parse_example(self, example: dict, idx: int, split: str) -> Optional[Document]:
        # WebNLG has different field names depending on version
        # Try common patterns
        text = ""
        triples = []

        # Get text (lexicalisations)
        lex = example.get("lex", {})
        if isinstance(lex, dict):
            texts = lex.get("text", [])
            if isinstance(texts, list) and texts:
                text = texts[0]
            elif isinstance(texts, str):
                text = texts
        elif isinstance(lex, list) and lex:
            text = lex[0].get("text", "") if isinstance(lex[0], dict) else str(lex[0])

        if not text:
            text = example.get("text", "")

        # Get triples
        modified_triple_sets = example.get("modified_triple_sets", {})
        if isinstance(modified_triple_sets, dict):
            mtriples = modified_triple_sets.get("mtriple_set", [])
            if isinstance(mtriples, list):
                for triple_set in mtriples:
                    if isinstance(triple_set, list):
                        for t in triple_set:
                            parsed = self._parse_triple(t)
                            if parsed:
                                triples.append(parsed)
                    elif isinstance(triple_set, str):
                        parsed = self._parse_triple(triple_set)
                        if parsed:
                            triples.append(parsed)

        if not text or not triples:
            return None

        entities_gt = []
        seen = set()
        for h, _, t in triples:
            for name in [h, t]:
                if name.lower() not in seen:
                    entities_gt.append(EntityGT(name=name, type="ENTITY"))
                    seen.add(name.lower())

        relations_gt = [RelationGT(head=h, tail=t, relation=r) for h, r, t in triples]

        return Document(
            doc_id=f"webnlg_{split}_{idx}",
            text=text,
            entities_gt=entities_gt,
            relations_gt=relations_gt,
            dataset="webnlg",
        )

    def _parse_triple(self, triple_str) -> Optional[Tuple[str, str, str]]:
        """Parse 'Subject | Predicate | Object' format."""
        if not isinstance(triple_str, str):
            return None
        parts = [p.strip() for p in triple_str.split("|")]
        if len(parts) != 3:
            return None
        subj = parts[0].replace("_", " ").strip()
        pred = parts[1].replace("_", " ").strip()
        obj = parts[2].replace("_", " ").strip()
        if subj and pred and obj:
            return (subj, pred, obj)
        return None

    def _load_synthetic(self) -> DatasetSplit:
        """Fallback: cannot load WebNLG, return empty."""
        logger.warning("WebNLG dataset unavailable. Skipping.")
        return DatasetSplit()


# ── Factory ───────────────────────────────────────────────────────────────────

LOADERS = {
    "docred": DocREDLoader,
    "scierc": SciERCLoader,
    "webnlg": WebNLGLoader,
}


def get_loader(dataset_name: str, raw_dir: Path, processed_dir: Path) -> DatasetLoader:
    """Get a dataset loader by name."""
    if dataset_name not in LOADERS:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(LOADERS.keys())}")
    return LOADERS[dataset_name](raw_dir, processed_dir)


def load_dataset_split(dataset_name: str, raw_dir: Path, processed_dir: Path) -> DatasetSplit:
    """Convenience: load a dataset by name."""
    loader = get_loader(dataset_name, raw_dir, processed_dir)
    return loader.load()
