"""
SemantiGraph Configuration
Centralized, typed configuration for the entire pipeline.
"""

import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv


@dataclass
class PipelineConfig:
    """All pipeline configuration in one place."""

    # --- API ---
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"
    temperature: float = 0.1

    # --- Embedding ---
    embedding_model_name: str = "all-MiniLM-L6-v2"

    # --- Text Processing ---
    chunk_size: int = 7000
    chunk_overlap: int = 500

    # --- Entity Resolution ---
    fuzzy_threshold: int = 75
    semantic_threshold: float = 0.75

    # --- Centrality ---
    pagerank_alpha: float = 0.85

    # --- Clustering ---
    node2vec_dim: int = 128
    node2vec_walk_length: int = 30
    node2vec_num_walks: int = 200
    hdbscan_min_cluster: int = 3
    hdbscan_min_samples: int = 2
    spectral_max_k: int = 20
    ensemble_linkage: str = "average"
    semantic_blend_weight: float = 0.35  # Fraction of semantic similarity in co-association matrix
    # Note: blend=0.35 balances modularity and semantic coherence
    min_cluster_size: int = 3

    # --- Paths ---
    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    data_dir: Path = field(default=None)
    raw_dir: Path = field(default=None)
    processed_dir: Path = field(default=None)
    results_dir: Path = field(default=None)

    # --- Datasets ---
    datasets: List[str] = field(default_factory=lambda: ["docred", "scierc", "webnlg"])

    # --- Evaluation ---
    ner_match_threshold: int = 80
    re_match_threshold: int = 80
    max_test_docs: int = 500  # Cap for large datasets like DocRED

    def __post_init__(self):
        if self.data_dir is None:
            self.data_dir = self.base_dir / "data"
        if self.raw_dir is None:
            self.raw_dir = self.data_dir / "raw"
        if self.processed_dir is None:
            self.processed_dir = self.data_dir / "processed"
        if self.results_dir is None:
            self.results_dir = self.data_dir / "results"

        # Create directories
        for d in [self.raw_dir, self.processed_dir, self.results_dir]:
            d.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, dotenv_path: Optional[str] = None) -> "PipelineConfig":
        """Load configuration from .env file."""
        if dotenv_path:
            load_dotenv(dotenv_path)
        else:
            load_dotenv()

        return cls(
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        )


def get_config(**overrides) -> PipelineConfig:
    """Get config with optional overrides."""
    config = PipelineConfig.from_env()
    for key, value in overrides.items():
        if hasattr(config, key):
            setattr(config, key, value)
    return config
