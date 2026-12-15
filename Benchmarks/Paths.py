"""Repository-local data and result locations."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "Data"
RESULTS_DIR = REPO_ROOT / "Results"

E1_DIR = DATA_DIR / "e1_gutenberg"
MNLI_DIR = DATA_DIR / "multinli_1.0"
GLUE_DIR = DATA_DIR / "glue"
IMDB_DIR = DATA_DIR / "imdb"
SST2_ZIP = DATA_DIR / "SST-2.zip"
IMDB_ARCHIVE = DATA_DIR / "aclImdb_v1.tar.gz"
