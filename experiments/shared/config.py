"""Shared experiment configuration."""
import os

EXP_SEED = 42
RESULTS_BASE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")

# Default RM settings
DEFAULT_DIM = 384
DEFAULT_MODEL = "all-MiniLM-L6-v2"
DEFAULT_N_PROBES = 3
DEFAULT_SCORE_THRESHOLD = 0.3
