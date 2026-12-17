"""Track similarity matching module."""

from .similarity import (
    fit_scaler,
    transform_one,
    compute_similarity,
    camelot_penalty,
    bpm_penalty,
    find_similar_tracks,
)
from .clustering import cluster_library, describe_clusters
from .recursive_similarity_excel import (
    compute_recursive_similarity_chain,
    export_recursive_similarity_chain,
)

__all__ = [
    'fit_scaler',
    'transform_one',
    'compute_similarity',
    'camelot_penalty',
    'bpm_penalty',
    'find_similar_tracks',
    'cluster_library',
    'describe_clusters',
    'compute_recursive_similarity_chain',
    'export_recursive_similarity_chain',
]
