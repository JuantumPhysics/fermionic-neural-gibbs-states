"""Compatibility for NetKet's exchange-cluster helper."""
import inspect
from netket.sampler.rules.exchange import compute_clusters as _compute

_HAS_PROB = 'prob' in inspect.signature(_compute).parameters

def compute_clusters(graph, d_max):
    return _compute(graph, d_max, None)[0] if _HAS_PROB else _compute(graph, d_max)
