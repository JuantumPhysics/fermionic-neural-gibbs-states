"""Stable, named optional random streams for reproducible runs.

A ``None`` root leaves NetKet's original entropy-based initialization intact.
Named streams do not depend on which optional states a configuration creates.
"""
import hashlib
from numbers import Integral


def derive_seed(root, name):
    if root is None:
        return None
    if not isinstance(root, Integral) or isinstance(root, bool) or not 0 <= root < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if not isinstance(name, str) or not name:
        raise ValueError("random stream name must be a nonempty string")
    payload = f"finiteT-seed-v1\0{int(root)}\0{name}".encode("utf-8")
    return int.from_bytes(hashlib.blake2s(payload, digest_size=4).digest(), "big")


def state_seed_kwargs(root, name, *, sampled):
    """Return public NetKet constructor keyword arguments for a named state."""
    if root is None:
        return {}
    result = {"seed": derive_seed(root, name + "/parameters")}
    if sampled:
        result["sampler_seed"] = derive_seed(root, name + "/sampler")
    return result
