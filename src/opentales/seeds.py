from __future__ import annotations

import hashlib

MAX_SEED = 2**63 - 1


def derive_seed(base_seed: int, namespace: str, identity: str) -> int:
    """Derive an order-independent seed for a named generated artifact."""
    digest = hashlib.sha256(f"{namespace}\0{identity}".encode("utf-8")).digest()
    offset = int.from_bytes(digest[:8], "big")
    return (base_seed + offset) % MAX_SEED
