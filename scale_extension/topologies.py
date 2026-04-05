"""
GPU Topology Definitions for 4/5/6-card scale simulation.

Each topology is a list of GPU configs (one per card).
Card types: RTX 3060, RTX 3090, RTX 4090, RTX 5090.

RTX 4090 profile (conservative interpolation):
  - VRAM: 24 GB (same as 3090)
  - Speedup vs 3090: 2.5x (conservative; actual Ada Lovelace ~ 2-3x)
  - Loading time: 0.7x of 3090 (faster PCIe 4.0 bandwidth + higher VRAM BW)
  - Cache capacity: 2 slots (same as 3090, same VRAM)
  - Supported models: same as 3090 (both 24GB)
"""

# ---- Card templates ----

RTX_3060 = {
    'name': 'RTX 3060',
    'card_type': 'rtx3060',
    'memory_total_mb': 12288,
    'max_concurrent': 8,
    'cache_capacity': 1,
    'hourly_cost': 1.58,  # yuan/hour
}

RTX_3090 = {
    'name': 'RTX 3090',
    'card_type': 'rtx3090',
    'memory_total_mb': 24576,
    'max_concurrent': 12,
    'cache_capacity': 2,
    'hourly_cost': 1.58,  # yuan/hour
}

RTX_4090 = {
    'name': 'RTX 4090',
    'card_type': 'rtx4090',
    'memory_total_mb': 24576,  # same as 3090
    'max_concurrent': 13,
    'cache_capacity': 2,
    'hourly_cost': 1.90,  # yuan/hour (estimated)
}

RTX_5090 = {
    'name': 'RTX 5090',
    'card_type': 'rtx5090',
    'memory_total_mb': 32768,
    'max_concurrent': 15,
    'cache_capacity': 3,
    'hourly_cost': 2.10,  # yuan/hour (estimated)
}


def _make_topo(cards):
    """Create topology config list from card templates."""
    return [
        {**card, 'gpu_id': i}
        for i, card in enumerate(cards)
    ]


# ---- 6 topologies: 2 per GPU count (homogeneous + heterogeneous) ----

TOPOLOGIES = {
    # 4 GPUs
    'N4-H': _make_topo([RTX_3090, RTX_3090, RTX_3090, RTX_3090]),
    'N4-X': _make_topo([RTX_3060, RTX_3090, RTX_4090, RTX_5090]),

    # 5 GPUs
    'N5-H': _make_topo([RTX_3090, RTX_3090, RTX_3090, RTX_3090, RTX_3090]),
    'N5-X': _make_topo([RTX_3060, RTX_3090, RTX_3090, RTX_4090, RTX_5090]),

    # 6 GPUs
    'N6-H': _make_topo([RTX_3090, RTX_3090, RTX_3090, RTX_3090, RTX_3090, RTX_3090]),
    'N6-X': _make_topo([RTX_3060, RTX_3090, RTX_3090, RTX_3090, RTX_4090, RTX_5090]),
}


def get_topologies_for_ngpu(ngpu: int):
    """Return (homogeneous_key, heterogeneous_key) for given GPU count."""
    return f'N{ngpu}-H', f'N{ngpu}-X'


def get_hourly_cost(topo_key: str) -> float:
    """Total hourly cost for a topology."""
    return sum(g['hourly_cost'] for g in TOPOLOGIES[topo_key])
