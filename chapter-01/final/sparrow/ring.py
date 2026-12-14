"""The aiming rule, and every situation the gunner can face, as drills and combat."""

from dataclasses import dataclass

import torch

CELLS = 31
FLIGHT_TICKS = 3

# The radar's names. Spots are capitals, speeds are lowercase, and "#" means fire.
SPOTS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["AA", "AB", "AC", "AD", "AE"]
SPEEDS = list("abcdefghijklmnopqrstuvwxyz") + ["aa", "ab", "ac", "ad", "ae"]


def target_cell(position, speed):
    return (position + (FLIGHT_TICKS * speed)) % CELLS


@dataclass
class Drills:
    drill_inputs: torch.Tensor
    drill_targets: torch.Tensor
    combat_inputs: torch.Tensor
    combat_targets: torch.Tensor
    combat_situations: torch.Tensor
    vocab_size: int
    symbols: list


def make_drills(drill_fraction=0.7, shared_symbols=False, device="cpu"):
    positions = torch.arange(CELLS).repeat_interleave(CELLS)
    speeds = torch.arange(CELLS).repeat(CELLS)
    targets = target_cell(positions, speeds)

    speed_names = SPOTS if shared_symbols else SPEEDS
    log = [[SPOTS[p], speed_names[s], "#"] for p, s in zip(positions.tolist(), speeds.tolist())]

    symbols = SPOTS + ([] if shared_symbols else SPEEDS) + ["#"]
    vocab = {name: i for i, name in enumerate(symbols)}
    inputs = torch.tensor([[vocab[name] for name in row] for row in log])

    shuffled = torch.randperm(CELLS * CELLS, generator=torch.Generator().manual_seed(0))
    n_drills = round(drill_fraction * CELLS * CELLS)
    drill, combat = shuffled[:n_drills], shuffled[n_drills:]

    return Drills(
        drill_inputs=inputs[drill].to(device),
        drill_targets=targets[drill].to(device),
        combat_inputs=inputs[combat].to(device),
        combat_targets=targets[combat].to(device),
        combat_situations=torch.stack([positions, speeds], dim=1)[combat],
        vocab_size=len(symbols),
        symbols=symbols,
    )
