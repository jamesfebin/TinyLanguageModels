"""The Ring: 31 cells around the Sparrow, and every situation the gunner can face."""

from dataclasses import dataclass

import torch

CELLS = 31
FLIGHT_TICKS = 3


def target_cell(position, speed):
    return (position + (FLIGHT_TICKS * speed)) % CELLS


@dataclass
class Drills:
    drill_inputs: torch.Tensor  # (drills, 3) symbols: [position, speed, fire]
    drill_targets: torch.Tensor  # (drills,) the cell to aim at
    combat_inputs: torch.Tensor
    combat_targets: torch.Tensor
    combat_situations: torch.Tensor  # (combat, 2) plain (position, speed), for drawing battles
    vocab_size: int


def make_drills(drill_fraction=0.7, shared_symbols=False, device="cpu"):
    positions = torch.arange(CELLS).repeat_interleave(CELLS)  # 0, 0, 0, ..., 30, 30
    speeds = torch.arange(CELLS).repeat(CELLS)  # 0, 1, 2, ..., 29, 30
    targets = target_cell(positions, speeds)

    speed_symbols = speeds if shared_symbols else speeds + CELLS
    fire = speed_symbols.max() + 1  # one more symbol: "fire now"
    inputs = torch.stack([positions, speed_symbols, torch.full_like(positions, fire)], dim=1)

    shuffled = torch.randperm(CELLS * CELLS, generator=torch.Generator().manual_seed(0))
    n_drills = round(drill_fraction * CELLS * CELLS)
    drill, combat = shuffled[:n_drills], shuffled[n_drills:]

    return Drills(
        drill_inputs=inputs[drill].to(device),
        drill_targets=targets[drill].to(device),
        combat_inputs=inputs[combat].to(device),
        combat_targets=targets[combat].to(device),
        combat_situations=torch.stack([positions, speeds], dim=1)[combat],
        vocab_size=int(fire) + 1,
    )
