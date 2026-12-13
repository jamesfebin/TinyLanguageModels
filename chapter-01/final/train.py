"""Chapter 1: train the Targeting Computer and watch drills against combat.

    python train.py                      # 70% drills
    python train.py --drills 0.4         # too few drills
    python train.py --weight-decay 0     # no weight decay
    python train.py --shared-symbols     # one symbol set for position and speed
"""

import argparse
import os

import torch
import torch.nn.functional as F

from sparrow import battle
from sparrow.model import TargetingComputer
from sparrow.ring import make_drills


def hit_rate(model, inputs, targets):
    with torch.no_grad():
        aims = model(inputs).argmax(dim=-1)  # the cell with the highest score
    return (aims == targets).float().mean().item(), aims


def train(name, drill_fraction=0.7, weight_decay=1.0, shared_symbols=False, steps=20_000, seed=0):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    drills = make_drills(drill_fraction, shared_symbols, device)

    torch.manual_seed(seed)
    model = TargetingComputer(drills.vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=weight_decay)

    run_dir = f"runs/{name}"
    os.makedirs(f"{run_dir}/checkpoints", exist_ok=True)
    history = []
    perfect_at = None

    for step in range(steps + 1):
        if step % 100 == 0:
            drill_hits, _ = hit_rate(model, drills.drill_inputs, drills.drill_targets)
            combat_hits, aims = hit_rate(model, drills.combat_inputs, drills.combat_targets)
            history.append(dict(step=step, drill_hits=drill_hits, combat_hits=combat_hits,
                                battle_aims=aims[:battle.ENEMIES].tolist()))
            if step % 500 == 0:
                print(f"step {step:>6}   drills {drill_hits:6.1%}   combat {combat_hits:6.1%}")
                torch.save(model.state_dict(), f"{run_dir}/checkpoints/step_{step:06d}.pt")
            if combat_hits == 1.0 and perfect_at is None:
                perfect_at = step
            if perfect_at is not None and step >= perfect_at + 1_000:
                break  # it's been perfect for a while; we're done

        scores = model(drills.drill_inputs)  # every drill, every step
        loss = F.cross_entropy(scores.double(), drills.drill_targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    battle.save_history(run_dir, history, drills)
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--drills", type=float, default=0.7)
    parser.add_argument("--weight-decay", type=float, default=1.0)
    parser.add_argument("--shared-symbols", action="store_true")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default="main")
    args = parser.parse_args()

    train(args.name, args.drills, args.weight_decay, args.shared_symbols, args.steps, args.seed)
    battle.save_pictures(f"runs/{args.name}")
