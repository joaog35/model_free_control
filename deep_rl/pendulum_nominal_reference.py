"""Compute the nominal IPOPT reference for the plotted pendulum condition."""
import argparse
from pathlib import Path

import numpy as np

from compare_ddpg_td3 import read_json, write_json
from evaluate_measurement_noise import nominal_reference
from pendulum_evaluate import Reference, evaluation_step, warm_starts
from pendulum_td3 import Pendulum, rollout, wrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    folder = args.root / "pendulum" / "B_g098"
    meta = read_json(folder / "td3/10/run.json")["plant"]
    initial = np.array(read_json(folder / "evaluation/protocol.json")["initials"][0])
    plant = Pendulum(**meta)
    gain = plant.lqr_gain()
    _, lqr = rollout(plant, initial[None], lambda x: -(gain[0]*wrap(x[:, 0]) + gain[1]*x[:, 1]),
                     lambda *args: evaluation_step(plant, *args))
    prior = nominal_reference(.99, meta | {"gamma": .99}, initial)[1]
    guesses = warm_starts(plant, initial, lqr[0], prior, gain)
    guesses["IPOPT gamma 0.99"] = guesses.pop("TD3")
    guesses["IPOPT gamma 1"] = nominal_reference(1., meta | {"gamma": 1.}, initial)[1]
    best, attempts = Reference(plant).solve(initial, guesses)
    write_json(folder / "nominal_ipopt.json", dict(plant=meta, initial=initial.tolist(), terminal_cost=0,
                                                   attempts=attempts, selected=best[1] if best else None))
    if best is None:
        raise RuntimeError("IPOPT não retornou uma referência validada")
    cost, start, x, u, optimized, precise, raw = best
    np.savez_compressed(folder / "nominal_ipopt.npz", states=x, controls=u,
                        optimized=optimized, precise=precise, raw_controls=raw)
    print(f"J_gamma = {cost:.10f} ({start})")


if __name__ == "__main__":
    main()
