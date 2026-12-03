"""Train the Van der Pol slow TD3 protocol on the torque-limited pendulum."""
import argparse
import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_discrete_are
from scipy.signal import cont2discrete

from ddpg_fun import ReplayBuffer, RuidoOrnsteinUhlenbeck
from td3_fun import TD3Agent, TD3Config
from td3_study import write_csv

SOURCE = Path(__file__).parent / "results_td3_optimality" / "slow" / "11" / "run.json"
VALIDATION = [
    (.04, -.02), (.16, .04), (.33, -.5), (.68, -.8), (1.15, 0),
    (1.92, .75), (2.65, -.25), (3.12, 1.25), (2.85, -3.2), (.65, -2.4),
]
TEST = [(.1, 0), (.5, 0), (1.5, 0), (np.pi - .1, 0), (.15, -.35),
        (.5, -1.5), (1.5, 1), (2.65, -3.5)]


def symmetric(points):
    return np.array([point for pair in points for point in (pair, tuple(-v for v in pair))])


@dataclass(frozen=True)
class Pendulum:
    m: float = 1.
    l: float = 1.
    g: float = 9.81
    b: float = .1
    u_max: float = 2.
    dt: float = .02
    T: float = 10.
    q_theta: float = 1.
    q_omega: float = .1
    r: float = .01
    gamma: float = 1.

    def __post_init__(self):
        if not all(np.isfinite(list(asdict(self).values()))):
            raise ValueError("Parameters must be finite")
        if min(self.m, self.l, self.g, self.u_max, self.dt, self.T, self.r) <= 0:
            raise ValueError("Physical dimensions, time, limits and r must be positive")
        if min(self.b, self.q_theta, self.q_omega) < 0 or not 0 < self.gamma <= 1:
            raise ValueError("Invalid damping, weights or discount")
        if self.steps < 1 or not np.isclose(self.steps * self.dt, self.T):
            raise ValueError("T must be an integer multiple of dt")

    @property
    def steps(self):
        return round(self.T / self.dt)

    @property
    def inertia(self):
        return self.m * self.l**2

    def acceleration(self, sin_theta, omega, u):
        return self.g / self.l * sin_theta + (u - self.b * omega) / self.inertia

    def rk4(self, theta, omega, torque, sin=np.sin, step=None):
        h = self.dt if step is None else step
        a = self.acceleration(sin(theta), omega, torque)
        b = self.acceleration(sin(theta + h/2 * omega), omega + h/2 * a, torque)
        c = self.acceleration(sin(theta + h/2 * (omega + h/2 * a)), omega + h/2 * b, torque)
        d = self.acceleration(sin(theta + h * (omega + h/2 * b)), omega + h * c, torque)
        return (theta + h * (omega + h/6 * (a+b+c)), omega + h/6 * (a+2*b+2*c+d))

    def stage(self, theta, omega, torque, cos=np.cos):
        return 2*self.q_theta*(1-cos(theta)) + self.q_omega*omega**2, self.r*torque**2

    def costs(self, states, torques):
        state, effort = self.stage(*np.moveaxis(states[..., :-1, :], -1, 0), torques)
        weights = self.dt * self.gamma**np.arange(self.steps)
        return state @ weights, effort @ weights

    def lqr_gain(self):
        A = np.array([[0., 1.], [self.g/self.l, -self.b/self.inertia]])
        B = np.array([[0.], [1./self.inertia]])
        Ad, Bd, _, _, _ = cont2discrete((A, B, np.eye(2), np.zeros((2, 1))), self.dt)
        Q, R = np.diag([self.q_theta, self.q_omega]), np.array([[self.r]])
        P = solve_discrete_are(np.sqrt(self.gamma)*Ad, np.sqrt(self.gamma)*Bd, Q, R)
        return np.linalg.solve(R+self.gamma*Bd.T@P@Bd, self.gamma*Bd.T@P@Ad)[0]


def wrap(theta):
    return (theta + np.pi) % (2*np.pi) - np.pi


def observe(theta, omega):
    # Translation makes the target (theta=0, omega=0) the exact zero vector.
    return np.stack((np.sin(theta), np.cos(theta)-1, omega), axis=-1).astype(np.float32)


def actor_policy(actor):
    device = next(actor.parameters()).device

    @torch.inference_mode()
    def policy(states):
        return actor(torch.as_tensor(observe(*states.T), device=device)).cpu().numpy()[:, 0]

    return policy


def rollout(plant, initials, policy, step=None):
    step = plant.rk4 if step is None else step
    states = np.empty((len(initials), plant.steps+1, 2))
    actions = np.empty((len(initials), plant.steps))
    states[:, 0] = initials
    for k in range(plant.steps):
        actions[:, k] = np.clip(policy(states[:, k]), -plant.u_max, plant.u_max)
        states[:, k+1] = np.column_stack(step(*states[:, k].T, actions[:, k]))
    return states, actions


def train(dest, device_name, seed, plant, source, budget, variant=None, diagnostics=None,
          agent_factory=TD3Agent, on_validation=None, observe_state=observe,
          validation_rollout=None, run_metadata=None, validation_initials=None):
    if budget <= 0:
        raise ValueError("O orçamento de interações deve ser positivo.")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponível. Execute com acesso às GPUs.")
    options = {} if variant is None else variant
    config = TD3Config(**(source["config"] | options.get("td3", {}) | {"gamma": plant.gamma}))
    meta = source["metadata"]
    block = meta["steps_per_episode"]
    dest.mkdir(parents=True)
    validation = (symmetric(VALIDATION) if validation_initials is None
                  else np.asarray(validation_initials, dtype=float))
    if validation.ndim != 2 or validation.shape[1] != 2 or not np.isfinite(validation).all() or not len(validation):
        raise ValueError('validation deve conter condições iniciais [theta, omega]')
    interval = source["validation_interval"]
    hold = round(options.get("hold_seconds", 0.)/plant.dt)
    sigma = meta["ou_sigma"]/plant.u_max
    run = dict(plant=asdict(plant), td3=asdict(config), seed=seed, budget=budget,
               device=str(device), hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
               torch_version=str(torch.__version__), validation=validation.tolist(),
               test=symmetric(TEST).tolist(), source=str(SOURCE.relative_to(Path(__file__).parent)),
               steps_per_block=block, random_steps=meta["random_steps"], learning_starts=meta["learning_starts"],
               exploration="held_gaussian" if hold else "ou",
               ou_sigma=meta["ou_sigma"], ou_theta=meta["ou_theta"], ou_dt=1.,
               exploration_hold_steps=hold, ou_sigma_normalized=sigma,
               held_sigma_normalized=sigma/np.sqrt(2*meta["ou_theta"]) if hold else None,
               noise_end=options.get("noise_end", 1.),
               reset_theta=[-np.pi, np.pi], reset_omega=[-2., 2.], reward_scale=1.,
               validation_interval=interval, horizon="stationary", terminal_cost=0.,
               selection="minimum deterministic mean validation cost at T", variant=options)
    print(f"{device} | {run['hardware']} | seed={seed} | {budget} transições", flush=True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    agent = agent_factory(3, [-plant.u_max], [plant.u_max], config, device)
    run.update(algorithm=agent.algorithm, td3=asdict(agent.config))
    run.update(run_metadata or {})
    (dest / "run.json").write_text(json.dumps(run, indent=2))
    if config.odd_actor:
        for actor in (agent.actor, agent.actor_target):
            actor.reflection_sign = torch.tensor([-1., 1., -1.], device=device)
    replay = PendulumReplay(config.replay_capacity, seed, options.get("mirror", 0.))
    noise = RuidoOrnsteinUhlenbeck(1, theta=meta["ou_theta"], sigma=meta["ou_sigma"], dt=1., seed=seed+1)
    action_rng = np.random.default_rng(seed+2)
    reset_rng = np.random.default_rng(seed)
    schedule_rng = np.random.default_rng(seed+4)
    history = []
    best = np.inf
    curriculum_level = 0
    start_time = time.perf_counter()
    resets = []
    for step in range(1, budget+1):
        block_step = (step-1) % block
        if block_step == 0:
            theta, omega = reset_rng.uniform([-np.pi, -2], [np.pi, 2])
            near = options.get("curriculum", False) and schedule_rng.random() < .35
            if near:
                angle, speed = ((.15, .25), (.35, .5), (.7, 1.), (1.35, 1.5))[curriculum_level]
                theta, omega = schedule_rng.uniform([-angle, -speed], [angle, speed])
            if diagnostics is not None:
                resets.append(dict(step=step, theta=theta, omega=omega, near=int(near), level=curriculum_level))
            observation = observe_state(theta, omega)
            noise.resetar()
        if step <= meta["random_steps"]:
            action = action_rng.uniform(agent.action_low, agent.action_high).astype(np.float32)
        else:
            if hold:
                if block_step % hold == 0 or step == meta["random_steps"]+1:
                    # Match the stationary standard deviation of the original OU.
                    held = schedule_rng.normal(0., sigma/np.sqrt(2*meta["ou_theta"]), size=1)
                perturbation = (plant.u_max*held).astype(np.float32)
            else:
                perturbation = noise.amostrar()
            end = options.get("noise_end", 1.)
            if end != 1.:
                fraction = (step-meta["random_steps"]-1)/max(1, budget-meta["random_steps"]-1)
                perturbation = perturbation*(1-(1-end)*fraction)
            action = agent.act(observation, noise=perturbation)
        torque = float(action[0])
        reward = -plant.dt * sum(plant.stage(theta, omega, torque))
        theta, omega = plant.rk4(theta, omega, torque)
        next_observation = observe_state(theta, omega)
        replay.adicionar(observation, action, reward, next_observation, False)
        if diagnostics is not None:
            diagnostics.visit(reward, torque, plant, block_step)
        observation = next_observation
        if step >= meta["learning_starts"] and len(replay) >= config.batch_size:
            # Read the actor gradient at the last delayed update before validation.
            offset = step-(max(meta["learning_starts"], config.batch_size)-1)
            boundary = min(((step-1)//interval+1)*interval, budget)
            detailed = (diagnostics is not None and offset % config.policy_delay == 0
                        and boundary-step < config.policy_delay)
            update = agent.update(replay, diagnostics=detailed)
            if detailed:
                diagnostics.update = update
        if step == budget or step % interval == 0:
            actor = copy.deepcopy(agent.actor).cpu().eval()
            xs, us = (rollout(plant, validation, actor_policy(actor)) if validation_rollout is None
                      else validation_rollout(actor))
            cost = float(np.mean(sum(plant.costs(xs, us))))
            if not np.isfinite(cost):
                raise FloatingPointError("Custo de validação não finito")
            row = dict(transitions=step, updates=agent.total_updates, cost=cost,
                       seconds=time.perf_counter()-start_time, curriculum_level=curriculum_level)
            if diagnostics is not None:
                row.update(diagnostics.validate(dest, plant, agent, replay, validation, xs, us, step))
                write_csv(dest / "resets.csv", resets)
            row = {key: value.item() if isinstance(value, np.generic) else value
                   for key, value in row.items()}
            if options.get("curriculum") and curriculum_level < 3:
                thresholds = (34., 27., 20.)
                if cost < thresholds[curriculum_level] and cost < best:
                    curriculum_level += 1
            if on_validation is not None:
                row.update(on_validation(agent, xs, us))
            history.append(row)
            write_csv(dest / "validation.csv", history)
            if cost < best:
                best = cost
                agent.save(dest / "best.pt", run | row)
            print(f"seed={seed} | passos={step} | J validação={cost:.6f}", flush=True)
    agent.save(dest / "last.pt", run | history[-1])


class PendulumReplay(ReplayBuffer):
    def __init__(self, capacity, seed, probability):
        super().__init__(capacity, 3, 1, seed)
        self.probability = probability
        self.mirror_rng = np.random.default_rng(seed+5)

    def amostrar(self, tamanho_lote, dispositivo):
        states, actions, rewards, next_states, dones = super().amostrar(tamanho_lote, dispositivo)
        if self.probability:
            mirror = self.mirror_rng.random(tamanho_lote) < self.probability
            direction = torch.as_tensor(np.where(mirror, -1., 1.).astype(np.float32), device=dispositivo)
            transform = torch.stack((direction, torch.ones_like(direction), direction), dim=1)
            states = states*transform
            actions = actions*direction[:, None]
            next_states = next_states*transform
        return states, actions, rewards, next_states, dones


def main():
    source = json.loads(SOURCE.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--budget", type=int, default=source["budget"])
    for key, value in asdict(Pendulum(gamma=source["config"]["gamma"])).items():
        parser.add_argument(f"--{key.replace('_', '-')}", type=float, default=value)
    args = vars(parser.parse_args())
    plant = Pendulum(**{key: args.pop(key) for key in asdict(Pendulum())})
    torch.set_num_threads(1)
    train(args["output"], args["device"], args["seed"], plant, source, args["budget"])


if __name__ == "__main__":
    import sys
    from pathlib import Path

    if "--mode" in sys.argv[1:] or any(
            arg.startswith("--mode" + "=") for arg in sys.argv[1:]):
        import argparse

        here = Path(__file__).resolve().parent
        sys.path[:0] = [str((here / path).resolve()) for path in ['../control_pinn']]
        import politicas as backend
        from execucao import run

        run(argparse.ArgumentParser(description=__doc__), backend, 'pendulum',
                ('td3', 'ddpg', 'ipopt'), here / 'pendulo.json', here / 'pesos.json', sys.argv[1:])
    else:
        main()
