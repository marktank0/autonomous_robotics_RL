import argparse
import json
from pathlib import Path

import numpy as np
import torch as th

from explore_agent.envs.exploring_gym import ExploreDrone


PPO_MATCHING_NET_ARCH = {
    "pi": [256, 256],
    "vf": [256, 256],
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a behavior-cloning policy from human demos with the PPO MLP architecture."
    )
    parser.add_argument("--demo-dir", default="../human_demos", help="Folder containing human demonstration .npz files.")
    parser.add_argument("--demo-glob", default="*.npz")
    parser.add_argument("--policy-path", default="tmp/bc_human_policy/policy.zip")
    parser.add_argument("--metadata-path", default="tmp/bc_human_policy/metadata.json")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--minibatch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--entropy-weight", type=float, default=1e-3)
    parser.add_argument("--l2-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--eval-steps", type=int, default=1000)
    parser.add_argument(
        "--env-name",
        default="2d_checkpoint_exploration",
        choices=["default", "empty", "level2", "random", "playground", "rooms", "2d_checkpoint_exploration"],
    )
    parser.add_argument("--reward-mode", default="coverage", choices=["dynamic", "continuous", "static", "coverage"])
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--spawn-mode", choices=["fixed", "random"], default="random")
    parser.add_argument("--spawn-index", type=int, default=0)
    parser.add_argument(
        "--layout-path",
        "--rooms-layout-path",
        dest="rooms_layout_path",
        default="",
        help="Optional .npz layout exported by the local layout editor.",
    )
    return parser.parse_args()


def require_imitation_dependencies():
    try:
        from imitation.algorithms import bc
        from imitation.data import rollout, serialize
        from imitation.data.types import TrajectoryWithRew
        from stable_baselines3.common.policies import ActorCriticPolicy
    except ImportError as exc:
        raise SystemExit(
            "Missing imitation-learning dependencies. Install them in the active environment with:\n"
            "  pip install imitation stable-baselines3\n"
            "or recreate the Conda environment after the environment.yml update."
        ) from exc
    return bc, rollout, serialize, TrajectoryWithRew, ActorCriticPolicy


def make_env_config(args, gui=False):
    return {
        "env_name": args.env_name,
        "reward_mode": args.reward_mode,
        "max_steps": args.max_steps,
        "gui": gui,
        "render_mode": "human" if gui else None,
        "rooms_layout_path": args.rooms_layout_path,
        "spawn_mode": args.spawn_mode,
        "spawn_index": args.spawn_index,
    }


def split_legacy_obs(obs, indices):
    if len(indices) == 0:
        return [obs]
    obs_split_indices = indices + np.arange(1, len(indices) + 1)
    return np.split(obs, obs_split_indices)


def load_legacy_npz(path, trajectory_type):
    data = np.load(path, allow_pickle=True)
    required = {"obs", "acts", "rews", "infos", "terminal", "indices"}
    missing = sorted(required.difference(data.files))
    if missing:
        raise ValueError(f"{path} is missing required trajectory arrays: {missing}")

    indices = np.asarray(data["indices"], dtype=np.int64)
    obs_parts = split_legacy_obs(np.asarray(data["obs"], dtype=np.float32), indices)
    act_parts = np.split(np.asarray(data["acts"], dtype=np.float32), indices)
    rew_parts = np.split(np.asarray(data["rews"], dtype=np.float32), indices)
    info_parts = np.split(np.asarray(data["infos"], dtype=object), indices)
    terminal_parts = np.asarray(data["terminal"], dtype=bool)

    if len(obs_parts) != len(act_parts):
        raise ValueError(f"{path} has inconsistent obs/action trajectory counts.")
    if len(terminal_parts) != len(act_parts):
        raise ValueError(f"{path} has inconsistent terminal/action trajectory counts.")

    trajectories = []
    for obs, acts, rews, infos, terminal in zip(obs_parts, act_parts, rew_parts, info_parts, terminal_parts):
        trajectories.append(
            trajectory_type(
                obs=obs,
                acts=acts,
                infos=infos,
                terminal=bool(terminal),
                rews=rews,
            )
        )
    return trajectories


def load_demo_file(path, serialize, trajectory_type):
    try:
        return list(serialize.load_with_rewards(path))
    except Exception:
        return load_legacy_npz(path, trajectory_type)


def load_demonstrations(demo_dir, demo_glob, serialize, trajectory_type):
    demo_paths = sorted(Path(demo_dir).glob(demo_glob))
    if not demo_paths:
        raise FileNotFoundError(f"No demo files matched {Path(demo_dir) / demo_glob}")

    trajectories = []
    for path in demo_paths:
        file_trajectories = load_demo_file(path, serialize, trajectory_type)
        trajectories.extend(file_trajectories)
        step_count = sum(len(traj.acts) for traj in file_trajectories)
        print(f"Loaded {len(file_trajectories)} trajectories ({step_count} steps) from {path}")

    return trajectories


def validate_trajectories(trajectories, observation_space, action_space):
    for index, traj in enumerate(trajectories):
        if traj.obs.shape[1:] != observation_space.shape:
            raise ValueError(
                f"Trajectory {index} has obs shape {traj.obs.shape}; expected (*, {observation_space.shape})."
            )
        if traj.acts.shape[1:] != action_space.shape:
            raise ValueError(
                f"Trajectory {index} has action shape {traj.acts.shape}; expected (*, {action_space.shape})."
            )
        if traj.obs.shape[0] != traj.acts.shape[0] + 1:
            raise ValueError(
                f"Trajectory {index} must have one more observation than action: "
                f"obs={traj.obs.shape}, acts={traj.acts.shape}."
            )


def make_policy(actor_critic_policy_cls, env, learning_rate):
    return actor_critic_policy_cls(
        observation_space=env.observation_space,
        action_space=env.action_space,
        lr_schedule=lambda _: learning_rate,
        net_arch=PPO_MATCHING_NET_ARCH,
        activation_fn=th.nn.Tanh,
    )


def evaluate_policy(policy, args):
    returns = []
    checkpoint_counts = []
    env = ExploreDrone(make_env_config(args, gui=False))
    try:
        for episode in range(args.eval_episodes):
            obs, _ = env.reset(seed=args.seed + episode)
            episode_return = 0.0
            info = {}
            for _ in range(args.eval_steps):
                action, _ = policy.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                episode_return += float(reward)
                if terminated or truncated:
                    break
            returns.append(episode_return)
            checkpoint_counts.append(info.get("visited_checkpoints", 0))
    finally:
        env.close()

    return {
        "mean_return": float(np.mean(returns)) if returns else 0.0,
        "max_return": float(np.max(returns)) if returns else 0.0,
        "mean_checkpoints": float(np.mean(checkpoint_counts)) if checkpoint_counts else 0.0,
        "max_checkpoints": int(np.max(checkpoint_counts)) if checkpoint_counts else 0,
    }


def save_metadata(path, args, trajectories, transitions, eval_stats):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "algorithm": "behavioral_cloning",
        "library": "HumanCompatibleAI imitation",
        "policy_backend": "stable_baselines3",
        "ppo_architecture_match": {
            "fcnet_hiddens": [256, 256],
            "activation": "tanh",
            "vf_share_layers": False,
        },
        "num_trajectories": len(trajectories),
        "num_transitions": int(len(transitions.obs)),
        "args": vars(args),
        "eval": eval_stats,
    }
    path.write_text(json.dumps(metadata, indent=2))


def main():
    args = parse_args()
    bc, rollout, serialize, trajectory_type, actor_critic_policy_cls = require_imitation_dependencies()

    rng = np.random.default_rng(args.seed)
    env = ExploreDrone(make_env_config(args, gui=False))
    try:
        trajectories = load_demonstrations(args.demo_dir, args.demo_glob, serialize, trajectory_type)
        validate_trajectories(trajectories, env.observation_space, env.action_space)
        transitions = rollout.flatten_trajectories(trajectories)

        print("\nTraining BC with PPO-matching MLP")
        print(f"  observation space: {env.observation_space}")
        print(f"  action space: {env.action_space}")
        print("  actor net: [256, 256] tanh")
        print("  critic net: [256, 256] tanh")
        print(f"  transitions: {len(transitions.obs)}")

        policy = make_policy(actor_critic_policy_cls, env, args.learning_rate)
        trainer = bc.BC(
            observation_space=env.observation_space,
            action_space=env.action_space,
            demonstrations=transitions,
            policy=policy,
            rng=rng,
            batch_size=args.batch_size,
            minibatch_size=args.minibatch_size,
            optimizer_kwargs={"lr": args.learning_rate},
            ent_weight=args.entropy_weight,
            l2_weight=args.l2_weight,
            device=args.device,
        )
        trainer.train(n_epochs=args.epochs)

        policy_path = Path(args.policy_path)
        policy_path.parent.mkdir(parents=True, exist_ok=True)
        eval_stats = evaluate_policy(trainer.policy, args) if args.eval_episodes > 0 else {}
        if eval_stats:
            print(
                "Evaluation: "
                f"mean return {eval_stats['mean_return']:.2f}, "
                f"max return {eval_stats['max_return']:.2f}, "
                f"mean checkpoints {eval_stats['mean_checkpoints']:.1f}, "
                f"max checkpoints {eval_stats['max_checkpoints']}"
            )
        trainer.policy.save(str(policy_path))
        print(f"Saved BC policy to {policy_path}")
        save_metadata(args.metadata_path, args, trajectories, transitions, eval_stats)
        print(f"Saved metadata to {args.metadata_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
