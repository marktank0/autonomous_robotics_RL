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
        description="Fine-tune a behavior-cloned Stable-Baselines3 policy with PPO and the environment reward."
    )
    parser.add_argument("--bc-policy", default="tmp/bc_human_policy/policy.zip")
    parser.add_argument("--resume-from", default="", help="Optional SB3 PPO .zip checkpoint to continue from.")
    parser.add_argument("--output-model", default="tmp/bc_ppo_finetuned/model.zip")
    parser.add_argument("--metadata-path", default="tmp/bc_ppo_finetuned/metadata.json")
    parser.add_argument("--timesteps", type=int, default=200000)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--n-steps", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--entropy-coeff", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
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


def require_stable_baselines():
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.policies import ActorCriticPolicy
    except ImportError as exc:
        raise SystemExit(
            "Missing stable-baselines3. Install imitation-learning dependencies with:\n"
            "  pip install imitation stable-baselines3"
        ) from exc
    return PPO, Monitor, ActorCriticPolicy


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


def make_train_env(args, monitor_cls):
    return monitor_cls(ExploreDrone(make_env_config(args, gui=False)))


def make_policy_kwargs():
    return {
        "net_arch": PPO_MATCHING_NET_ARCH,
        "activation_fn": th.nn.Tanh,
    }


def initialize_from_bc(model, bc_policy_path, actor_critic_policy_cls, device):
    bc_policy_path = Path(bc_policy_path)
    if not bc_policy_path.exists():
        raise FileNotFoundError(f"BC policy not found: {bc_policy_path}")

    bc_policy = actor_critic_policy_cls.load(str(bc_policy_path), device=device)
    model.policy.load_state_dict(bc_policy.state_dict(), strict=True)
    print(f"Initialized PPO policy weights from BC policy: {bc_policy_path}")


def evaluate_model(model, args):
    returns = []
    checkpoint_counts = []
    env = ExploreDrone(make_env_config(args, gui=False))
    try:
        for episode in range(args.eval_episodes):
            obs, _ = env.reset(seed=args.seed + episode)
            episode_return = 0.0
            info = {}
            for _ in range(args.eval_steps):
                action, _ = model.predict(obs, deterministic=True)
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


def save_metadata(path, args, eval_stats):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "algorithm": "PPO fine-tune from behavior cloning",
        "library": "stable_baselines3",
        "initial_policy": args.resume_from or args.bc_policy,
        "ppo_architecture_match": {
            "fcnet_hiddens": [256, 256],
            "activation": "tanh",
            "vf_share_layers": False,
        },
        "args": vars(args),
        "eval": eval_stats,
    }
    path.write_text(json.dumps(metadata, indent=2))


def main():
    args = parse_args()
    ppo_cls, monitor_cls, actor_critic_policy_cls = require_stable_baselines()

    env = make_train_env(args, monitor_cls)
    try:
        if args.resume_from:
            model = ppo_cls.load(args.resume_from, env=env, device=args.device)
            print(f"Resumed SB3 PPO model from {args.resume_from}")
        else:
            model = ppo_cls(
                "MlpPolicy",
                env,
                learning_rate=args.learning_rate,
                n_steps=args.n_steps,
                batch_size=args.batch_size,
                n_epochs=args.n_epochs,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                clip_range=args.clip_range,
                ent_coef=args.entropy_coeff,
                vf_coef=args.vf_coef,
                max_grad_norm=args.max_grad_norm,
                seed=args.seed,
                device=args.device,
                policy_kwargs=make_policy_kwargs(),
                verbose=1,
            )
            initialize_from_bc(model, args.bc_policy, actor_critic_policy_cls, args.device)

        print("\nFine-tuning BC policy with PPO")
        print(f"  reward mode: {args.reward_mode}")
        print(f"  train timesteps: {args.timesteps}")
        print(f"  learning rate: {args.learning_rate}")
        print(f"  entropy coeff: {args.entropy_coeff}")
        print("  actor net: [256, 256] tanh")
        print("  critic net: [256, 256] tanh")

        model.learn(total_timesteps=args.timesteps)

        output_model = Path(args.output_model)
        output_model.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(output_model))
        print(f"Saved fine-tuned PPO model to {output_model}")

        eval_stats = evaluate_model(model, args) if args.eval_episodes > 0 else {}
        if eval_stats:
            print(
                "Evaluation: "
                f"mean return {eval_stats['mean_return']:.2f}, "
                f"max return {eval_stats['max_return']:.2f}, "
                f"mean checkpoints {eval_stats['mean_checkpoints']:.1f}, "
                f"max checkpoints {eval_stats['max_checkpoints']}"
            )
        save_metadata(args.metadata_path, args, eval_stats)
        print(f"Saved metadata to {args.metadata_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
