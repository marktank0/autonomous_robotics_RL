import argparse
from pathlib import Path
from time import sleep

from explore_agent.envs.exploring_gym import ExploreDrone
from explore_agent_rollout import format_coverage


def parse_args():
    parser = argparse.ArgumentParser(description="Roll out a behavior-cloned imitation policy.")
    parser.add_argument("--policy", default="tmp/bc_human_policy/policy.zip")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--sleep", type=float, default=0.05)
    parser.add_argument("--render-fps", type=int, default=30)
    parser.add_argument("--render-every", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--env-name",
        default="2d_checkpoint_exploration",
        choices=["default", "empty", "level2", "random", "playground", "rooms", "2d_checkpoint_exploration"],
    )
    parser.add_argument("--reward-mode", default="coverage", choices=["dynamic", "continuous", "static", "coverage"])
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--spawn-mode", choices=["fixed", "random"], default="fixed")
    parser.add_argument("--spawn-index", type=int, default=0)
    parser.add_argument(
        "--layout-path",
        "--rooms-layout-path",
        dest="rooms_layout_path",
        default="",
        help="Optional .npz layout exported by the local layout editor.",
    )
    gui_group = parser.add_mutually_exclusive_group()
    gui_group.add_argument("--gui", action="store_true", help="Open the Pygame window during rollout.")
    gui_group.add_argument("--no-gui", action="store_true", help="Run rollout without opening the Pygame window.")
    return parser.parse_args()


def require_stable_baselines_policy():
    try:
        from stable_baselines3.common.policies import ActorCriticPolicy
    except ImportError as exc:
        raise SystemExit(
            "Missing stable-baselines3. Install imitation-learning dependencies with:\n"
            "  pip install imitation stable-baselines3"
        ) from exc
    return ActorCriticPolicy


def make_env_config(args, gui):
    return {
        "env_name": args.env_name,
        "reward_mode": args.reward_mode,
        "max_steps": args.max_steps,
        "gui": gui,
        "gui_draw_echo_vectors": gui,
        "gui_draw_echo_points": gui,
        "gui_velocity": gui,
        "render_mode": "human" if gui else None,
        "render_every": args.render_every,
        "render_fps": args.render_fps,
        "rooms_layout_path": args.rooms_layout_path,
        "spawn_mode": args.spawn_mode,
        "spawn_index": args.spawn_index,
    }


def main():
    args = parse_args()
    policy_path = Path(args.policy)
    if not policy_path.exists():
        raise FileNotFoundError(f"BC policy not found: {policy_path}. Train first with Explore_BC_imitation_training.py.")

    actor_critic_policy_cls = require_stable_baselines_policy()
    policy = actor_critic_policy_cls.load(str(policy_path), device=args.device)
    env = ExploreDrone(make_env_config(args, gui=not args.no_gui))
    print(f"Policy: {policy_path}")
    print(f"Checkpoint layout: {env.env.rooms_layout_source_path or 'built-in'}")
    print(f"Spawn mode: {args.spawn_mode}")
    obs, _ = env.reset()

    total_reward = 0.0
    info = {}
    try:
        for step in range(args.steps):
            action, _ = policy.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            if not args.no_gui:
                env.render()

            if terminated or truncated:
                reason = info.get("done_reason", "time_limit" if truncated else "done")
                coverage = format_coverage(info)
                print(f"Episode ended after {step + 1} steps ({reason}); cumulative reward {total_reward:.2f}{coverage}")
                break

            if args.sleep > 0:
                sleep(args.sleep)
        else:
            coverage = format_coverage(info)
            print(f"Finished {args.steps} rollout steps; cumulative reward {total_reward:.2f}{coverage}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
