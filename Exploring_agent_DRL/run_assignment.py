import argparse
import subprocess
import sys


def run_command(command):
    print(" ".join(command), flush=True)
    return subprocess.run(command, check=True).returncode


def parse_args():
    parser = argparse.ArgumentParser(description="Convenience runner for the AI4R explore-agent assignment.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check", help="Run a quick headless environment check.")
    check.add_argument("--steps", type=int, default=1000)

    train = subparsers.add_parser("train", help="Train PPO on the 2D checkpoint exploration task.")
    train.add_argument("--iterations", type=int, default=500)
    train.add_argument("--entropy-coeff", type=float, default=0.1)
    train.add_argument("--num-gpus", type=float, default=0)
    train.add_argument("--num-workers", type=int, default=4)
    train.add_argument("--max-steps", type=int, default=400)
    train.add_argument("--checkpoint-dir", default="tmp/ppo_2d_checkpoint_exploration")
    train.add_argument("--resume-from", default="")
    train.add_argument("--layout-path", "--rooms-layout-path", dest="rooms_layout_path", default="")
    train.add_argument("--spawn-mode", choices=["fixed", "random"], default="random")
    train.add_argument("--spawn-index", type=int, default=0)
    train.add_argument("--train-batch-size", type=int, default=2000)
    train.add_argument("--sgd-minibatch-size", type=int, default=256)
    train.add_argument("--num-sgd-iter", type=int, default=10)

    train_ddpg = subparsers.add_parser("train-ddpg", help="Optional DDPG training on the same task.")
    train_ddpg.add_argument("--iterations", type=int, default=1000)
    train_ddpg.add_argument("--num-gpus", type=float, default=0)
    train_ddpg.add_argument("--num-workers", type=int, default=4)
    train_ddpg.add_argument("--max-steps", type=int, default=400)
    train_ddpg.add_argument("--checkpoint-dir", default="tmp/ddpg_2d_checkpoint_exploration")
    train_ddpg.add_argument("--resume-from", default="")
    train_ddpg.add_argument("--layout-path", "--rooms-layout-path", dest="rooms_layout_path", default="")
    train_ddpg.add_argument("--spawn-mode", choices=["fixed", "random"], default="random")
    train_ddpg.add_argument("--spawn-index", type=int, default=0)
    train_ddpg.add_argument("--train-batch-size", type=int, default=256)
    train_ddpg.add_argument("--actor-lr", type=float, default=1e-3)
    train_ddpg.add_argument("--critic-lr", type=float, default=1e-3)
    train_ddpg.add_argument("--exploration-initial-scale", type=float, default=1.0)
    train_ddpg.add_argument("--exploration-final-scale", type=float, default=0.02)
    train_ddpg.add_argument("--exploration-scale-timesteps", type=int, default=10000)

    train_bc = subparsers.add_parser(
        "train-bc",
        help="Train a behavior-cloning policy from human_demos using the PPO MLP architecture.",
    )
    train_bc.add_argument("--demo-dir", default="../human_demos")
    train_bc.add_argument("--demo-glob", default="*.npz")
    train_bc.add_argument("--epochs", type=int, default=100)
    train_bc.add_argument("--batch-size", type=int, default=256)
    train_bc.add_argument("--minibatch-size", type=int, default=None)
    train_bc.add_argument("--learning-rate", type=float, default=3e-4)
    train_bc.add_argument("--entropy-weight", type=float, default=1e-3)
    train_bc.add_argument("--l2-weight", type=float, default=0.0)
    train_bc.add_argument("--seed", type=int, default=0)
    train_bc.add_argument("--device", default="auto")
    train_bc.add_argument("--eval-episodes", type=int, default=5)
    train_bc.add_argument("--eval-steps", type=int, default=1000)
    train_bc.add_argument("--max-steps", type=int, default=400)
    train_bc.add_argument("--policy-path", default="tmp/bc_human_policy/policy.zip")
    train_bc.add_argument("--metadata-path", default="tmp/bc_human_policy/metadata.json")
    train_bc.add_argument("--layout-path", "--rooms-layout-path", dest="rooms_layout_path", default="")
    train_bc.add_argument("--spawn-mode", choices=["fixed", "random"], default="random")
    train_bc.add_argument("--spawn-index", type=int, default=0)

    rollout = subparsers.add_parser("rollout", help="Visualize or score a trained checkpoint.")
    rollout.add_argument("--checkpoint", default="tmp/ppo_2d_checkpoint_exploration/checkpoint_best")
    rollout.add_argument("--max-steps", type=int, default=1000)
    rollout.add_argument("--steps", type=int, default=1000)
    rollout.add_argument("--render-fps", type=int, default=30)
    rollout.add_argument("--no-gui", action="store_true")
    rollout.add_argument("--layout-path", "--rooms-layout-path", dest="rooms_layout_path", default="")
    rollout.add_argument("--spawn-mode", choices=["fixed", "random"], default="fixed")
    rollout.add_argument("--spawn-index", type=int, default=0)

    rollout_bc = subparsers.add_parser("rollout-bc", help="Visualize or score a behavior-cloned policy.")
    rollout_bc.add_argument("--policy", default="tmp/bc_human_policy/policy.zip")
    rollout_bc.add_argument("--max-steps", type=int, default=1000)
    rollout_bc.add_argument("--steps", type=int, default=1000)
    rollout_bc.add_argument("--render-fps", type=int, default=30)
    rollout_bc.add_argument("--no-gui", action="store_true")
    rollout_bc.add_argument("--layout-path", "--rooms-layout-path", dest="rooms_layout_path", default="")
    rollout_bc.add_argument("--spawn-mode", choices=["fixed", "random"], default="fixed")
    rollout_bc.add_argument("--spawn-index", type=int, default=0)
    rollout_bc.add_argument("--device", default="auto")

    train_bc_ppo = subparsers.add_parser(
        "train-bc-ppo",
        help="Fine-tune a behavior-cloned SB3 policy with PPO and the environment reward.",
    )
    train_bc_ppo.add_argument("--bc-policy", default="tmp/bc_human_policy/policy.zip")
    train_bc_ppo.add_argument("--resume-from", default="")
    train_bc_ppo.add_argument("--output-model", default="tmp/bc_ppo_finetuned/model.zip")
    train_bc_ppo.add_argument("--metadata-path", default="tmp/bc_ppo_finetuned/metadata.json")
    train_bc_ppo.add_argument("--timesteps", type=int, default=200000)
    train_bc_ppo.add_argument("--learning-rate", type=float, default=3e-5)
    train_bc_ppo.add_argument("--n-steps", type=int, default=2048)
    train_bc_ppo.add_argument("--batch-size", type=int, default=256)
    train_bc_ppo.add_argument("--n-epochs", type=int, default=10)
    train_bc_ppo.add_argument("--gamma", type=float, default=0.99)
    train_bc_ppo.add_argument("--gae-lambda", type=float, default=0.95)
    train_bc_ppo.add_argument("--clip-range", type=float, default=0.2)
    train_bc_ppo.add_argument("--entropy-coeff", type=float, default=0.01)
    train_bc_ppo.add_argument("--vf-coef", type=float, default=0.5)
    train_bc_ppo.add_argument("--max-grad-norm", type=float, default=0.5)
    train_bc_ppo.add_argument("--num-workers", type=int, default=1)
    train_bc_ppo.add_argument("--vec-env", choices=["auto", "dummy", "subproc"], default="auto")
    train_bc_ppo.add_argument("--seed", type=int, default=0)
    train_bc_ppo.add_argument("--device", default="auto")
    train_bc_ppo.add_argument("--eval-episodes", type=int, default=5)
    train_bc_ppo.add_argument("--eval-steps", type=int, default=1000)
    train_bc_ppo.add_argument("--max-steps", type=int, default=400)
    train_bc_ppo.add_argument("--layout-path", "--rooms-layout-path", dest="rooms_layout_path", default="")
    train_bc_ppo.add_argument("--spawn-mode", choices=["fixed", "random"], default="random")
    train_bc_ppo.add_argument("--spawn-index", type=int, default=0)

    rollout_sb3_ppo = subparsers.add_parser("rollout-sb3-ppo", help="Visualize or score an SB3 PPO model.")
    rollout_sb3_ppo.add_argument("--model", default="tmp/bc_ppo_finetuned/model.zip")
    rollout_sb3_ppo.add_argument("--max-steps", type=int, default=1000)
    rollout_sb3_ppo.add_argument("--steps", type=int, default=1000)
    rollout_sb3_ppo.add_argument("--render-fps", type=int, default=30)
    rollout_sb3_ppo.add_argument("--no-gui", action="store_true")
    rollout_sb3_ppo.add_argument("--layout-path", "--rooms-layout-path", dest="rooms_layout_path", default="")
    rollout_sb3_ppo.add_argument("--spawn-mode", choices=["fixed", "random"], default="fixed")
    rollout_sb3_ppo.add_argument("--spawn-index", type=int, default=0)
    rollout_sb3_ppo.add_argument("--device", default="auto")

    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "check":
        return run_command([
            sys.executable,
            "performance_sanity_check.py",
            "--steps",
            str(args.steps),
            "--skip-visual",
        ])
    if args.command == "train":
        command = [
            sys.executable,
            "Explore_PPO_agent_training.py",
            "--iterations",
            str(args.iterations),
            "--num-workers",
            str(args.num_workers),
            "--num-gpus",
            str(args.num_gpus),
            "--env-name",
            "2d_checkpoint_exploration",
            "--reward-mode",
            "coverage",
            "--max-steps",
            str(args.max_steps),
            "--entropy-coeff",
            str(args.entropy_coeff),
            "--checkpoint-dir",
            args.checkpoint_dir,
            "--spawn-mode",
            args.spawn_mode,
            "--spawn-index",
            str(args.spawn_index),
            "--train-batch-size",
            str(args.train_batch_size),
            "--sgd-minibatch-size",
            str(args.sgd_minibatch_size),
            "--num-sgd-iter",
            str(args.num_sgd_iter),
        ]
        if args.resume_from:
            command.extend(["--resume-from", args.resume_from])
        if args.rooms_layout_path:
            command.extend(["--rooms-layout-path", args.rooms_layout_path])
        return run_command(command)
    if args.command == "train-ddpg":
        command = [
            sys.executable,
            "Explore_DDPG_agent_training.py",
            "--iterations",
            str(args.iterations),
            "--num-workers",
            str(args.num_workers),
            "--num-gpus",
            str(args.num_gpus),
            "--env-name",
            "2d_checkpoint_exploration",
            "--reward-mode",
            "coverage",
            "--max-steps",
            str(args.max_steps),
            "--checkpoint-dir",
            args.checkpoint_dir,
            "--spawn-mode",
            args.spawn_mode,
            "--spawn-index",
            str(args.spawn_index),
            "--train-batch-size",
            str(args.train_batch_size),
            "--actor-lr",
            str(args.actor_lr),
            "--critic-lr",
            str(args.critic_lr),
            "--exploration-initial-scale",
            str(args.exploration_initial_scale),
            "--exploration-final-scale",
            str(args.exploration_final_scale),
            "--exploration-scale-timesteps",
            str(args.exploration_scale_timesteps),
        ]
        if args.resume_from:
            command.extend(["--resume-from", args.resume_from])
        if args.rooms_layout_path:
            command.extend(["--rooms-layout-path", args.rooms_layout_path])
        return run_command(command)
    if args.command == "train-bc":
        command = [
            sys.executable,
            "Explore_BC_imitation_training.py",
            "--demo-dir",
            args.demo_dir,
            "--demo-glob",
            args.demo_glob,
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--learning-rate",
            str(args.learning_rate),
            "--entropy-weight",
            str(args.entropy_weight),
            "--l2-weight",
            str(args.l2_weight),
            "--seed",
            str(args.seed),
            "--device",
            args.device,
            "--eval-episodes",
            str(args.eval_episodes),
            "--eval-steps",
            str(args.eval_steps),
            "--env-name",
            "2d_checkpoint_exploration",
            "--reward-mode",
            "coverage",
            "--max-steps",
            str(args.max_steps),
            "--policy-path",
            args.policy_path,
            "--metadata-path",
            args.metadata_path,
            "--spawn-mode",
            args.spawn_mode,
            "--spawn-index",
            str(args.spawn_index),
        ]
        if args.minibatch_size is not None:
            command.extend(["--minibatch-size", str(args.minibatch_size)])
        if args.rooms_layout_path:
            command.extend(["--rooms-layout-path", args.rooms_layout_path])
        return run_command(command)
    if args.command == "rollout":
        command = [
            sys.executable,
            "explore_agent_rollout.py",
            "--checkpoint",
            args.checkpoint,
            "--env-name",
            "2d_checkpoint_exploration",
            "--reward-mode",
            "coverage",
            "--max-steps",
            str(args.max_steps),
            "--steps",
            str(args.steps),
            "--render-fps",
            str(args.render_fps),
            "--spawn-mode",
            args.spawn_mode,
            "--spawn-index",
            str(args.spawn_index),
        ]
        command.append("--no-gui" if args.no_gui else "--gui")
        if args.no_gui:
            command.extend(["--sleep", "0"])
        if args.rooms_layout_path:
            command.extend(["--rooms-layout-path", args.rooms_layout_path])
        return run_command(command)
    if args.command == "rollout-bc":
        command = [
            sys.executable,
            "explore_bc_imitation_rollout.py",
            "--policy",
            args.policy,
            "--env-name",
            "2d_checkpoint_exploration",
            "--reward-mode",
            "coverage",
            "--max-steps",
            str(args.max_steps),
            "--steps",
            str(args.steps),
            "--render-fps",
            str(args.render_fps),
            "--spawn-mode",
            args.spawn_mode,
            "--spawn-index",
            str(args.spawn_index),
            "--device",
            args.device,
        ]
        command.append("--no-gui" if args.no_gui else "--gui")
        if args.no_gui:
            command.extend(["--sleep", "0"])
        if args.rooms_layout_path:
            command.extend(["--rooms-layout-path", args.rooms_layout_path])
        return run_command(command)
    if args.command == "train-bc-ppo":
        command = [
            sys.executable,
            "Explore_PPO_SB3_finetune.py",
            "--bc-policy",
            args.bc_policy,
            "--output-model",
            args.output_model,
            "--metadata-path",
            args.metadata_path,
            "--timesteps",
            str(args.timesteps),
            "--learning-rate",
            str(args.learning_rate),
            "--n-steps",
            str(args.n_steps),
            "--batch-size",
            str(args.batch_size),
            "--n-epochs",
            str(args.n_epochs),
            "--gamma",
            str(args.gamma),
            "--gae-lambda",
            str(args.gae_lambda),
            "--clip-range",
            str(args.clip_range),
            "--entropy-coeff",
            str(args.entropy_coeff),
            "--vf-coef",
            str(args.vf_coef),
            "--max-grad-norm",
            str(args.max_grad_norm),
            "--num-workers",
            str(args.num_workers),
            "--vec-env",
            args.vec_env,
            "--seed",
            str(args.seed),
            "--device",
            args.device,
            "--eval-episodes",
            str(args.eval_episodes),
            "--eval-steps",
            str(args.eval_steps),
            "--env-name",
            "2d_checkpoint_exploration",
            "--reward-mode",
            "coverage",
            "--max-steps",
            str(args.max_steps),
            "--spawn-mode",
            args.spawn_mode,
            "--spawn-index",
            str(args.spawn_index),
        ]
        if args.resume_from:
            command.extend(["--resume-from", args.resume_from])
        if args.rooms_layout_path:
            command.extend(["--rooms-layout-path", args.rooms_layout_path])
        return run_command(command)
    if args.command == "rollout-sb3-ppo":
        command = [
            sys.executable,
            "explore_sb3_ppo_rollout.py",
            "--model",
            args.model,
            "--env-name",
            "2d_checkpoint_exploration",
            "--reward-mode",
            "coverage",
            "--max-steps",
            str(args.max_steps),
            "--steps",
            str(args.steps),
            "--render-fps",
            str(args.render_fps),
            "--spawn-mode",
            args.spawn_mode,
            "--spawn-index",
            str(args.spawn_index),
            "--device",
            args.device,
        ]
        command.append("--no-gui" if args.no_gui else "--gui")
        if args.no_gui:
            command.extend(["--sleep", "0"])
        if args.rooms_layout_path:
            command.extend(["--rooms-layout-path", args.rooms_layout_path])
        return run_command(command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
