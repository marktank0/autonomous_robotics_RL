import argparse
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pygame

from explore_agent.envs.exploring_gym import ExploreDrone


# These are the pygame scancode indices used by the original assignment script.
KEY_BACK = 81
KEY_FORWARD = 82
KEY_LEFT = 80
KEY_RIGHT = 79


@dataclass
class CompletedTrajectory:
    obs: np.ndarray
    acts: np.ndarray
    infos: np.ndarray
    terminal: bool
    rews: np.ndarray


@dataclass
class HumanDemoRecorder:
    trajectories: list[CompletedTrajectory] = field(default_factory=list)
    obs: list[np.ndarray] = field(default_factory=list)
    acts: list[np.ndarray] = field(default_factory=list)
    infos: list[dict] = field(default_factory=list)
    rews: list[float] = field(default_factory=list)

    def start(self, initial_obs):
        self.obs = [np.asarray(initial_obs, dtype=np.float32).copy()]
        self.acts = []
        self.infos = []
        self.rews = []

    def add_step(self, action, next_obs, reward, info):
        clipped_action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.acts.append(clipped_action.copy())
        self.obs.append(np.asarray(next_obs, dtype=np.float32).copy())
        self.rews.append(float(reward))
        self.infos.append(dict(info))

    def finish(self, terminal):
        if not self.acts:
            return None

        trajectory = CompletedTrajectory(
            obs=np.asarray(self.obs, dtype=np.float32),
            acts=np.asarray(self.acts, dtype=np.float32),
            infos=np.asarray(self.infos, dtype=object),
            terminal=bool(terminal),
            rews=np.asarray(self.rews, dtype=np.float32),
        )
        if trajectory.obs.shape[0] != trajectory.acts.shape[0] + 1:
            raise ValueError(
                "A trajectory must contain one more observation than action: "
                f"obs={trajectory.obs.shape}, acts={trajectory.acts.shape}"
            )
        if trajectory.rews.shape != (trajectory.acts.shape[0],):
            raise ValueError(
                "Reward array must contain one reward per action: "
                f"rews={trajectory.rews.shape}, acts={trajectory.acts.shape}"
            )

        self.trajectories.append(trajectory)
        self.obs = []
        self.acts = []
        self.infos = []
        self.rews = []
        return trajectory

    def discard_current(self):
        self.obs = []
        self.acts = []
        self.infos = []
        self.rews = []


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Drive the 2D checkpoint exploration robot manually and record "
            "HumanCompatibleAI imitation demonstrations."
        )
    )
    parser.add_argument(
        "--no-record",
        action="store_true",
        help="Drive without saving imitation-learning demonstrations.",
    )
    parser.add_argument(
        "--demo-path",
        default="",
        help=(
            "Output file or directory. Defaults to human_demos/"
            "human_coverage_<timestamp>.npz for --save-format npz."
        ),
    )
    parser.add_argument(
        "--save-format",
        choices=["npz", "hf"],
        default="npz",
        help=(
            "npz writes an imitation-loadable legacy .npz without importing "
            "imitation. hf writes the current HuggingFace Dataset format using "
            "imitation.data.serialize.save."
        ),
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=400,
        help="Number of environment steps per recorded trajectory. Use 800 for longer demos.",
    )
    parser.add_argument("--render-fps", type=int, default=30)
    parser.add_argument("--spawn-mode", choices=["fixed", "random"], default="fixed")
    parser.add_argument("--spawn-index", type=int, default=0)
    parser.add_argument(
        "--rule-max-steps",
        dest="rule_max_steps",
        action="store_true",
        help="End and save a terminal trajectory when --max-steps is reached. Enabled by default.",
    )
    parser.add_argument(
        "--no-rule-max-steps",
        dest="rule_max_steps",
        action="store_false",
        help="Allow arbitrary-length manual demos until reset or window close.",
    )
    parser.add_argument(
        "--keep-incomplete",
        action="store_true",
        help=(
            "Save the current partial trajectory when pressing r or closing the "
            "window before --max-steps. By default fixed-length recording discards it."
        ),
    )
    parser.set_defaults(rule_max_steps=True)
    return parser.parse_args()


def default_demo_path(save_format):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_path = Path("human_demos") / f"human_coverage_{timestamp}"
    if save_format == "npz":
        return base_path.with_suffix(".npz")
    return base_path


def pressed_to_action(keytuple):
    action_turn = 0.0
    action_acc = 0.0
    if keytuple[KEY_BACK] == 1:
        action_acc -= 1.0
    if keytuple[KEY_FORWARD] == 1:
        action_acc += 1.0
    if keytuple[KEY_LEFT] == 1:
        action_turn += 1.0
    if keytuple[KEY_RIGHT] == 1:
        action_turn -= 1.0
    return np.array([action_acc, action_turn], dtype=np.float32)


def read_events():
    should_run = True
    should_reset = False
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            should_run = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
            should_reset = True
    return should_run, should_reset


def save_npz(path, trajectories):
    path.parent.mkdir(parents=True, exist_ok=True)
    lengths = np.asarray([len(traj.acts) for traj in trajectories], dtype=np.int64)
    indices = np.cumsum(lengths)[:-1]
    metadata = np.asarray(
        [
            {
                "format": "imitation_legacy_npz",
                "env_name": "2d_checkpoint_exploration",
                "reward_mode": "coverage",
                "obs_shape": tuple(trajectories[0].obs.shape[1:]),
                "action_shape": tuple(trajectories[0].acts.shape[1:]),
                "action_order": ["propulsion", "rotation"],
                "action_range": [-1.0, 1.0],
                "note": "obs has one extra row per trajectory: obs[t] -> acts[t] -> obs[t+1]",
            }
        ],
        dtype=object,
    )
    np.savez_compressed(
        path,
        indices=indices,
        obs=np.concatenate([traj.obs for traj in trajectories], axis=0),
        acts=np.concatenate([traj.acts for traj in trajectories], axis=0),
        infos=np.concatenate([traj.infos for traj in trajectories], axis=0),
        terminal=np.asarray([traj.terminal for traj in trajectories], dtype=bool),
        rews=np.concatenate([traj.rews for traj in trajectories], axis=0),
        metadata=metadata,
    )


def save_huggingface_dataset(path, trajectories):
    from imitation.data import serialize
    from imitation.data.types import TrajectoryWithRew

    typed_trajectories = [
        TrajectoryWithRew(
            obs=traj.obs,
            acts=traj.acts,
            infos=traj.infos,
            terminal=traj.terminal,
            rews=traj.rews,
        )
        for traj in trajectories
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    serialize.save(path, typed_trajectories)


def save_demonstrations(path, save_format, recorder):
    if not recorder.trajectories:
        print("No demonstration steps were recorded.")
        return None

    total_steps = sum(len(traj.acts) for traj in recorder.trajectories)
    if save_format == "npz":
        save_npz(path, recorder.trajectories)
    else:
        save_huggingface_dataset(path, recorder.trajectories)

    print(
        f"Saved {len(recorder.trajectories)} trajectory/trajectories "
        f"({total_steps} steps) to {path}"
    )
    return path


def make_env_config(args):
    return {
        "gui": True,
        "render_mode": "human",
        "render_fps": args.render_fps,
        "env_name": "2d_checkpoint_exploration",
        "reward_mode": "coverage",
        "export_states": False,
        "export_string": "human",
        "max_steps": args.max_steps,
        "rule_max_steps": bool(args.rule_max_steps),
        "spawn_mode": args.spawn_mode,
        "spawn_index": args.spawn_index,
        "gui_reward_total": True,
        "gui_echo_distances": True,
        "gui_level": True,
        "gui_velocity": True,
        "gui_goal_ang": True,
        "gui_frames_remaining": False,
        "gui_draw_echo_points": True,
        "gui_draw_echo_vectors": True,
        "gui_draw_goal_points": True,
    }


def finish_or_discard_partial(recorder, args):
    if args.keep_incomplete or not args.rule_max_steps:
        return recorder.finish(terminal=False)
    recorder.discard_current()
    return None


def main():
    args = parse_args()
    demo_path = Path(args.demo_path) if args.demo_path else default_demo_path(args.save_format)
    recorder = None if args.no_record else HumanDemoRecorder()

    env = ExploreDrone(make_env_config(args))
    obs, _ = env.reset()
    if recorder is not None:
        recorder.start(obs)
        print(
            "Recording imitation demos. Action vector is [propulsion, rotation] "
            f"with float32 values clipped to [-1, 1]. Complete demos are "
            f"{args.max_steps} steps. Press r to reset; close the window to save."
        )

    env.render()
    run = True
    try:
        while run:
            should_run, should_reset = read_events()
            run = run and should_run
            if not run:
                break

            if should_reset:
                if recorder is not None:
                    finish_or_discard_partial(recorder, args)
                obs, _ = env.reset()
                if recorder is not None:
                    recorder.start(obs)
                env.render()
                continue

            action = pressed_to_action(list(pygame.key.get_pressed()))
            obs, reward, terminated, truncated, info = env.step(action=action)
            if recorder is not None:
                recorder.add_step(action, obs, reward, info)

            env.render()

            if terminated or truncated:
                if recorder is not None:
                    recorder.finish(terminal=True)
                obs, _ = env.reset()
                if recorder is not None:
                    recorder.start(obs)
                env.render()
    finally:
        try:
            if recorder is not None:
                finish_or_discard_partial(recorder, args)
                save_demonstrations(demo_path, args.save_format, recorder)
        finally:
            env.close()


if __name__ == "__main__":
    main()
