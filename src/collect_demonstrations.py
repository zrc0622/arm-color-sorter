from isaacsim import SimulationApp
headless = True
simulation_app = SimulationApp({"headless": headless})
from isaacsim.core.api import World

import argparse
import os
import re
import numpy as np

from env.class_taskEnv_Simple import taskEnv_Simple_SceneSetup
from env.class_taskEnv_Medium import taskEnv_Medium_SceneSetup
from controller.class_controller import ArmPickController

def flatten_observations(observations: dict, robot_name: str) -> np.ndarray:
    obs_parts = []
    robot_obs = observations[robot_name]
    obs_parts.append(robot_obs['joint_positions'])
    obs_parts.append(robot_obs['end_effector_position'])
    for cube_state in observations['cubes']:
        obs_parts.append(cube_state['position'])
        obs_parts.append(cube_state['orientation'])
        obs_parts.append(cube_state['target_position'])
    return np.concatenate(obs_parts).astype(np.float32)

def get_start_episode_num(save_dir: str) -> int:
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        return 0
    max_num = -1
    for filename in os.listdir(save_dir):
        match = re.match(r"(\d+)_.*\.npz", filename)
        if match:
            try:
                episode_num = int(match.group(1))
                if episode_num > max_num:
                    max_num = episode_num
            except ValueError:
                continue
    return max_num + 1

def collect_data(
    task_type="medium",
    save_dir="data/medium",
    num_episodes=5,
    max_steps_per_episode=5000,
):
    my_world = World(stage_units_in_meters=1.0)
    my_world.scene.add_default_ground_plane()

    if task_type == "simple":
        my_task = taskEnv_Simple_SceneSetup(name="env_armPick_simple")
    elif task_type == "medium":
        my_task = taskEnv_Medium_SceneSetup(name="env_armPick_medium")
    else:
        raise ValueError(f"Unknown task_type: {task_type}")

    my_world.add_task(my_task)
    my_world.reset()
    task_params = my_task.get_params()
    robot_name = task_params["robot_name"]["value"]
    my_franka = my_world.scene.get_object(robot_name)
    articulation_controller = my_franka.get_articulation_controller()

    start_episode_num = get_start_episode_num(save_dir)
    print(f"Start collecting from episode {start_episode_num}...")

    expert_controller = ArmPickController(
        name="expert_controller",
        gripper=my_franka.gripper,
        articulation=my_franka,
        picking_order_cube_names=my_task.get_cube_names(),
        robot_observation_name=robot_name,
        cube_size=my_task._cube_scale_sim,
        base_target_positions=my_task._target_positions_sim
    )

    for i in range(start_episode_num, start_episode_num + num_episodes):
        episode_observations = []
        episode_actions = []
        episode_expert_actions = []
        episode_dones = []

        print(f"--- Collecting episode {i}/{start_episode_num + num_episodes - 1} ---")
        my_world.stop()
        my_world.reset()
        expert_controller.reset()
        my_task.reset()
        my_task.post_reset()
        for _ in range(4): my_world.step(render=not headless)
        my_world.play()

        for step in range(max_steps_per_episode):
            if not my_world.is_playing():
                break
            raw_observations = my_task.get_observations()
            expert_action_intent = expert_controller.forward(observations=raw_observations)
            articulation_controller.apply_action(expert_action_intent)
            my_world.step(render=not headless)
            current_joint_positions = my_franka.get_joint_positions()
            flat_obs = flatten_observations(raw_observations, robot_name)
            action_to_save = current_joint_positions.astype(np.float32)
            if expert_action_intent.joint_positions[0] is None:
                expert_action_to_save = current_joint_positions.astype(np.float32)[:7]
            else:
                expert_action_to_save = np.array(expert_action_intent.joint_positions, dtype=np.float32)
            is_episode_done = expert_controller.is_done()
            episode_observations.append(flat_obs)
            episode_actions.append(action_to_save)
            episode_expert_actions.append(expert_action_to_save)
            episode_dones.append(is_episode_done)
            if is_episode_done:
                print(f"Episode finished in {step+1} steps.")
                break
        else:
            print("Episode timed out.")

        episode_length = len(episode_observations)
        if episode_length > 0 and my_task.is_success():
            filename = f"{i}_{episode_length}.npz"
            save_path = os.path.join(save_dir, filename)
            np.savez_compressed(
                save_path,
                observation=np.array(episode_observations),
                action=np.array(episode_actions),
                expert_action=np.array(episode_expert_actions),
                done=np.array(episode_dones)
            )
            print(f"Saved: {save_path}")

    print("Data collection complete.")
    simulation_app.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['simple', 'medium'], default='medium', help='任务类型: simple 或 medium')
    parser.add_argument('--save_dir', type=str, default='data', help='保存数据的目录')
    parser.add_argument('--num_episodes', type=int, default=5, help='采集episode数量')
    parser.add_argument('--max_steps', type=int, default=5000, help='每个episode最大步数')
    args = parser.parse_args()

    if args.save_dir is None:
        save_dir = f"data/{args.task}"
    else:
        save_dir = args.save_dir

    collect_data(
        task_type=args.task,
        save_dir=save_dir,
        num_episodes=args.num_episodes,
        max_steps_per_episode=args.max_steps
    )

if __name__ == "__main__":
    main()