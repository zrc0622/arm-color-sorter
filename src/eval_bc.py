from isaacsim import SimulationApp
headless = False
simulation_app = SimulationApp({"headless": headless})
from isaacsim.core.api import World
from isaacsim.core.utils.types import ArticulationAction

import argparse
import os
import re
import torch
import numpy as np
from collections import deque

from env.class_taskEnv_Simple import taskEnv_Simple_SceneSetup
from env.class_taskEnv_Medium import taskEnv_Medium_SceneSetup

# 导入策略
from train_bc import BehavioralCloningPolicy
from train_bc import AttentionBCPolicy

def flatten_observations(observations: dict, robot_name: str) -> np.ndarray:
    """将观察字典扁平化为单个numpy数组。"""
    obs_parts = []
    robot_obs = observations[robot_name]
    obs_parts.append(robot_obs['joint_positions'])
    obs_parts.append(robot_obs['end_effector_position'])
    for cube_state in observations['cubes']:
        obs_parts.append(cube_state['position'])
        obs_parts.append(cube_state['orientation'])
        obs_parts.append(cube_state['target_position'])
    return np.concatenate(obs_parts).astype(np.float32)

def extract_context_length(model_path: str) -> int:
    """从模型路径中提取上下文长度（如 bc_policy_attn_50.pth -> 50）。"""
    filename = os.path.basename(model_path)
    match = re.search(r'attn[_\-](\d+)', filename)
    if match:
        return int(match.group(-1))
    # 默认值
    return 50

def evaluate_mlp(
    my_world, my_task, robot_name, articulation_controller,
    num_episodes=5, max_steps_per_episode=5000, model_path="models/bc_policy.pth"
):
    if not os.path.exists(model_path):
        print(f"错误: 模型文件未找到 '{model_path}'。请检查路径或先运行训练脚本。")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    temp_obs = my_task.get_observations()
    obs_dim = flatten_observations(temp_obs, robot_name).shape[0]
    action_dim = 9

    policy = BehavioralCloningPolicy(obs_dim, action_dim).to(device)
    policy.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    policy.eval()
    print(f"成功从 '{model_path}' 加载MLP策略模型。")

    success_count = 0
    for i in range(num_episodes):
        print(f"--- 开始第 {i+1}/{num_episodes} 轮评估 ---")
        my_world.stop()
        my_world.reset()
        my_task.reset()
        my_task.post_reset()
        for _ in range(4): my_world.step(render=not headless)
        my_world.play()
        for step in range(max_steps_per_episode):
            if not my_world.is_playing():
                print("评估被用户手动停止。")
                break
            raw_observations = my_task.get_observations()
            flat_obs = flatten_observations(raw_observations, robot_name)
            with torch.no_grad():
                obs_tensor = torch.from_numpy(flat_obs).unsqueeze(0).to(device)
                network_output = policy(obs_tensor).squeeze(0).cpu().numpy()
            target_full_joint_positions = network_output
            if target_full_joint_positions[-1] < 0.032:
                target_full_joint_positions[7:] = target_full_joint_positions[7:] / 1.2
            robot_joint_positions = target_full_joint_positions
            articulation_controller.apply_action(
                ArticulationAction(joint_positions=robot_joint_positions)
            )
            my_world.step(render=not headless)
            if my_task.is_done():
                print(f"任务在本轮第 {step+1} 步结束！")
                for _ in range(120): my_world.step(render=not headless)
                break
        else:
            print("本轮评估超时。")
        if my_task.is_success():
            print(f"任务在本轮成功！")
            success_count += 1
    print("\n--- 所有评估轮次已完成。 ---")
    success_rate = (success_count / num_episodes) * 100
    print(f"\n评估总结:")
    print(f"总轮数: {num_episodes}")
    print(f"成功轮数: {success_count}")
    print(f"成功率: {success_rate:.2f}%")
    print("即将关闭程序。")

def evaluate_attn(
    my_world, my_task, robot_name, articulation_controller,
    num_episodes=5, max_steps_per_episode=5000, model_path="models/bc_policy_attn_50.pth"
):
    if not os.path.exists(model_path):
        print(f"错误: 在 '{model_path}' 未找到模型文件。请先运行训练脚本。")
        return

    context_length = extract_context_length(model_path)
    print(f"从模型路径解析的 CONTEXT_LENGTH: {context_length}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    temp_obs = my_task.get_observations()
    obs_dim = flatten_observations(temp_obs, robot_name).shape[0]
    action_dim = 9

    policy = AttentionBCPolicy(obs_dim, action_dim, max_context_length=context_length).to(device)
    policy.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    policy.eval()
    print(f"成功从 '{model_path}' 加载Attention策略模型。")

    success_count = 0
    for i in range(num_episodes):
        print(f"--- 开始第 {i+1}/{num_episodes} 轮评估 ---")
        my_world.stop()
        my_world.reset()
        my_task.reset()
        my_task.post_reset()
        for _ in range(4): my_world.step(render=not headless)
        obs_history = deque(maxlen=context_length)
        for _ in range(context_length):
            obs_history.append(np.zeros(obs_dim, dtype=np.float32))
        my_world.play()
        for step in range(max_steps_per_episode):
            if not my_world.is_playing():
                print("评估被用户手动停止。")
                break
            raw_observations = my_task.get_observations()
            flat_obs = flatten_observations(raw_observations, robot_name)
            obs_history.append(flat_obs)
            with torch.no_grad():
                obs_sequence_np = np.array(obs_history)
                num_real_obs = min(step + 1, context_length)
                num_padding = context_length - num_real_obs
                mask_np = np.array([True] * num_padding + [False] * num_real_obs, dtype=bool)
                obs_tensor = torch.from_numpy(obs_sequence_np).unsqueeze(0).to(device)
                mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).to(device)
                network_output = policy(obs_tensor, mask_tensor).squeeze(0).cpu().numpy()
            target_full_joint_positions = network_output
            if target_full_joint_positions[-1] < 0.032:
                target_full_joint_positions[7:] = target_full_joint_positions[7:] / 1.1
            robot_joint_positions = target_full_joint_positions
            articulation_controller.apply_action(
                ArticulationAction(joint_positions=robot_joint_positions)
            )
            my_world.step(render=not headless)
            if my_task.is_done():
                print(f"任务在本轮第 {step+1} 步结束！")
                for _ in range(120): my_world.step(render=not headless)
                break
        else:
            print("本轮评估超时。")
        if my_task.is_success():
            print(f"任务在本轮成功！")
            success_count += 1
    print("\n--- 所有评估轮次已完成。 ---")
    success_rate = (success_count / num_episodes) * 100
    print(f"\n评估总结:")
    print(f"总轮数: {num_episodes}")
    print(f"成功轮数: {success_count}")
    print(f"成功率: {success_rate:.2f}%")
    print("即将关闭程序。")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['mlp', 'attn'], default='mlp', help='选择模型类型: mlp 或 attn')
    parser.add_argument('--task', choices=['simple', 'medium'], default='medium', help='任务类型: simple 或 medium')
    parser.add_argument('--model_path', type=str, default=None, help='模型文件路径')
    parser.add_argument('--num_episodes', type=int, default=10, help='评估轮数')
    parser.add_argument('--max_steps', type=int, default=4000, help='每轮最大步数')
    args = parser.parse_args()

    task = args.task
    # 默认模型路径
    if args.model_path is None:
        if args.model == 'mlp':
            model_path = f"models/bc_policy_{task}.pth"
        else:
            model_path = f"models/bc_policy_attn_50_{task}.pth"
    else:
        model_path = args.model_path

    my_world = World(stage_units_in_meters=1.0)
    my_world.scene.add_default_ground_plane()

    if task == "simple":
        my_task = taskEnv_Simple_SceneSetup(name="env_armPick_simple")
    elif task == "medium":
        my_task = taskEnv_Medium_SceneSetup(name="env_armPick_simple")
    else:
        raise ValueError(f"未知的 task: {task}")

    my_world.add_task(my_task)
    my_world.reset()
    task_params = my_task.get_params()
    robot_name = task_params["robot_name"]["value"]
    my_franka = my_world.scene.get_object(robot_name)
    articulation_controller = my_franka.get_articulation_controller()

    if args.model == 'mlp':
        evaluate_mlp(
            my_world, my_task, robot_name, articulation_controller,
            num_episodes=args.num_episodes,
            max_steps_per_episode=args.max_steps,
            model_path=model_path,
        )
    else:
        evaluate_attn(
            my_world, my_task, robot_name, articulation_controller,
            num_episodes=args.num_episodes,
            max_steps_per_episode=args.max_steps,
            model_path=model_path,
        )
    simulation_app.close()

if __name__ == "__main__":
    main()