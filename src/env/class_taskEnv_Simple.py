import numpy as np
import carb

from isaacsim.core.api.tasks import BaseTask
from isaacsim.core.api.scenes import Scene
from isaacsim.core.api.objects import DynamicCuboid
from isaacsim.core.utils.prims import is_prim_path_valid
from isaacsim.core.utils.string import find_unique_string_name
from isaacsim.core.utils.stage import get_stage_units

class taskEnv_Simple_SceneSetup(BaseTask):
    """
    简单难度的方块分类任务环境。
    三个方块（红、绿、蓝）总是在固定的三角形位置上生成。
    """
    def __init__(self, name="task_arm_pickplace_simple"):
        super().__init__(name, offset=None)
        self._cube_num = 3
        self.max_episode_length = 5000
        self._steps = 0
        self._cubes = []
        self._cube_colors_indices = []
        self._robot = None
        self._task_objects = {}
        self._cube_scale = np.array([0.05, 0.05, 0.05])
        self._target_positions = np.array([
            [0.35, -0.25, self._cube_scale[2]/2],
            [0.5, -0.25, self._cube_scale[2]/2],
            [0.65, -0.25, self._cube_scale[2]/2]
        ])
        self._target_colors = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ])
        z_height = self._cube_scale[2] / 2
        self._initial_cube_positions = np.array([
            [0.5, 0.35, z_height],
            [0.4, 0.15, z_height],
            [0.6, 0.15, z_height]
        ])
        self._initial_cube_orientation = np.array([1.0, 0.0, 0.0, 0.0])

    def set_up_scene(self, scene: Scene) -> None:
        super().set_up_scene(scene)
        self._cube_scale_sim = self._cube_scale / get_stage_units()
        self._target_positions_sim = self._target_positions / get_stage_units()
        self._initial_cube_positions_sim = self._initial_cube_positions / get_stage_units()
        for i in range(self._cube_num):
            color_idx = i
            position = self._initial_cube_positions_sim[i]
            orientation = self._initial_cube_orientation
            cube_prim_path = find_unique_string_name(f"/World/Cube_{i}", lambda x: not is_prim_path_valid(x))
            cube_name = find_unique_string_name(f"cube_{i}", lambda x: not scene.object_exists(x))
            cube = scene.add(
                DynamicCuboid(
                    name=cube_name,
                    prim_path=cube_prim_path,
                    position=position,
                    orientation=orientation,
                    scale=self._cube_scale_sim,
                    size=1.0,
                    color=self._target_colors[color_idx],
                )
            )
            self._cubes.append(cube)
            self._cube_colors_indices.append(color_idx)
            self._task_objects[cube.name] = cube
        try:
            from isaacsim.robot.manipulators.examples.franka import Franka
            self._robot = scene.add(Franka(prim_path="/World/Franka", name="myfranka"))
            self._task_objects[self._robot.name] = self._robot
        except Exception as e:
            carb.log_error(f"Failed to load Franka robot: {e}")
        print(f"创建了 {len(self._cubes)} 个方块，位于固定的三角形位置。")

    def get_observations(self) -> dict:
        observations = {}
        if self._robot:
            joints_state = self._robot.get_joints_state()
            observations[self._robot.name] = {
                "joint_positions": joints_state.positions,
                "end_effector_position": self._robot.end_effector.get_world_pose()[0],
            }
        cube_states = []
        for i, cube in enumerate(self._cubes):
            cube_pos, cube_orn = cube.get_world_pose()
            cube_state = {
                "name": cube.name,
                "position": cube_pos,
                "orientation": cube_orn,
                "color_idx": self._cube_colors_indices[i],
                "target_position": self._target_positions_sim[self._cube_colors_indices[i]]
            }
            cube_states.append(cube_state)
        observations["cubes"] = sorted(cube_states, key=lambda x: x['name'])
        return observations

    def reset(self) -> None:
        self._steps = 0
        for i, cube in enumerate(self._cubes):
            position = self._initial_cube_positions_sim[i]
            orientation = self._initial_cube_orientation
            cube.set_world_pose(position=position, orientation=orientation)
            cube.set_linear_velocity(np.zeros(3))
            cube.set_angular_velocity(np.zeros(3))

    def post_reset(self) -> None:
        if self._robot:
            self._robot.gripper.set_joint_positions(self._robot.gripper.joint_opened_positions)
        self._steps = 0

    def is_done(self) -> bool:
        self._steps += 1
        if self._steps >= self.max_episode_length:
            return True
        success_threshold = 0.05 / get_stage_units()
        num_succeeded = 0
        obs = self.get_observations()
        for cube_state in obs["cubes"]:
            dist = np.linalg.norm(cube_state["position"] - cube_state["target_position"])
            if dist < success_threshold:
                num_succeeded += 1
        return num_succeeded == self._cube_num

    def is_success(self) -> bool:
        success_threshold = 0.05 / get_stage_units()
        num_succeeded = 0
        obs = self.get_observations()
        for cube_state in obs["cubes"]:
            dist = np.linalg.norm(cube_state["position"] - cube_state["target_position"])
            if dist < success_threshold:
                num_succeeded += 1
        return num_succeeded == self._cube_num

    def compute_reward(self, observations) -> float:
        reward = 0.0
        for cube_state in observations["cubes"]:
            dist_to_target = np.linalg.norm(cube_state["position"] - cube_state["target_position"])
            reward -= dist_to_target
        return reward

    def get_params(self) -> dict:
        params = {}
        if self._robot:
            params["robot_name"] = {"value": self._robot.name, "modifiable": False}
        return params
        
    def get_cube_names(self):
        return [cube.name for cube in self._cubes]