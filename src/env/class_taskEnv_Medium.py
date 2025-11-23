# class_taskEnv_Medium_SceneSetup.py
# Medium难度的方块分类任务环境。

import numpy as np
import carb

from isaacsim.core.api.tasks import BaseTask
from isaacsim.core.api.scenes import Scene
from isaacsim.core.api.objects import DynamicCuboid
from isaacsim.core.utils.prims import is_prim_path_valid
from isaacsim.core.utils.string import find_unique_string_name
from isaacsim.core.utils.stage import get_stage_units

# 导入Simple环境基类
from .class_taskEnv_Simple import taskEnv_Simple_SceneSetup

class taskEnv_Medium_SceneSetup(taskEnv_Simple_SceneSetup):
    """
    Medium难度的方块分类任务环境。
    - 三个方块（红、绿、蓝）总是在固定的三角形位置周围随机生成。
    """
    def __init__(self, name="task_arm_pickplace_medium"):
        super().__init__(name)
        # Medium难度新增参数
        self._spawn_radius = 0.1

    def _get_random_position(self, center: np.ndarray, radius: float) -> np.ndarray:
        """
        在给定的中心点周围的 x-y 平面上随机生成一个位置。
        z坐标保持不变 (即方块高度的一半)。
        """
        angle = np.random.uniform(0, 2 * np.pi)
        dist = np.random.uniform(0, radius)
        offset_x = dist * np.cos(angle)
        offset_y = dist * np.sin(angle)
        new_pos = center.copy()
        new_pos[0] += offset_x
        new_pos[1] += offset_y
        return new_pos

    def set_up_scene(self, scene: Scene) -> None:
        super().set_up_scene(scene)
        # 重写方块初始位置为随机
        self._spawn_radius_sim = self._spawn_radius / get_stage_units()
        for i, cube in enumerate(self._cubes):
            spawn_center = self._initial_cube_positions_sim[i]
            position = self._get_random_position(spawn_center, self._spawn_radius_sim)
            orientation = self._initial_cube_orientation
            cube.set_world_pose(position=position, orientation=orientation)
            cube.set_linear_velocity(np.zeros(3))
            cube.set_angular_velocity(np.zeros(3))
        print(f"创建了 {len(self._cubes)} 个方块，位于固定的三角形位置周围的随机位置。")

    def reset(self) -> None:
        self._steps = 0
        for i, cube in enumerate(self._cubes):
            spawn_center = self._initial_cube_positions_sim[i]
            position = self._get_random_position(spawn_center, self._spawn_radius_sim)
            orientation = self._initial_cube_orientation
            cube.set_world_pose(position=position, orientation=orientation)
            cube.set_linear_velocity(np.zeros(3))
            cube.set_angular_velocity(np.zeros(3))