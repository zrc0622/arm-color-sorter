import typing
import numpy as np
from isaacsim.core.api.controllers import BaseController
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.manipulators.examples.franka.controllers.stacking_controller import StackingController
from isaacsim.robot.manipulators.grippers import ParallelGripper
from isaacsim.core.prims import SingleArticulation as Articulation
from isaacsim.robot.manipulators.examples.franka.controllers.pick_place_controller import PickPlaceController
from isaacsim.robot.manipulators.controllers import pick_place_controller
from isaacsim.robot.manipulators.controllers import stacking_controller

class ArmPickController(BaseController):
    def __init__(
        self,
        name: str,
        gripper: ParallelGripper,
        articulation: Articulation,
        picking_order_cube_names: typing.List[str],
        robot_observation_name: str,
        cube_size: np.ndarray,
        base_target_positions: np.ndarray,
    ) -> None:
        super().__init__(name=name)
        self._pick_place_controller = PickPlaceController(
            name="pick_place_controller",
            gripper=gripper,
            robot_articulation=articulation)
        self._picking_order_cube_names = picking_order_cube_names
        self._robot_observation_name = robot_observation_name
        self._cube_size = cube_size
        self._base_target_positions = base_target_positions
        self._current_cube_numth = 0    
        self._current_height = [0.0] * 3
        self._last_completed_cube_numth = -1
        self._current_cube_time = 0

    def forward(
        self,
        observations: dict,
        end_effector_orientation: typing.Optional[np.ndarray] = None,
        end_effector_offset: typing.Optional[np.ndarray] = None,
    ) -> ArticulationAction:
        # 检查是否所有方块都已处理完成
        if self._current_cube_numth >= len(self._picking_order_cube_names):
            joint_positions = observations[self._robot_observation_name]['joint_positions']
            return ArticulationAction(joint_positions=[None] * joint_positions.shape[0])

        # 获取当前方块的名称和数据
        current_cube_name = self._picking_order_cube_names[self._current_cube_numth]
        current_cube_data = None
        for cube in observations.get("cubes", []):
            if cube["name"] == current_cube_name:
                current_cube_data = cube
                break
        if current_cube_data is None:
            print(f"警告: 在观察数据中找不到 {current_cube_name} 的信息。")
            joint_positions = observations[self._robot_observation_name]['joint_positions']
            return ArticulationAction(joint_positions=[None] * joint_positions.shape[0])

        color_idx = current_cube_data['color_idx']
        cube_current_position = current_cube_data['position']
        placing_target_position = self._base_target_positions[color_idx].copy()
        placing_target_position[2] += self._current_height[color_idx]

        robot_current_joint_position = observations[self._robot_observation_name]['joint_positions']
        actions = self._pick_place_controller.forward(
            picking_position=cube_current_position, 
            placing_position=placing_target_position,
            current_joint_positions=robot_current_joint_position,
            end_effector_orientation=end_effector_orientation,
            end_effector_offset=end_effector_offset,
        )

        if self._pick_place_controller.is_done():
            print(f"专家控制器完成放置方块 {self._current_cube_numth} (颜色索引 {color_idx})")
            self._current_height[color_idx] += self._cube_size[2]
            self._last_completed_cube_numth = self._current_cube_numth
            self._current_cube_numth += 1
            self._pick_place_controller.reset()
            self._current_cube_time = 0
            
        return actions

    def reset(self, picking_order_cube_names: typing.Optional[typing.List[str]] = None) -> None:
        super().reset()
        if picking_order_cube_names is not None:
            self._picking_order_cube_names = picking_order_cube_names
        self._current_cube_numth = 0
        self._current_height = [0.0] * 3
        self._last_completed_cube_numth = -1
        self._current_cube_time = 0
        if hasattr(self, '_pick_place_controller'):
            self._pick_place_controller.reset()

    def is_done(self) -> bool:
        return self._current_cube_numth >= len(self._picking_order_cube_names)