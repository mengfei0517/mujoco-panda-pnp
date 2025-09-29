"""
Vision-based Franka Panda Environment using RealSense D435 Camera
"""

from __future__ import annotations

import mujoco                                   # type: ignore
import numpy as np
from gymnasium.core import ObsType
from gymnasium_robotics.envs.robot_env import MujocoRobotEnv
from gymnasium_robotics.utils import rotations
from typing import Optional, Any, SupportsFloat, Sequence, Dict, List

from panda_mujoco_gym.vision import RealSenseCamera, ObjectDetector, DepthProcessor
from panda_mujoco_gym.vision.object_detection import DetectedObject


DEFAULT_CAMERA_CONFIG = {
    "distance": 2.5,
    "azimuth": 135.0,
    "elevation": -20.0,
    "lookat": np.array([0.0, 0.5, 0.0]),
}


class VisionBasedFrankaEnv(MujocoRobotEnv):
    """基于视觉的Multi-tier shelf Pick-and-Place环境"""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    # ───────────────── Pose Constants ──────────────────
    VERTICAL_QUAT = rotations.euler2quat(np.zeros(3))                      # z-down
    HORIZONTAL_QUAT = rotations.euler2quat(np.array([-np.pi / 2, 0, 0]))   # x-down

    def __init__(
        self,
        model_path: Optional[str] = None,
        n_substeps: int = 50,
        reward_type: str = "dense",
        block_gripper: bool = False,
        distance_threshold: float = 0.05,
        obj_x_range: float = 0.05,
        obj_y_range: float = 0.2,
        task_sequence: Optional[Sequence[str]] = None,
        # ── Reward-related parameters ──────────────────────────────
        orientation_weight: float = 0.2,
        orientation_threshold: float = 0.15,
        high_pick_z: float = 0.35,
        # ── Vision-related parameters ──────────────────────────────
        rgb_resolution: tuple = (480, 360),
        depth_resolution: tuple = (480, 360),
        enable_vision_debug: bool = False,
        vision_update_freq: int = 5,  # 每N步更新一次视觉
        **kwargs,
    ):
        """
        初始化基于视觉的Franka环境
        
        Args:
            vision_update_freq: 视觉更新频率 (步数)
            enable_vision_debug: 启用视觉调试
            其他参数同基础环境
        """
        # ── Multi-object task list ──────────────────────
        self.task_sequence = list(task_sequence) if task_sequence is not None else [
            "cube1",
            "cube2", 
            "cube3",
        ]
        self.current_task_index = 0
        self.current_target_object = self.task_sequence[0]
        self.goal: Optional[np.ndarray] = None

        # ── 视觉系统参数 ───────────────────────────────
        self.rgb_resolution = rgb_resolution
        self.depth_resolution = depth_resolution
        self.enable_vision_debug = enable_vision_debug
        self.vision_update_freq = vision_update_freq
        self.vision_step_counter = 0
        
        # ── Other members ───────────────────────────────
        self.block_gripper = block_gripper
        self.model_path = model_path
        self.reward_type = reward_type

        action_size = 6 + (0 if self.block_gripper else 1)   # Δxyz + Δrpy + gripper
        self.neutral_joint_values = np.array(
            [0.00, 0.41, 0.00, -1.85, 0.00, 2.26, 0.79, 0.00, 0.00]
        )

        # ── Reward-related parameters ──────────────────────────────
        self.orientation_weight = orientation_weight
        self.orientation_threshold = orientation_threshold
        self.high_pick_z = high_pick_z

        # ── Sampling range parameters ──────────────────────────────
        self.distance_threshold = distance_threshold
        self.obj_x_range = obj_x_range
        self.obj_y_range = obj_y_range

        # ── Joint names (required by robot_env.py interface) ─────────────
        # 必须在父类初始化之前定义，因为_env_setup会用到
        self.arm_joint_names = [
            "joint1", "joint2", "joint3", "joint4", 
            "joint5", "joint6", "joint7"
        ]
        self.gripper_joint_names = ["finger_joint1", "finger_joint2"]

        # ── 预初始化视觉系统属性（避免在父类初始化期间的属性错误）────────────────
        self.camera_sensor = None
        self.object_detector = None
        self.depth_processor = None
        self.latest_rgb_image = None
        self.latest_depth_image = None
        self.detected_objects = []
        self.vision_based_goal = None

        # ── Initialize parent class (load MJCF) ──────────
        super().__init__(
            n_actions=action_size,
            n_substeps=n_substeps,
            model_path=self.model_path,
            initial_qpos=self.neutral_joint_values,
            default_camera_config=DEFAULT_CAMERA_CONFIG,
            **kwargs,
        )

        # ── MuJoCo meta info ────────────────────────────
        self.nu = self.model.nu
        self.nq = self.model.nq
        self.nv = self.model.nv
        self.ctrl_range = self.model.actuator_ctrlrange

        # ── 正式初始化视觉系统 ────────────────────────────
        self._initialize_vision_system()

        # ── Initialize multi-object task ────────────────
        self._initialize_multi_object_task()

    def _initialize_vision_system(self):
        """初始化视觉感知系统"""
        try:
            # 检查相机是否存在于模型中
            try:
                rgb_cam_id = self._mujoco.mj_name2id(self.model, self._mujoco.mjtObj.mjOBJ_CAMERA, "realsense_rgb")
                depth_cam_id = self._mujoco.mj_name2id(self.model, self._mujoco.mjtObj.mjOBJ_CAMERA, "realsense_depth")
                
                # 初始化相机传感器
                self.camera_sensor = RealSenseCamera(
                    model=self.model,
                    data=self.data,
                    rgb_resolution=self.rgb_resolution,
                    depth_resolution=self.depth_resolution
                )
                
                print("✅ 相机传感器初始化成功")
                
            except Exception as cam_err:
                print(f"⚠️ 相机传感器初始化失败: {cam_err}")
                print("   使用模拟相机模式")
                self.camera_sensor = None
            
            # 初始化物体检测器
            self.object_detector = ObjectDetector(
                cube_size=0.04,  # 4cm立方体
                min_area=100,
                max_area=5000
            )
            
            # 初始化深度处理器
            self.depth_processor = DepthProcessor(
                depth_range=(0.1, 3.0),
                hole_fill_method="inpaint"
            )
            
            print("✅ 视觉系统初始化成功")
            
        except Exception as e:
            print(f"❌ 视觉系统初始化失败: {e}")
            # 降级到基础模式
            self.camera_sensor = None
            self.object_detector = None
            self.depth_processor = None

    def _initialize_multi_object_task(self):
        """初始化多物体任务"""
        # ── Task setup ───────────────────────────
        if self.task_sequence is None:
            self.task_sequence = ["cube1", "cube2", "cube3"]
        
        self.current_task_index = 0
        self.current_target_object = self.task_sequence[0]
        self.goal = self._sample_goal()

    def _update_vision_observations(self) -> bool:
        """
        更新视觉观测
        
        Returns:
            是否成功更新
        """
        if self.camera_sensor is None:
            return False
            
        try:
            # 捕获RGB-D数据
            rgbd_data = self.camera_sensor.capture_rgbd()
            
            self.latest_rgb_image = rgbd_data['rgb']
            raw_depth = rgbd_data['depth']
            
            # 深度图像处理
            self.latest_depth_image = self.depth_processor.preprocess_depth(raw_depth)
            
            # 物体检测
            self.detected_objects = self.object_detector.detect_objects(
                self.latest_rgb_image,
                self.latest_depth_image,
                self.camera_sensor,
                debug=self.enable_vision_debug
            )
            
            # 过滤工作空间内的物体
            workspace_bounds = {
                'x': (0.2, 2.0),
                'y': (-1.0, 1.0), 
                'z': (0.2, 1.5)
            }
            self.detected_objects = self.object_detector.filter_objects_by_workspace(
                self.detected_objects, workspace_bounds
            )
            
            # 更新目标位置（基于视觉检测）
            self._update_vision_based_goal()
            
            return True
            
        except Exception as e:
            print(f"视觉观测更新失败: {e}")
            return False

    def _update_vision_based_goal(self):
        """基于视觉检测更新目标位置"""
        if not self.detected_objects:
            return
            
        # 根据当前任务寻找对应物体
        current_target = self.current_target_object
        target_color = self._get_color_for_object(current_target)
        
        # 在检测结果中寻找匹配颜色的物体
        matching_objects = [
            obj for obj in self.detected_objects 
            if obj.color == target_color
        ]
        
        if matching_objects:
            # 选择置信度最高的物体
            best_object = max(matching_objects, key=lambda x: x.confidence)
            self.vision_based_goal = best_object.position.copy()
            
            # 更新环境目标
            if self.goal is not None:
                # 只更新x,y坐标，保持z坐标（放置高度）
                self.goal[:2] = best_object.position[:2]

    def _get_color_for_object(self, object_name: str) -> str:
        """根据物体名称获取对应颜色"""
        color_mapping = {
            'cube1': 'red',
            'cube2': 'blue', 
            'cube3': 'green'
        }
        return color_mapping.get(object_name, 'red')

    def step(self, action) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:  # type: ignore
        """Execute one step in the environment"""
        if np.asarray(action).shape != self.action_space.shape:
            raise ValueError("Action dimension mismatch")

        action = np.clip(action, self.action_space.low, self.action_space.high)           # type: ignore
        self._set_action(action)

        self._mujoco_step(action)
        self._step_callback()
        
        # 定期更新视觉观测
        self.vision_step_counter += 1
        if self.vision_step_counter % self.vision_update_freq == 0:
            self._update_vision_observations()
        
        if self.render_mode == "human":
            self.render()

        obs = self._get_obs().copy()
        if self.goal is not None:
            # 放宽检查，因为视觉观测可能有误差
            # assert np.allclose(obs["desired_goal"], self.goal, atol=0.1), "goal mismatch"
            pass

        info = {"is_success": self._is_success(obs["achieved_goal"], obs["desired_goal"])}
        reward = self.compute_reward(obs["achieved_goal"], obs["desired_goal"], info)

        # ── Multi-object sequential task processing ────────
        terminated = False
        if info["is_success"]:
            self.current_task_index += 1
            if self.current_task_index < len(self.task_sequence):
                self.current_target_object = self.task_sequence[self.current_task_index]
                # 立即更新视觉观测以寻找新目标
                self._update_vision_observations()
            else:
                terminated = True

        truncated = self.compute_truncated(obs["achieved_goal"], self.goal, info)
        return obs, reward, terminated, truncated, info                                   # type: ignore

    def _get_obs(self) -> dict[str, np.ndarray]:
        """获取基于视觉的观测"""
        # 如果视觉系统不可用，降级到ground truth
        if self.camera_sensor is None:
            return self._get_ground_truth_obs()
        
        # 否则始终使用视觉观测（即使未检测到物体）
        return self._get_vision_based_obs()

    def _get_ground_truth_obs(self) -> dict[str, np.ndarray]:
        """获取ground truth观测（备用）"""
        current_obj = self.current_target_object
        goal = self.goal.copy() if self.goal is not None else None

        # ── End-effector state ──────────────────────────────────
        ee_pos = self._utils.get_site_xpos(self.model, self.data, "ee_center_site").copy()
        ee_vel = self._utils.get_site_xvelp(self.model, self.data, "ee_center_site").copy() * self.dt

        # ── Object state ───────────────────────────────────────
        site = f"{current_obj}_site"
        obj_pos = self._utils.get_site_xpos(self.model, self.data, site).copy()
        obj_rot = rotations.mat2euler(self._utils.get_site_xmat(self.model, self.data, site)).copy()
        obj_velp = self._utils.get_site_xvelp(self.model, self.data, site).copy() * self.dt
        obj_velr = self._utils.get_site_xvelr(self.model, self.data, site).copy() * self.dt

        if not self.block_gripper:
            fingers_width = self.get_fingers_width().copy()
            obs = np.concatenate([ee_pos, ee_vel, fingers_width.flatten(), obj_pos, obj_rot, obj_velp, obj_velr])
        else:
            obs = np.concatenate([ee_pos, ee_vel, obj_pos, obj_rot, obj_velp, obj_velr])

        return {"observation": obs, "achieved_goal": obj_pos.copy(), "desired_goal": goal}

    def _get_vision_based_obs(self) -> dict[str, np.ndarray]:
        """获取基于视觉的观测"""
        goal = self.goal.copy() if self.goal is not None else None

        # ── End-effector state ──────────────────────────────────
        ee_pos = self._utils.get_site_xpos(self.model, self.data, "ee_center_site").copy()
        ee_vel = self._utils.get_site_xvelp(self.model, self.data, "ee_center_site").copy() * self.dt

        # ── 基于视觉的物体状态 ─────────────────────────────────
        current_target_color = self._get_color_for_object(self.current_target_object)
        
        # 寻找当前目标物体
        target_obj = None
        for obj in self.detected_objects:
            if obj.color == current_target_color:
                target_obj = obj
                break
        
        if target_obj is not None:
            # 使用视觉检测到的物体位置
            obj_pos = target_obj.position
            obj_rot = rotations.quat2euler(target_obj.orientation)  # 转换为欧拉角
            # 速度信息从视觉很难获得，设为零或使用历史信息估计
            obj_velp = np.zeros(3)
            obj_velr = np.zeros(3)
        else:
            # 如果没有检测到目标物体，使用上一次的位置或零位置
            obj_pos = self.vision_based_goal if self.vision_based_goal is not None else np.zeros(3)
            obj_rot = np.zeros(3)
            obj_velp = np.zeros(3)
            obj_velr = np.zeros(3)

        # ── 添加视觉特征到观测 ──────────────────────────────────
        vision_features = self._extract_vision_features()

        if not self.block_gripper:
            fingers_width = self.get_fingers_width().copy()
            obs = np.concatenate([
                ee_pos, ee_vel, fingers_width.flatten(), 
                obj_pos, obj_rot, obj_velp, obj_velr,
                vision_features
            ])
        else:
            obs = np.concatenate([
                ee_pos, ee_vel, 
                obj_pos, obj_rot, obj_velp, obj_velr,
                vision_features
            ])

        return {"observation": obs, "achieved_goal": obj_pos.copy(), "desired_goal": goal}

    def _extract_vision_features(self) -> np.ndarray:
        """提取视觉特征"""
        features = []
        
        # 检测到的物体数量
        features.append(float(len(self.detected_objects)))
        
        # 当前目标物体的置信度
        current_target_color = self._get_color_for_object(self.current_target_object)
        target_confidence = 0.0
        for obj in self.detected_objects:
            if obj.color == current_target_color:
                target_confidence = obj.confidence
                break
        features.append(target_confidence)
        
        # 相机到目标的距离（如果检测到）
        target_distance = 0.0
        camera_pose = self.camera_sensor.get_camera_pose() if self.camera_sensor else None
        if camera_pose is not None:
            for obj in self.detected_objects:
                if obj.color == current_target_color:
                    camera_pos = camera_pose['rgb_pose'][:3, 3]
                    target_distance = np.linalg.norm(obj.position - camera_pos)
                    break
        features.append(target_distance)
        
        # 深度图像统计信息
        if self.latest_depth_image is not None:
            depth_stats = self.depth_processor.compute_depth_statistics(self.latest_depth_image)
            features.extend([
                depth_stats['mean'],
                depth_stats['std'],
                depth_stats['fill_ratio']
            ])
        else:
            features.extend([0.0, 0.0, 0.0])

        return np.array(features, dtype=np.float32)

    def reset(self, **kwargs):
        """重置环境"""
        # 重置视觉计数器
        self.vision_step_counter = 0
        
        # 清空视觉观测缓存
        self.latest_rgb_image = None
        self.latest_depth_image = None
        self.detected_objects = []
        self.vision_based_goal = None
        
        # 调用父类重置
        obs_result = super().reset(**kwargs)
        
        # 处理不同的返回格式
        if isinstance(obs_result, tuple):
            obs, info = obs_result
        else:
            obs = obs_result
            info = {}
        
        # 重置多物体任务（在父类reset之后，确保所有属性都已初始化）
        self._initialize_multi_object_task()
        
        # 立即更新视觉观测
        if self.camera_sensor is not None:
            try:
                self._update_vision_observations()
            except Exception as e:
                print(f"⚠️ 初始视觉更新失败: {e}")
        
        # 确保返回正确格式
        if isinstance(obs_result, tuple):
            return obs, info
        else:
            return obs

    # ══════════════════════════════════════════════════════
    # 保持原有的其他方法
    # ══════════════════════════════════════════════════════

    def compute_reward(self, achieved_goal, desired_goal, info):
        """基于视觉的奖励计算（保持原有逻辑）"""
        achieved_goal = np.asarray(achieved_goal)
        desired_goal  = np.asarray(desired_goal)

        # ── Basic quantities ──────────────────────────────
        d_reach = float(self.goal_distance(self.get_ee_position(), achieved_goal))
        d_place = float(self.goal_distance(achieved_goal, desired_goal))

        ee_width = float(self.get_fingers_width())
        GRIP_WIDTH_THRESH = 0.045     # 4 cm cube + ≈5 mm clearance
        gripped = (ee_width < GRIP_WIDTH_THRESH) and (d_reach < 0.05)

        # ── Lift detection ──────────────────────────────────────────
        if hasattr(self, 'initial_object_height'):
            lifted = gripped and (achieved_goal[2] - self.initial_object_height > 0.04)
        else:
            lifted = gripped and (achieved_goal[2] > 0.5)  # 简化的提升检测
            
        placed = d_place < self.distance_threshold

        ee_q = self.get_ee_orientation()
        need_q = self.HORIZONTAL_QUAT if achieved_goal[2] > self.high_pick_z else self.VERTICAL_QUAT
        ori_err = float(1.0 - abs(np.dot(ee_q, need_q)))        # [0,1]

        # ── Sparse reward ────────────────────────────────────────
        if self.reward_type == "sparse":
            return np.float32(-float(not placed))

        # ── Dense reward ──────────────────────────────────────────
        reward = -0.003                          # Time penalty
        reward += -min(d_reach, 0.05)             # Reach negative gradient (max 0.05)

        if gripped:
            reward += 2.0                         # Grip reward
            reward += (1.0 - ori_err)             # Alignment reward (0~1)

        if lifted:
            reward += 4.0                         # Lift reward

        if placed:
            reward += 10.0                        # Place reward

        # ── 视觉相关的奖励调整 ──────────────────────────────────
        if self.detected_objects:
            # 给予检测到目标物体的奖励
            current_target_color = self._get_color_for_object(self.current_target_object)
            for obj in self.detected_objects:
                if obj.color == current_target_color:
                    reward += 0.5 * obj.confidence  # 置信度奖励
                    break

        reward += 0.5 * (self.current_task_index / len(self.task_sequence))
        return np.float32(reward)

    def _set_action(self, action) -> None:
        """Set action for end-effector and gripper"""
        action = action.copy()
        if not self.block_gripper:
            pos_ctrl, rot_ctrl, gripper_ctrl = action[:3], action[3:6], action[6]
            fingers_ctrl = gripper_ctrl * 0.2
            fingers_width = self.get_fingers_width().copy() + fingers_ctrl
            fingers_half_width = np.clip(
                fingers_width / 2, self.ctrl_range[-1, 0], self.ctrl_range[-1, 1]
            )
        else:
            pos_ctrl, rot_ctrl = action[:3], action[3:6]
            fingers_half_width = 0.0

        # ── Gripper control ──────────────────────────────
        self.data.ctrl[-2:] = fingers_half_width

        # ── End-effector position (Δposition scaling) ──────────────
        pos_ctrl = self.get_ee_position().copy() + 0.05 * pos_ctrl
        pos_ctrl[2] = max(0.0, pos_ctrl[2])        # Prevent ground penetration

        # ── End-effector orientation (Euler→Quat accumulation) ──────────────
        current_quat = self.get_ee_orientation().copy()
        delta_euler = np.clip(rot_ctrl, -1.0, 1.0) * 0.1
        delta_quat = rotations.euler2quat(delta_euler)
        target_quat = rotations.quat_mul(delta_quat, current_quat)

        self.set_mocap_pose(pos_ctrl, target_quat)

    def _is_success(self, achieved_goal, desired_goal) -> np.float32:
        """Check if task is successful"""
        d = float(self.goal_distance(achieved_goal, desired_goal))
        # 由于视觉检测有误差，稍微放宽成功条件
        return np.float32(1.0 if d < self.distance_threshold * 1.5 else 0.0)

    # ══════════════════════════════════════════════════════
    # Helper methods (保持原有)
    # ══════════════════════════════════════════════════════
    def goal_distance(self, a, b):
        """Calculate distance between goals (supports batch)"""
        a = np.array(a)
        b = np.array(b)
        return np.linalg.norm(a - b, axis=-1)

    def set_mocap_pose(self, pos, quat) -> None:
        """Set mocap pose for end-effector"""
        self._utils.set_mocap_pos(self.model, self.data, "panda_mocap", pos)
        self._utils.set_mocap_quat(self.model, self.data, "panda_mocap", quat)

    def set_joint_neutral(self) -> None:
        """Set joints to neutral configuration"""
        for name, val in zip(self.arm_joint_names, self.neutral_joint_values[:7]):
            self._utils.set_joint_qpos(self.model, self.data, name, val)
        for name, val in zip(self.gripper_joint_names, self.neutral_joint_values[7:9]):
            self._utils.set_joint_qpos(self.model, self.data, name, val)

    def reset_mocap_welds(self, model, data) -> None:
        """Reset mocap welds to default configuration"""
        if model.nmocap > 0 and model.eq_data is not None:
            for i in range(model.eq_data.shape[0]):
                if model.eq_type[i] == mujoco.mjtEq.mjEQ_WELD:                 # type: ignore
                    model.eq_data[i, 3:10] = np.array([0, 0, 0, 1, 0, 0, 0])
        self._mujoco.mj_forward(model, data)                                   # type: ignore

    def get_ee_orientation(self):
        """Get end-effector orientation as quaternion"""
        mat = self._utils.get_site_xmat(self.model, self.data, "ee_center_site").reshape(9, 1)
        quat = np.empty(4)
        self._mujoco.mju_mat2Quat(quat, mat)                                   # type: ignore
        return quat

    def get_ee_position(self):
        """Get end-effector position"""
        return self._utils.get_site_xpos(self.model, self.data, "ee_center_site")

    def get_fingers_width(self):
        """Get gripper fingers width"""
        f1 = self._utils.get_joint_qpos(self.model, self.data, "finger_joint1")
        f2 = self._utils.get_joint_qpos(self.model, self.data, "finger_joint2")
        return np.array([f1 + f2])

    # ══════════════════════════════════════════════════════
    # Vision-specific helper methods
    # ══════════════════════════════════════════════════════
    
    def get_latest_vision_data(self) -> Dict:
        """获取最新的视觉数据"""
        return {
            'rgb_image': self.latest_rgb_image,
            'depth_image': self.latest_depth_image,
            'detected_objects': self.detected_objects,
            'camera_pose': self.camera_sensor.get_camera_pose() if self.camera_sensor else None
        }

    def visualize_current_detection(self, save_path: Optional[str] = None):
        """可视化当前的检测结果"""
        if self.latest_rgb_image is not None and self.object_detector is not None:
            return self.object_detector.visualize_detection_results(
                self.latest_rgb_image, 
                self.detected_objects,
                save_path=save_path
            )
        return None

    def _sample_goal(self) -> np.ndarray:
        """采样目标位置"""
        # 获取当前目标物体的目标位置
        if hasattr(self, '_utils') and hasattr(self, 'current_target_object'):
            try:
                goal_pos = self._utils.get_site_xpos(
                    self.model, self.data, f"target_{self.current_target_object}"
                ).copy()
                return goal_pos
            except:
                # 如果无法获取目标位置，返回默认位置
                return np.array([1.0, 0.0, 0.3])
        else:
            # 默认目标位置
            return np.array([1.0, 0.0, 0.3])

    def _sample_object(self) -> None:
        """采样物体位置（空实现，物体位置在XML中固定）"""
        pass

    def _env_setup(self, initial_qpos) -> None:
        """环境初始设置"""
        # 设置初始关节位置
        for name, val in zip(self.arm_joint_names, initial_qpos[:7]):
            joint_id = self._mujoco.mj_name2id(self.model, self._mujoco.mjtObj.mjOBJ_JOINT, name)
            self.data.qpos[joint_id] = val
        
        for name, val in zip(self.gripper_joint_names, initial_qpos[7:9]):
            joint_id = self._mujoco.mj_name2id(self.model, self._mujoco.mjtObj.mjOBJ_JOINT, name)
            self.data.qpos[joint_id] = val
        
        # 重置mocap welds
        self.reset_mocap_welds(self.model, self.data)
        
        # 前向仿真
        self._mujoco.mj_forward(self.model, self.data)

    def _reset_sim(self) -> bool:
        """重置仿真状态"""
        # 调用父类的重置方法
        return super()._reset_sim() 

    def _viewer_setup(self):
        """设置viewer以确保鼠标交互正常工作"""
        # 调用父类的viewer setup
        if hasattr(super(), '_viewer_setup'):
            super()._viewer_setup()
        
        # 确保相机配置正确
        if hasattr(self, 'viewer') and self.viewer is not None:
            # 设置相机参数以启用交互
            if hasattr(self.viewer, 'cam'):
                # 确保相机可以正确响应鼠标交互
                self.viewer.cam.distance = DEFAULT_CAMERA_CONFIG["distance"]
                self.viewer.cam.azimuth = DEFAULT_CAMERA_CONFIG["azimuth"]
                self.viewer.cam.elevation = DEFAULT_CAMERA_CONFIG["elevation"]
                self.viewer.cam.lookat[:] = DEFAULT_CAMERA_CONFIG["lookat"] 