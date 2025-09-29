"""
Vision-based Franka / Panda pick-and-place environment with shelf and RealSense D435 camera
"""

import os
from panda_mujoco_gym.envs.vision_based_panda_env import VisionBasedFrankaEnv

MODEL_XML_PATH = os.path.join(os.path.dirname(__file__), "../assets/", "shelf_pnp.xml")


class VisionBasedFrankaShelfPNPEnv(VisionBasedFrankaEnv):
    """基于视觉感知的三层货架抓取放置环境"""
    
    def __init__(
        self,
        reward_type: str = "dense",
        rgb_resolution: tuple = (480, 360),
        depth_resolution: tuple = (480, 360),
        enable_vision_debug: bool = False,
        vision_update_freq: int = 3,  # 更频繁的视觉更新
        **kwargs,
    ):
        """
        初始化基于视觉的货架环境
        
        Args:
            reward_type: 奖励类型 ("dense" 或 "sparse")
            rgb_resolution: RGB图像分辨率
            depth_resolution: 深度图像分辨率
            enable_vision_debug: 是否启用视觉调试
            vision_update_freq: 视觉更新频率（每N步更新一次）
            **kwargs: 其他参数
        """
        super().__init__(
            model_path=MODEL_XML_PATH,
            n_substeps=25,  # 减少子步数以提高性能
            reward_type=reward_type,
            block_gripper=False,
            distance_threshold=0.05,
            obj_x_range=0.02,
            obj_y_range=0.2,
            rgb_resolution=rgb_resolution,
            depth_resolution=depth_resolution,
            enable_vision_debug=enable_vision_debug,
            vision_update_freq=vision_update_freq,
            **kwargs,
        )
        
        # 工作空间定义（针对货架环境调整）
        self.workspace_bounds = {
            'x': (0.8, 2.0),    # 货架区域
            'y': (-0.6, 0.6),   # 左右范围
            'z': (0.3, 1.2)     # 高度范围
        }
        
    def _get_color_for_object(self, object_name: str) -> str:
        """
        为货架环境重写颜色映射
        
        Args:
            object_name: 物体名称
            
        Returns:
            对应的颜色名称
        """
        # 货架环境中的颜色映射
        color_mapping = {
            'cube1': 'red',     # 中层红色立方体
            'cube2': 'blue',    # 顶层蓝色立方体
            'cube3': 'green'    # 底层绿色立方体
        }
        return color_mapping.get(object_name, 'red')
    
    def _update_vision_based_goal(self):
        """为货架环境重写目标更新逻辑"""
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
            
            # 更新环境目标（货架环境的目标位置固定）
            # 将检测到的物体位置作为achieved_goal，目标位置保持不变
            if hasattr(self, '_utils') and self.goal is not None:
                # 保持原始目标位置不变，这是放置目标
                pass  # self.goal保持不变
    
    def compute_reward(self, achieved_goal, desired_goal, info):
        """
        为货架环境定制的奖励函数
        
        Args:
            achieved_goal: 当前物体位置（从视觉获得）
            desired_goal: 目标位置
            info: 信息字典
            
        Returns:
            奖励值
        """
        # 调用父类的奖励计算
        base_reward = super().compute_reward(achieved_goal, desired_goal, info)
        
        # 添加货架特定的奖励调整
        shelf_bonus = 0.0
        
        # 根据完成的层数给予额外奖励
        completed_layers = self.current_task_index
        shelf_bonus += completed_layers * 1.0  # 每完成一层奖励1分
        
        # 视觉检测质量奖励
        if self.detected_objects:
            avg_confidence = sum(obj.confidence for obj in self.detected_objects) / len(self.detected_objects)
            shelf_bonus += 0.2 * avg_confidence  # 检测质量奖励
        
        # 抓取高度适应性奖励（鼓励适应不同层的高度）
        current_target = self.current_target_object
        if current_target == 'cube2':  # 顶层
            if achieved_goal[2] > 1.0:  # 高位置
                shelf_bonus += 0.5
        elif current_target == 'cube3':  # 底层
            if achieved_goal[2] < 0.6:  # 低位置
                shelf_bonus += 0.5
        
        return base_reward + shelf_bonus
    
    def reset(self, **kwargs):
        """重置货架环境"""
        obs = super().reset(**kwargs)
        
        # 重置物体检测器的颜色范围（针对货架环境优化）
        if self.object_detector is not None:
            # 为货架环境优化颜色检测范围
            optimized_ranges = {
                'red': {
                    'lower': (0, 120, 100),    # 更严格的红色检测
                    'upper': (10, 255, 255)
                },
                'blue': {
                    'lower': (100, 120, 100),  # 更严格的蓝色检测
                    'upper': (130, 255, 255)
                },
                'green': {
                    'lower': (40, 120, 100),   # 更严格的绿色检测
                    'upper': (80, 255, 255)
                }
            }
            self.object_detector.update_color_ranges(optimized_ranges)
        
        return obs
    
    def get_shelf_layer_info(self):
        """
        获取货架层次信息
        
        Returns:
            Dict包含各层的物体信息
        """
        if not self.detected_objects:
            return {}
        
        # 按高度对物体进行分层
        layers = self.object_detector.cluster_objects_by_depth(self.detected_objects)
        
        # 添加层次标识
        layer_info = {}
        for layer_name, objects in layers.items():
            avg_height = sum(obj.position[2] for obj in objects) / len(objects)
            
            # 根据高度判断层次
            if avg_height > 0.9:
                layer_type = "top_shelf"
            elif avg_height > 0.6:
                layer_type = "middle_shelf"
            else:
                layer_type = "bottom_shelf"
            
            layer_info[layer_type] = {
                'objects': objects,
                'avg_height': avg_height,
                'count': len(objects)
            }
        
        return layer_info
    
    def get_task_progress(self):
        """
        获取任务进度信息
        
        Returns:
            Dict包含任务进度
        """
        return {
            'current_task': self.current_target_object,
            'task_index': self.current_task_index,
            'total_tasks': len(self.task_sequence),
            'progress': self.current_task_index / len(self.task_sequence),
            'detected_objects_count': len(self.detected_objects),
            'vision_update_count': self.vision_step_counter // self.vision_update_freq
        } 