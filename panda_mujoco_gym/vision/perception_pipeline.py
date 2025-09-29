"""
视觉感知管道 - 整合多相机数据，提供基于视觉的物体位置估计
"""

import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import time

from .camera_sensor import MultiCameraSystem
from .object_detection import ObjectDetector, DetectedObject
from .depth_processing import DepthProcessor


@dataclass
class PerceivedObject:
    """感知到的物体信息"""
    object_id: str
    color: str
    position_3d: np.ndarray  # 世界坐标系中的3D位置
    confidence: float
    bounding_box: Tuple[int, int, int, int]  # (x, y, w, h)
    source_camera: str  # 来源相机
    timestamp: float


class PerceptionPipeline:
    """视觉感知管道类"""
    
    def __init__(
        self,
        model,
        data,
        enable_multi_camera: bool = True,
        fusion_method: str = "weighted_average",  # "weighted_average", "best_confidence", "triangulation"
        confidence_threshold: float = 0.5,
    ):
        """
        初始化感知管道
        
        Args:
            model: MuJoCo模型
            data: MuJoCo数据
            enable_multi_camera: 是否启用多相机
            fusion_method: 多相机数据融合方法
            confidence_threshold: 置信度阈值
        """
        self.model = model
        self.data = data
        self.fusion_method = fusion_method
        self.confidence_threshold = confidence_threshold
        
        # 初始化相机系统
        eye_in_hand_config = {
            "rgb_name": "realsense_rgb",
            "depth_name": "realsense_depth"
        }
        
        eye_to_hand_config = {
            "rgb_name": "global_rgb", 
            "depth_name": "global_depth"
        } if enable_multi_camera else None
        
        self.camera_system = MultiCameraSystem(
            model=model,
            data=data,
            eye_in_hand_config=eye_in_hand_config,
            eye_to_hand_config=eye_to_hand_config
        )
        
        # 初始化检测和处理模块
        self.object_detector = ObjectDetector()
        self.depth_processor = DepthProcessor()
        
        # 感知历史记录
        self.perception_history = []
        self.max_history_length = 10
        
        print("✅ 视觉感知管道初始化完成")
    
    def perceive_objects(self) -> List[PerceivedObject]:
        """
        执行完整的物体感知流程
        
        Returns:
            感知到的物体列表
        """
        # 1. 捕获所有相机数据
        camera_data = self.camera_system.capture_all_cameras()
        camera_transforms = self.camera_system.get_camera_transforms()
        
        # 2. 在各相机中检测物体
        detections_per_camera = {}
        
        for camera_name, data in camera_data.items():
            if data is None:
                continue
                
            try:
                # 检测物体
                detected_objects = self.object_detector.detect_objects(
                    data['rgb'], data['depth']
                )
                
                # 转换到3D坐标
                objects_3d = self._convert_to_3d_coordinates(
                    detected_objects, 
                    data['depth'],
                    camera_transforms.get(camera_name, np.eye(4)),
                    camera_name
                )
                
                detections_per_camera[camera_name] = objects_3d
                
            except Exception as e:
                print(f"相机 {camera_name} 物体检测失败: {e}")
                detections_per_camera[camera_name] = []
        
        # 3. 融合多相机检测结果
        fused_objects = self._fuse_multi_camera_detections(detections_per_camera)
        
        # 4. 过滤和后处理
        filtered_objects = self._filter_and_postprocess(fused_objects)
        
        # 5. 更新历史记录
        self.perception_history.append({
            'timestamp': time.time(),
            'objects': filtered_objects,
            'raw_detections': detections_per_camera
        })
        
        if len(self.perception_history) > self.max_history_length:
            self.perception_history.pop(0)
        
        return filtered_objects
    
    def _convert_to_3d_coordinates(
        self, 
        detected_objects: List[DetectedObject], 
        depth_image: np.ndarray,
        camera_transform: np.ndarray,
        camera_name: str
    ) -> List[PerceivedObject]:
        """
        将2D检测结果转换为3D坐标
        
        Args:
            detected_objects: 2D检测结果
            depth_image: 深度图像
            camera_transform: 相机变换矩阵
            camera_name: 相机名称
            
        Returns:
            3D物体列表
        """
        objects_3d = []
        
        for obj in detected_objects:
            try:
                # 获取边界框中心点的深度
                cx = obj.bbox[0] + obj.bbox[2] // 2
                cy = obj.bbox[1] + obj.bbox[3] // 2
                
                # 从深度图获取深度值
                if (0 <= cy < depth_image.shape[0] and 0 <= cx < depth_image.shape[1]):
                    depth = depth_image[cy, cx]
                    
                    # 验证深度值
                    if depth > 0 and not np.isnan(depth):
                        # 相机内参（简化假设）
                        fx = fy = 287.0  # 基于RealSense D435
                        cx_cam = depth_image.shape[1] / 2
                        cy_cam = depth_image.shape[0] / 2
                        
                        # 转换到相机坐标系
                        x_cam = (cx - cx_cam) * depth / fx
                        y_cam = (cy - cy_cam) * depth / fy
                        z_cam = depth
                        
                        # 转换到世界坐标系
                        point_cam = np.array([x_cam, y_cam, z_cam, 1.0])
                        point_world = camera_transform @ point_cam
                        
                        # 创建感知物体
                        perceived_obj = PerceivedObject(
                            object_id=f"{camera_name}_{obj.color}_{len(objects_3d)}",
                            color=obj.color,
                            position_3d=point_world[:3],
                            confidence=obj.confidence,
                            bounding_box=obj.bbox,
                            source_camera=camera_name,
                            timestamp=time.time()
                        )
                        
                        objects_3d.append(perceived_obj)
                
            except Exception as e:
                print(f"3D坐标转换失败: {e}")
                continue
        
        return objects_3d
    
    def _fuse_multi_camera_detections(
        self, 
        detections_per_camera: Dict[str, List[PerceivedObject]]
    ) -> List[PerceivedObject]:
        """
        融合多相机检测结果
        
        Args:
            detections_per_camera: 各相机的检测结果
            
        Returns:
            融合后的物体列表
        """
        if len(detections_per_camera) <= 1:
            # 单相机情况，直接返回
            all_objects = []
            for objects in detections_per_camera.values():
                all_objects.extend(objects)
            return all_objects
        
        # 多相机融合
        all_objects = []
        for camera_name, objects in detections_per_camera.items():
            all_objects.extend(objects)
        
        if self.fusion_method == "weighted_average":
            return self._weighted_average_fusion(all_objects)
        elif self.fusion_method == "best_confidence":
            return self._best_confidence_fusion(all_objects)
        elif self.fusion_method == "triangulation":
            return self._triangulation_fusion(detections_per_camera)
        else:
            return all_objects
    
    def _weighted_average_fusion(self, objects: List[PerceivedObject]) -> List[PerceivedObject]:
        """基于置信度加权平均的融合方法"""
        # 按颜色分组
        color_groups = {}
        for obj in objects:
            if obj.color not in color_groups:
                color_groups[obj.color] = []
            color_groups[obj.color].append(obj)
        
        fused_objects = []
        for color, group in color_groups.items():
            if len(group) == 1:
                fused_objects.append(group[0])
            else:
                # 计算加权平均位置
                total_weight = sum(obj.confidence for obj in group)
                if total_weight > 0:
                    weighted_pos = sum(
                        obj.position_3d * obj.confidence for obj in group
                    ) / total_weight
                    
                    # 选择最高置信度的物体作为基础
                    best_obj = max(group, key=lambda x: x.confidence)
                    
                    # 创建融合物体
                    fused_obj = PerceivedObject(
                        object_id=f"fused_{color}",
                        color=color,
                        position_3d=weighted_pos,
                        confidence=min(1.0, total_weight / len(group)),
                        bounding_box=best_obj.bounding_box,
                        source_camera="fused",
                        timestamp=time.time()
                    )
                    fused_objects.append(fused_obj)
        
        return fused_objects
    
    def _best_confidence_fusion(self, objects: List[PerceivedObject]) -> List[PerceivedObject]:
        """选择最高置信度的融合方法"""
        color_groups = {}
        for obj in objects:
            if obj.color not in color_groups:
                color_groups[obj.color] = []
            color_groups[obj.color].append(obj)
        
        fused_objects = []
        for color, group in color_groups.items():
            best_obj = max(group, key=lambda x: x.confidence)
            fused_objects.append(best_obj)
        
        return fused_objects
    
    def _triangulation_fusion(
        self, 
        detections_per_camera: Dict[str, List[PerceivedObject]]
    ) -> List[PerceivedObject]:
        """基于三角测量的融合方法（简化版）"""
        # 这里实现简化的三角测量
        # 实际应用中需要更复杂的几何计算
        return self._best_confidence_fusion([
            obj for objects in detections_per_camera.values() 
            for obj in objects
        ])
    
    def _filter_and_postprocess(self, objects: List[PerceivedObject]) -> List[PerceivedObject]:
        """过滤和后处理检测结果"""
        # 1. 置信度过滤
        filtered = [obj for obj in objects if obj.confidence >= self.confidence_threshold]
        
        # 2. 位置合理性检查
        workspace_bounds = {
            'x': (0.3, 2.0),
            'y': (-0.8, 0.8), 
            'z': (0.0, 1.5)
        }
        
        valid_objects = []
        for obj in filtered:
            pos = obj.position_3d
            if (workspace_bounds['x'][0] <= pos[0] <= workspace_bounds['x'][1] and
                workspace_bounds['y'][0] <= pos[1] <= workspace_bounds['y'][1] and
                workspace_bounds['z'][0] <= pos[2] <= workspace_bounds['z'][1]):
                valid_objects.append(obj)
        
        # 3. 时间戳更新
        current_time = time.time()
        for obj in valid_objects:
            obj.timestamp = current_time
        
        return valid_objects
    
    def get_object_by_color(self, color: str) -> Optional[PerceivedObject]:
        """根据颜色获取物体"""
        if not self.perception_history:
            return None
        
        latest_perception = self.perception_history[-1]
        for obj in latest_perception['objects']:
            if obj.color == color:
                return obj
        return None
    
    def get_all_objects(self) -> List[PerceivedObject]:
        """获取最新的所有感知物体"""
        if not self.perception_history:
            return []
        return self.perception_history[-1]['objects']
    
    def get_perception_statistics(self) -> Dict[str, Any]:
        """获取感知统计信息"""
        if not self.perception_history:
            return {}
        
        latest = self.perception_history[-1]
        return {
            'total_objects': len(latest['objects']),
            'objects_by_color': {
                color: len([obj for obj in latest['objects'] if obj.color == color])
                for color in set(obj.color for obj in latest['objects'])
            },
            'average_confidence': np.mean([obj.confidence for obj in latest['objects']]) if latest['objects'] else 0,
            'detection_sources': list(latest['raw_detections'].keys()),
            'timestamp': latest['timestamp']
        } 