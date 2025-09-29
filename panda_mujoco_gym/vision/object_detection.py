"""
Object Detection using RGB-D Vision for Pick-and-Place Tasks
"""

import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN


@dataclass
class DetectedObject:
    """检测到的物体信息"""
    object_id: str
    position: np.ndarray  # 3D位置 (x, y, z) 
    orientation: np.ndarray  # 四元数 (w, x, y, z)
    bbox_2d: Tuple[int, int, int, int]  # 2D边界框 (x, y, w, h)
    confidence: float
    color: str
    area: float
    center_pixel: Tuple[int, int]  # 图像中心像素坐标


class ObjectDetector:
    """基于RGB-D的物体检测器"""
    
    def __init__(
        self,
        cube_size: float = 0.04,  # 立方体边长（米）
        color_ranges: Optional[Dict[str, Dict[str, Tuple]]] = None,
        min_area: int = 100,  # 最小检测面积
        max_area: int = 10000,  # 最大检测面积
        depth_tolerance: float = 0.02,  # 深度聚类容差
    ):
        """
        初始化物体检测器
        
        Args:
            cube_size: 目标立方体的尺寸
            color_ranges: 颜色检测范围
            min_area: 最小检测面积
            max_area: 最大检测面积  
            depth_tolerance: 深度聚类容差
        """
        self.cube_size = cube_size
        self.min_area = min_area
        self.max_area = max_area
        self.depth_tolerance = depth_tolerance
        
        # 默认颜色范围（HSV空间）
        if color_ranges is None:
            self.color_ranges = {
                'red': {
                    'lower': (0, 50, 50),
                    'upper': (10, 255, 255)
                },
                'blue': {
                    'lower': (100, 50, 50),
                    'upper': (130, 255, 255)
                },
                'green': {
                    'lower': (40, 50, 50),
                    'upper': (80, 255, 255)
                }
            }
        else:
            self.color_ranges = color_ranges
    
    def detect_objects(
        self, 
        rgb_image: np.ndarray, 
        depth_image: np.ndarray,
        camera_sensor,  # RealSenseCamera实例
        debug: bool = False
    ) -> List[DetectedObject]:
        """
        检测场景中的物体
        
        Args:
            rgb_image: RGB图像
            depth_image: 深度图像
            camera_sensor: 相机传感器实例
            debug: 是否显示调试信息
            
        Returns:
            检测到的物体列表
        """
        detected_objects = []
        
        # 转换为HSV颜色空间
        hsv_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
        
        if debug:
            debug_image = rgb_image.copy()
        
        # 对每种颜色进行检测
        for color_name, color_range in self.color_ranges.items():
            objects = self._detect_color_objects(
                hsv_image, depth_image, color_name, color_range, camera_sensor
            )
            detected_objects.extend(objects)
            
            if debug:
                # 在调试图像上绘制检测结果
                for obj in objects:
                    x, y, w, h = obj.bbox_2d
                    cv2.rectangle(debug_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(debug_image, f"{obj.object_id}:{obj.confidence:.2f}", 
                               (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        if debug:
            plt.figure(figsize=(12, 4))
            plt.subplot(1, 3, 1)
            plt.imshow(rgb_image)
            plt.title("Original RGB")
            plt.axis('off')
            
            plt.subplot(1, 3, 2)
            plt.imshow(depth_image, cmap='jet')
            plt.title("Depth Image")
            plt.axis('off')
            
            plt.subplot(1, 3, 3)
            plt.imshow(debug_image)
            plt.title("Detection Results")
            plt.axis('off')
            
            plt.tight_layout()
            plt.show()
        
        return detected_objects
    
    def _detect_color_objects(
        self,
        hsv_image: np.ndarray,
        depth_image: np.ndarray,
        color_name: str,
        color_range: Dict[str, Tuple],
        camera_sensor
    ) -> List[DetectedObject]:
        """
        检测特定颜色的物体
        
        Args:
            hsv_image: HSV图像
            depth_image: 深度图像
            color_name: 颜色名称
            color_range: 颜色范围
            camera_sensor: 相机传感器
            
        Returns:
            检测到的物体列表
        """
        # 颜色阈值分割
        mask = cv2.inRange(hsv_image, color_range['lower'], color_range['upper'])
        
        # 形态学操作去噪
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # 查找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        objects = []
        
        for i, contour in enumerate(contours):
            # 计算轮廓面积
            area = cv2.contourArea(contour)
            
            if self.min_area <= area <= self.max_area:
                # 计算边界框
                x, y, w, h = cv2.boundingRect(contour)
                
                # 计算中心点
                center_x = x + w // 2
                center_y = y + h // 2
                
                # 获取中心点的深度
                center_depth = depth_image[center_y, center_x]
                
                if center_depth > 0:  # 确保深度有效
                    # 转换为世界坐标
                    world_pos = camera_sensor.pixel_to_world(center_x, center_y, center_depth)
                    
                    # 估计物体方向（简化为单位四元数）
                    orientation = np.array([1.0, 0.0, 0.0, 0.0])  # w, x, y, z
                    
                    # 计算置信度（基于轮廓的规整程度）
                    confidence = self._calculate_confidence(contour, area, w, h)
                    
                    # 创建检测物体
                    object_id = f"{color_name}_cube_{i}"
                    
                    detected_obj = DetectedObject(
                        object_id=object_id,
                        position=world_pos,
                        orientation=orientation,
                        bbox_2d=(x, y, w, h),
                        confidence=confidence,
                        color=color_name,
                        area=area,
                        center_pixel=(center_x, center_y)
                    )
                    
                    objects.append(detected_obj)
        
        return objects
    
    def _calculate_confidence(self, contour: np.ndarray, area: float, width: int, height: int) -> float:
        """
        计算检测置信度
        
        Args:
            contour: 轮廓点
            area: 轮廓面积
            width: 边界框宽度
            height: 边界框高度
            
        Returns:
            置信度分数 [0, 1]
        """
        # 基于面积的置信度
        bbox_area = width * height
        area_ratio = area / bbox_area if bbox_area > 0 else 0
        
        # 基于形状的置信度（正方形比例）
        aspect_ratio = min(width, height) / max(width, height) if max(width, height) > 0 else 0
        
        # 基于轮廓紧密度
        perimeter = cv2.arcLength(contour, True)
        compactness = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
        
        # 综合置信度
        confidence = (area_ratio * 0.4 + aspect_ratio * 0.4 + compactness * 0.2)
        
        return np.clip(confidence, 0.0, 1.0)
    
    def estimate_grasp_pose(self, detected_object: DetectedObject) -> Dict[str, np.ndarray]:
        """
        估计抓取位姿
        
        Args:
            detected_object: 检测到的物体
            
        Returns:
            Dict包含抓取位置和方向
        """
        # 抓取位置：物体中心上方一定距离
        grasp_position = detected_object.position.copy()
        grasp_position[2] += self.cube_size * 0.6  # 在物体上方
        
        # 抓取方向：垂直向下
        grasp_orientation = np.array([1.0, 0.0, 0.0, 0.0])  # 单位四元数，无旋转
        
        return {
            'position': grasp_position,
            'orientation': grasp_orientation,
            'approach_vector': np.array([0, 0, -1])  # 从上方接近
        }
    
    def cluster_objects_by_depth(self, objects: List[DetectedObject]) -> Dict[str, List[DetectedObject]]:
        """
        根据深度对物体进行聚类，用于分层识别
        
        Args:
            objects: 检测到的物体列表
            
        Returns:
            按层分组的物体字典
        """
        if not objects:
            return {}
        
        # 提取z坐标（高度）
        z_coords = np.array([obj.position[2] for obj in objects]).reshape(-1, 1)
        
        # 使用DBSCAN进行聚类
        clustering = DBSCAN(eps=self.depth_tolerance, min_samples=1)
        cluster_labels = clustering.fit_predict(z_coords)
        
        # 按聚类标签分组
        clustered_objects = {}
        for i, label in enumerate(cluster_labels):
            layer_name = f"layer_{label}"
            if layer_name not in clustered_objects:
                clustered_objects[layer_name] = []
            clustered_objects[layer_name].append(objects[i])
        
        # 按高度排序层
        sorted_layers = {}
        for layer_name, layer_objects in clustered_objects.items():
            avg_height = np.mean([obj.position[2] for obj in layer_objects])
            sorted_layers[avg_height] = (layer_name, layer_objects)
        
        # 重新组织，从低到高
        result = {}
        for i, (height, (layer_name, layer_objects)) in enumerate(sorted(sorted_layers.items())):
            result[f"layer_{i}"] = layer_objects
        
        return result
    
    def filter_objects_by_workspace(
        self, 
        objects: List[DetectedObject], 
        workspace_bounds: Dict[str, Tuple[float, float]]
    ) -> List[DetectedObject]:
        """
        根据工作空间边界过滤物体
        
        Args:
            objects: 检测到的物体列表
            workspace_bounds: 工作空间边界 {'x': (min, max), 'y': (min, max), 'z': (min, max)}
            
        Returns:
            过滤后的物体列表
        """
        filtered_objects = []
        
        for obj in objects:
            x, y, z = obj.position
            
            # 检查是否在工作空间内
            in_workspace = (
                workspace_bounds['x'][0] <= x <= workspace_bounds['x'][1] and
                workspace_bounds['y'][0] <= y <= workspace_bounds['y'][1] and
                workspace_bounds['z'][0] <= z <= workspace_bounds['z'][1]
            )
            
            if in_workspace:
                filtered_objects.append(obj)
        
        return filtered_objects
    
    def get_object_by_id(self, objects: List[DetectedObject], object_id: str) -> Optional[DetectedObject]:
        """
        根据ID获取特定物体
        
        Args:
            objects: 物体列表
            object_id: 物体ID
            
        Returns:
            匹配的物体，如果未找到则返回None
        """
        for obj in objects:
            if obj.object_id == object_id:
                return obj
        return None
    
    def update_color_ranges(self, new_ranges: Dict[str, Dict[str, Tuple]]) -> None:
        """
        更新颜色检测范围
        
        Args:
            new_ranges: 新的颜色范围
        """
        self.color_ranges.update(new_ranges)
    
    def visualize_detection_results(
        self, 
        rgb_image: np.ndarray, 
        objects: List[DetectedObject],
        save_path: Optional[str] = None
    ) -> np.ndarray:
        """
        可视化检测结果
        
        Args:
            rgb_image: 原始RGB图像
            objects: 检测到的物体列表
            save_path: 保存路径（可选）
            
        Returns:
            标注后的图像
        """
        result_image = rgb_image.copy()
        
        # 定义颜色映射
        color_map = {
            'red': (255, 0, 0),
            'green': (0, 255, 0),
            'blue': (0, 0, 255),
        }
        
        for obj in objects:
            # 绘制边界框
            x, y, w, h = obj.bbox_2d
            color = color_map.get(obj.color, (255, 255, 255))
            cv2.rectangle(result_image, (x, y), (x + w, y + h), color, 2)
            
            # 绘制中心点
            center_x, center_y = obj.center_pixel
            cv2.circle(result_image, (center_x, center_y), 3, color, -1)
            
            # 添加标签
            label = f"{obj.object_id}\n({obj.position[0]:.2f}, {obj.position[1]:.2f}, {obj.position[2]:.2f})"
            cv2.putText(result_image, obj.object_id, (x, y - 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(result_image, f"conf: {obj.confidence:.2f}", (x, y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        if save_path:
            cv2.imwrite(save_path, cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR))
        
        return result_image 