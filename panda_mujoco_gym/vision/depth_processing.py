"""
Depth Image Processing for RealSense D435 Camera
"""

import numpy as np
import cv2
from typing import Tuple, Optional, Dict, List
from scipy import ndimage
from sklearn.cluster import DBSCAN


class DepthProcessor:
    """深度图像处理器"""
    
    def __init__(
        self,
        depth_range: Tuple[float, float] = (0.1, 5.0),
        noise_threshold: float = 0.01,
        hole_fill_method: str = "inpaint"
    ):
        """
        初始化深度处理器
        
        Args:
            depth_range: 有效深度范围 (min, max)
            noise_threshold: 噪声阈值
            hole_fill_method: 空洞填补方法 ("inpaint", "interpolation", "median")
        """
        self.depth_range = depth_range
        self.noise_threshold = noise_threshold
        self.hole_fill_method = hole_fill_method
    
    def preprocess_depth(self, depth_image: np.ndarray) -> np.ndarray:
        """
        深度图像预处理
        
        Args:
            depth_image: 原始深度图像
            
        Returns:
            处理后的深度图像
        """
        processed_depth = depth_image.copy()
        
        # 1. 深度范围过滤
        processed_depth = self.filter_depth_range(processed_depth)
        
        # 2. 噪声去除
        processed_depth = self.remove_noise(processed_depth)
        
        # 3. 空洞填补
        processed_depth = self.fill_holes(processed_depth)
        
        # 4. 平滑滤波
        processed_depth = self.smooth_depth(processed_depth)
        
        return processed_depth
    
    def filter_depth_range(self, depth_image: np.ndarray) -> np.ndarray:
        """
        过滤深度范围外的值
        
        Args:
            depth_image: 输入深度图像
            
        Returns:
            过滤后的深度图像
        """
        filtered_depth = depth_image.copy()
        
        # 设置范围外的值为0（无效）
        mask = (depth_image < self.depth_range[0]) | (depth_image > self.depth_range[1])
        filtered_depth[mask] = 0.0
        
        return filtered_depth
    
    def remove_noise(self, depth_image: np.ndarray) -> np.ndarray:
        """
        去除深度图像中的噪声
        
        Args:
            depth_image: 输入深度图像
            
        Returns:
            去噪后的深度图像
        """
        # 使用双边滤波保持边缘
        denoised = cv2.bilateralFilter(
            depth_image.astype(np.float32), 
            d=5, 
            sigmaColor=0.02, 
            sigmaSpace=5
        )
        
        # 检测和移除孤立噪声点
        valid_mask = depth_image > 0
        kernel = np.ones((3, 3), np.uint8)
        
        # 形态学开运算移除小噪声
        cleaned_mask = cv2.morphologyEx(valid_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        
        # 只保留清理后的有效区域
        denoised[cleaned_mask == 0] = 0.0
        
        return denoised
    
    def fill_holes(self, depth_image: np.ndarray) -> np.ndarray:
        """
        填补深度图像中的空洞
        
        Args:
            depth_image: 输入深度图像
            
        Returns:
            填补后的深度图像
        """
        if self.hole_fill_method == "inpaint":
            return self._inpaint_holes(depth_image)
        elif self.hole_fill_method == "interpolation":
            return self._interpolate_holes(depth_image)
        elif self.hole_fill_method == "median":
            return self._median_fill_holes(depth_image)
        else:
            return depth_image
    
    def _inpaint_holes(self, depth_image: np.ndarray) -> np.ndarray:
        """使用图像修复填补空洞"""
        try:
            # 创建掩码：0值或无效值为需要修复的区域
            invalid_mask = (depth_image == 0) | np.isnan(depth_image) | np.isinf(depth_image)
            mask = invalid_mask.astype(np.uint8)
            
            # 如果没有空洞，直接返回
            if not np.any(mask):
                return depth_image
            
            # 转换为8位图像进行修复
            valid_depths = depth_image[~invalid_mask]
            if len(valid_depths) == 0:
                # 如果全部无效，返回默认深度
                return np.full_like(depth_image, 1.0, dtype=np.float32)
            
            # 归一化到0-255范围
            min_depth, max_depth = np.min(valid_depths), np.max(valid_depths)
            if max_depth > min_depth:
                depth_normalized = (depth_image - min_depth) / (max_depth - min_depth) * 255
            else:
                depth_normalized = np.ones_like(depth_image) * 128
                
            depth_8bit = np.clip(depth_normalized, 0, 255).astype(np.uint8)
            
            # 使用快速行进法修复
            inpainted_8bit = cv2.inpaint(depth_8bit, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
            
            # 转换回原始范围
            if max_depth > min_depth:
                inpainted = inpainted_8bit.astype(np.float32) / 255.0 * (max_depth - min_depth) + min_depth
            else:
                inpainted = np.full_like(depth_image, min_depth, dtype=np.float32)
            
            # 只在小空洞处使用修复结果，大空洞保持原状
            result = depth_image.copy()
            
            # 创建小空洞掩码（使用形态学操作）
            kernel = np.ones((5, 5), np.uint8)
            dilated_mask = cv2.dilate(mask, kernel, iterations=1)
            edge_mask = dilated_mask - mask
            small_holes_mask = mask & (edge_mask > 0)
            
            # 安全的索引赋值
            result[small_holes_mask.astype(bool)] = inpainted[small_holes_mask.astype(bool)]
            
            return result
            
        except Exception as e:
            print(f"空洞填补失败: {e}")
            # 降级：简单的中值滤波
            return self._median_fill_holes(depth_image)
    
    def _interpolate_holes(self, depth_image: np.ndarray) -> np.ndarray:
        """使用插值填补空洞"""
        from scipy.interpolate import griddata
        
        valid_mask = depth_image > 0
        if not np.any(valid_mask):
            return depth_image
        
        # 获取有效点的坐标和值
        h, w = depth_image.shape
        y_coords, x_coords = np.mgrid[0:h, 0:w]
        
        valid_points = np.column_stack([
            x_coords[valid_mask].flatten(),
            y_coords[valid_mask].flatten()
        ])
        valid_values = depth_image[valid_mask].flatten()
        
        # 创建插值网格
        grid_x, grid_y = np.mgrid[0:w, 0:h]
        
        # 线性插值
        interpolated = griddata(
            valid_points, valid_values, 
            (grid_x, grid_y), 
            method='linear', 
            fill_value=0
        ).T
        
        # 只填补小空洞
        hole_mask = depth_image == 0
        kernel = np.ones((7, 7), np.uint8)
        small_holes = hole_mask & (cv2.erode(~hole_mask.astype(np.uint8), kernel) > 0)
        
        result = depth_image.copy()
        result[small_holes] = interpolated[small_holes]
        
        return result
    
    def _median_fill_holes(self, depth_image: np.ndarray) -> np.ndarray:
        """使用中值滤波填补空洞"""
        result = depth_image.copy()
        
        # 检测空洞
        hole_mask = depth_image == 0
        
        # 对每个空洞像素，使用周围有效像素的中值
        kernel_size = 5
        for i in range(kernel_size // 2, depth_image.shape[0] - kernel_size // 2):
            for j in range(kernel_size // 2, depth_image.shape[1] - kernel_size // 2):
                if hole_mask[i, j]:
                    # 提取周围区域
                    neighborhood = depth_image[
                        i - kernel_size // 2:i + kernel_size // 2 + 1,
                        j - kernel_size // 2:j + kernel_size // 2 + 1
                    ]
                    
                    # 计算有效像素的中值
                    valid_neighbors = neighborhood[neighborhood > 0]
                    if len(valid_neighbors) > 0:
                        result[i, j] = np.median(valid_neighbors)
        
        return result
    
    def smooth_depth(self, depth_image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        """
        平滑深度图像
        
        Args:
            depth_image: 输入深度图像
            kernel_size: 滤波核大小
            
        Returns:
            平滑后的深度图像
        """
        # 使用高斯滤波平滑
        smoothed = cv2.GaussianBlur(depth_image, (kernel_size, kernel_size), 0)
        
        # 保持原有的有效区域
        valid_mask = depth_image > 0
        result = depth_image.copy()
        result[valid_mask] = smoothed[valid_mask]
        
        return result
    
    def compute_surface_normals(self, depth_image: np.ndarray, intrinsics: Dict) -> np.ndarray:
        """
        从深度图像计算表面法向量
        
        Args:
            depth_image: 深度图像
            intrinsics: 相机内参
            
        Returns:
            表面法向量图像 (H, W, 3)
        """
        h, w = depth_image.shape
        fx, fy = intrinsics['fx'], intrinsics['fy']
        cx, cy = intrinsics['cx'], intrinsics['cy']
        
        # 计算深度梯度
        grad_x = cv2.Sobel(depth_image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(depth_image, cv2.CV_64F, 0, 1, ksize=3)
        
        # 创建坐标网格
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        
        # 转换为3D点
        x = (u - cx) * depth_image / fx
        y = (v - cy) * depth_image / fy
        z = depth_image
        
        # 计算法向量
        dx_du = grad_x / fx
        dy_dv = grad_y / fy
        dz_du = grad_x
        dz_dv = grad_y
        
        # 切向量
        tangent_u = np.stack([np.ones_like(depth_image), np.zeros_like(depth_image), dx_du], axis=-1)
        tangent_v = np.stack([np.zeros_like(depth_image), np.ones_like(depth_image), dy_dv], axis=-1)
        
        # 法向量 = 切向量叉积
        normals = np.cross(tangent_u, tangent_v)
        
        # 归一化
        norm = np.linalg.norm(normals, axis=-1, keepdims=True)
        norm[norm == 0] = 1  # 避免除零
        normals = normals / norm
        
        # 处理无效区域
        valid_mask = depth_image > 0
        normals[~valid_mask] = [0, 0, 0]
        
        return normals
    
    def detect_planes(
        self, 
        depth_image: np.ndarray, 
        intrinsics: Dict,
        distance_threshold: float = 0.01,
        min_points: int = 1000
    ) -> List[Dict]:
        """
        在深度图像中检测平面
        
        Args:
            depth_image: 深度图像
            intrinsics: 相机内参
            distance_threshold: 平面距离阈值
            min_points: 最小点数
            
        Returns:
            检测到的平面列表
        """
        from sklearn.linear_model import RANSACRegressor
        
        # 转换为点云
        h, w = depth_image.shape
        fx, fy = intrinsics['fx'], intrinsics['fy']
        cx, cy = intrinsics['cx'], intrinsics['cy']
        
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        valid_mask = depth_image > 0
        
        # 有效点的3D坐标
        x = (u[valid_mask] - cx) * depth_image[valid_mask] / fx
        y = (v[valid_mask] - cy) * depth_image[valid_mask] / fy
        z = depth_image[valid_mask]
        
        points_3d = np.column_stack([x, y, z])
        
        if len(points_3d) < min_points:
            return []
        
        planes = []
        remaining_points = points_3d.copy()
        
        # 迭代检测多个平面
        for plane_id in range(3):  # 最多检测3个平面
            if len(remaining_points) < min_points:
                break
            
            # 使用RANSAC拟合平面
            ransac = RANSACRegressor(
                estimator=None,
                min_samples=3,
                residual_threshold=distance_threshold,
                max_trials=1000
            )
            
            # 拟合 z = ax + by + c
            X = remaining_points[:, :2]
            y = remaining_points[:, 2]
            
            try:
                ransac.fit(X, y)
                inlier_mask = ransac.inlier_mask_
                
                if np.sum(inlier_mask) >= min_points:
                    # 平面参数
                    a, b = ransac.estimator_.coef_
                    c = ransac.estimator_.intercept_
                    
                    # 平面法向量和距离
                    normal = np.array([-a, -b, 1])
                    normal = normal / np.linalg.norm(normal)
                    distance = abs(c) / np.sqrt(a**2 + b**2 + 1)
                    
                    planes.append({
                        'id': plane_id,
                        'normal': normal,
                        'distance': distance,
                        'points': remaining_points[inlier_mask],
                        'center': np.mean(remaining_points[inlier_mask], axis=0),
                        'num_points': np.sum(inlier_mask)
                    })
                    
                    # 移除已处理的点
                    remaining_points = remaining_points[~inlier_mask]
                else:
                    break
            except:
                break
        
        return planes
    
    def segment_objects_by_depth(
        self, 
        depth_image: np.ndarray,
        height_threshold: float = 0.02,
        min_area: int = 500
    ) -> List[np.ndarray]:
        """
        基于深度分割物体
        
        Args:
            depth_image: 深度图像
            height_threshold: 高度差阈值
            min_area: 最小分割区域面积
            
        Returns:
            分割掩码列表
        """
        # 检测平面（通常是桌面）
        base_plane_depth = np.percentile(depth_image[depth_image > 0], 10)
        
        # 物体区域：高于基准平面
        object_mask = (depth_image > 0) & (depth_image < base_plane_depth - height_threshold)
        
        # 连通组件分析
        num_labels, labels = cv2.connectedComponents(object_mask.astype(np.uint8))
        
        object_masks = []
        for label in range(1, num_labels):  # 跳过背景
            mask = (labels == label)
            if np.sum(mask) >= min_area:
                object_masks.append(mask)
        
        return object_masks
    
    def compute_depth_statistics(self, depth_image: np.ndarray) -> Dict:
        """
        计算深度图像统计信息
        
        Args:
            depth_image: 深度图像
            
        Returns:
            统计信息字典
        """
        valid_depths = depth_image[depth_image > 0]
        
        if len(valid_depths) == 0:
            return {
                'mean': 0.0,
                'std': 0.0,
                'min': 0.0,
                'max': 0.0,
                'median': 0.0,
                'valid_pixels': 0,
                'total_pixels': depth_image.size,
                'fill_ratio': 0.0
            }
        
        return {
            'mean': float(np.mean(valid_depths)),
            'std': float(np.std(valid_depths)),
            'min': float(np.min(valid_depths)),
            'max': float(np.max(valid_depths)),
            'median': float(np.median(valid_depths)),
            'valid_pixels': len(valid_depths),
            'total_pixels': depth_image.size,
            'fill_ratio': len(valid_depths) / depth_image.size
        }
    
    def visualize_depth(
        self, 
        depth_image: np.ndarray, 
        colormap: str = 'jet',
        save_path: Optional[str] = None
    ) -> np.ndarray:
        """
        可视化深度图像
        
        Args:
            depth_image: 深度图像
            colormap: 颜色映射
            save_path: 保存路径
            
        Returns:
            彩色深度图像
        """
        # 归一化到0-255
        valid_mask = depth_image > 0
        if np.any(valid_mask):
            depth_norm = np.zeros_like(depth_image)
            depth_norm[valid_mask] = cv2.normalize(
                depth_image[valid_mask], None, 0, 255, cv2.NORM_MINMAX
            )
        else:
            depth_norm = np.zeros_like(depth_image)
        
        # 应用颜色映射
        depth_colormap = cv2.applyColorMap(depth_norm.astype(np.uint8), getattr(cv2, f'COLORMAP_{colormap.upper()}'))
        
        # 无效区域设为黑色
        depth_colormap[~valid_mask] = [0, 0, 0]
        
        if save_path:
            cv2.imwrite(save_path, depth_colormap)
        
        return depth_colormap 