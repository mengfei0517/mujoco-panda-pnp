"""
RealSense D435 Camera Sensor for MuJoCo Simulation
"""

import numpy as np
import mujoco
from typing import Dict, Tuple, Optional, Any
import cv2


class MultiCameraSystem:
    """多相机系统类 - 支持eye-in-hand和eye-to-hand相机"""
    
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        eye_in_hand_config: Dict = None,
        eye_to_hand_config: Dict = None,
        rgb_resolution: Tuple[int, int] = (480, 360),
        depth_resolution: Tuple[int, int] = (480, 360),
    ):
        """
        初始化多相机系统
        
        Args:
            model: MuJoCo模型
            data: MuJoCo数据
            eye_in_hand_config: 手眼相机配置
            eye_to_hand_config: 全局相机配置
            rgb_resolution: RGB分辨率
            depth_resolution: 深度分辨率
        """
        self.model = model
        self.data = data
        self.rgb_resolution = rgb_resolution
        self.depth_resolution = depth_resolution
        
        # 初始化手眼相机
        if eye_in_hand_config:
            try:
                self.eye_in_hand_camera = RealSenseCamera(
                    model=model,
                    data=data,
                    rgb_camera_name=eye_in_hand_config.get("rgb_name", "realsense_rgb"),
                    depth_camera_name=eye_in_hand_config.get("depth_name", "realsense_depth"),
                    rgb_resolution=rgb_resolution,
                    depth_resolution=depth_resolution
                )
                print("✅ Eye-in-hand相机初始化成功")
            except Exception as e:
                print(f"⚠️ Eye-in-hand相机初始化失败: {e}")
                self.eye_in_hand_camera = None
        else:
            self.eye_in_hand_camera = None
            
        # 初始化全局相机
        if eye_to_hand_config:
            try:
                self.eye_to_hand_camera = RealSenseCamera(
                    model=model,
                    data=data,
                    rgb_camera_name=eye_to_hand_config.get("rgb_name", "global_rgb"),
                    depth_camera_name=eye_to_hand_config.get("depth_name", "global_depth"),
                    rgb_resolution=rgb_resolution,
                    depth_resolution=depth_resolution
                )
                print("✅ Eye-to-hand全局相机初始化成功")
            except Exception as e:
                print(f"⚠️ Eye-to-hand相机初始化失败: {e}")
                self.eye_to_hand_camera = None
        else:
            self.eye_to_hand_camera = None
    
    def capture_all_cameras(self) -> Dict[str, Dict[str, np.ndarray]]:
        """
        捕获所有相机的数据
        
        Returns:
            字典包含各相机的RGB-D数据
        """
        camera_data = {}
        
        # 捕获手眼相机数据
        if self.eye_in_hand_camera:
            try:
                camera_data['eye_in_hand'] = self.eye_in_hand_camera.capture_rgbd()
            except Exception as e:
                print(f"手眼相机捕获失败: {e}")
                camera_data['eye_in_hand'] = None
        
        # 捕获全局相机数据
        if self.eye_to_hand_camera:
            try:
                camera_data['eye_to_hand'] = self.eye_to_hand_camera.capture_rgbd()
            except Exception as e:
                print(f"全局相机捕获失败: {e}")
                camera_data['eye_to_hand'] = None
        
        return camera_data
    
    def get_camera_transforms(self) -> Dict[str, np.ndarray]:
        """
        获取各相机的变换矩阵
        
        Returns:
            各相机相对于世界坐标系的变换矩阵
        """
        transforms = {}
        
        # 手眼相机变换（随机械臂运动）
        if self.eye_in_hand_camera:
            try:
                ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_center_site")
                ee_pos = self.data.site_xpos[ee_site_id]
                ee_mat = self.data.site_xmat[ee_site_id].reshape(3, 3)
                
                # 构建齐次变换矩阵
                ee_transform = np.eye(4)
                ee_transform[:3, :3] = ee_mat
                ee_transform[:3, 3] = ee_pos
                
                transforms['eye_in_hand'] = ee_transform
            except Exception as e:
                print(f"获取手眼相机变换失败: {e}")
                transforms['eye_in_hand'] = np.eye(4)
        
        # 全局相机变换（固定）
        if self.eye_to_hand_camera:
            try:
                global_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "global_rgb")
                cam_pos = self.data.cam_xpos[global_cam_id]
                cam_mat = self.data.cam_xmat[global_cam_id].reshape(3, 3)
                
                global_transform = np.eye(4)
                global_transform[:3, :3] = cam_mat
                global_transform[:3, 3] = cam_pos
                
                transforms['eye_to_hand'] = global_transform
            except Exception as e:
                print(f"获取全局相机变换失败: {e}")
                # 使用配置的固定位置
                transforms['eye_to_hand'] = np.array([
                    [1, 0, 0, 1.0],
                    [0, 1, 0, 0.0],
                    [0, 0, 1, 1.5],
                    [0, 0, 0, 1]
                ])
        
        return transforms


class RealSenseCamera:
    """RealSense D435相机传感器仿真类"""
    
    def __init__(
        self, 
        model: mujoco.MjModel,
        data: mujoco.MjData,
        rgb_camera_name: str = "realsense_rgb",
        depth_camera_name: str = "realsense_depth",
        rgb_resolution: Tuple[int, int] = (480, 360),
        depth_resolution: Tuple[int, int] = (480, 360),
        depth_range: Tuple[float, float] = (0.1, 10.0),  # RealSense D435的有效深度范围
    ):
        """
        初始化RealSense D435相机
        
        Args:
            model: MuJoCo模型
            data: MuJoCo数据
            rgb_camera_name: RGB相机名称
            depth_camera_name: 深度相机名称
            rgb_resolution: RGB图像分辨率
            depth_resolution: 深度图像分辨率
            depth_range: 深度感知范围(min, max)
        """
        self.model = model
        self.data = data
        self.rgb_camera_name = rgb_camera_name
        self.depth_camera_name = depth_camera_name
        self.rgb_resolution = rgb_resolution
        self.depth_resolution = depth_resolution
        self.depth_range = depth_range
        
        # 获取相机ID
        try:
            self.rgb_camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, rgb_camera_name)
            self.depth_camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, depth_camera_name)
        except:
            raise ValueError(f"无法找到相机: {rgb_camera_name} 或 {depth_camera_name}")
        
        # 相机内参 (基于RealSense D435规格，调整为实际分辨率)
        self.rgb_intrinsics = {
            'fx': 287.0, 'fy': 287.0,  # 焦距 (按分辨率缩放)
            'cx': self.rgb_resolution[0] / 2.0, 'cy': self.rgb_resolution[1] / 2.0,  # 主点
            'width': self.rgb_resolution[0],
            'height': self.rgb_resolution[1]
        }
        
        self.depth_intrinsics = {
            'fx': 287.0, 'fy': 287.0,
            'cx': self.depth_resolution[0] / 2.0, 'cy': self.depth_resolution[1] / 2.0,
            'width': self.depth_resolution[0],
            'height': self.depth_resolution[1]
        }
        
        # 创建渲染器
        try:
            self.rgb_renderer = mujoco.Renderer(model, *rgb_resolution)
            self.depth_renderer = mujoco.Renderer(model, *depth_resolution)
        except Exception as e:
            print(f"渲染器创建失败，尝试使用更小分辨率: {e}")
            # 使用更小的默认分辨率
            default_res = (240, 180)
            self.rgb_resolution = default_res
            self.depth_resolution = default_res
            try:
                self.rgb_renderer = mujoco.Renderer(model, *default_res)
                self.depth_renderer = mujoco.Renderer(model, *default_res)
                print(f"✅ 使用分辨率 {default_res} 创建渲染器成功")
            except Exception as e2:
                print(f"❌ 即使使用小分辨率也失败: {e2}")
                raise
        
        # RGB和深度相机之间的偏移量 (基于RealSense D435)
        self.stereo_baseline = 0.05  # 5cm基线距离
        
    def capture_rgbd(self) -> Dict[str, np.ndarray]:
        """
        捕获RGB-D图像数据
        
        Returns:
            Dict包含:
                - 'rgb': RGB图像 (H, W, 3) uint8
                - 'depth': 深度图像 (H, W) float32, 单位米
                - 'depth_raw': 原始深度图像 (H, W) uint16, 单位毫米
        """
        # 更新物理状态
        mujoco.mj_forward(self.model, self.data)
        
        # 捕获RGB图像
        self.rgb_renderer.update_scene(self.data, camera=self.rgb_camera_id)
        rgb_image = self.rgb_renderer.render()
        
        # 简化的深度获取方法
        try:
            # 使用RGB渲染器的现有功能获取深度
            self.depth_renderer.update_scene(self.data, camera=self.depth_camera_id)
            
            # 尝试使用渲染器的深度功能
            if hasattr(self.depth_renderer, 'render'):
                # 先渲染RGB图像
                depth_rgb = self.depth_renderer.render()
                
                # 尝试获取深度缓冲区
                depth_buffer = None
                if hasattr(self.depth_renderer, 'depth'):
                    depth_buffer = self.depth_renderer.depth
                
                if depth_buffer is not None and depth_buffer.size > 0:
                    # 成功获取深度数据
                    if depth_buffer.ndim == 1:
                        # 重塑为图像格式
                        depth_buffer = depth_buffer.reshape(self.depth_resolution[1], self.depth_resolution[0])
                    
                    # 翻转Y轴
                    depth_buffer = np.flipud(depth_buffer.copy())
                else:
                    # 降级到合成深度
                    print("⚠️ 深度缓冲区无效，使用合成深度")
                    depth_buffer = self._generate_synthetic_depth(rgb_image)
            else:
                # 降级到合成深度
                print("⚠️ 渲染器不支持深度，使用合成深度")
                depth_buffer = self._generate_synthetic_depth(rgb_image)
                
        except Exception as e:
            print(f"⚠️ 深度渲染失败: {e}")
            # 直接使用合成深度
            depth_buffer = self._generate_synthetic_depth(rgb_image)
        
        # 转换深度图像到实际距离
        depth_meters = self._process_depth_image(depth_buffer)
        depth_raw = (depth_meters * 1000).astype(np.uint16)  # 转换为毫米
        
        # 添加噪声模拟真实传感器
        rgb_image = self._add_rgb_noise(rgb_image)
        depth_meters = self._add_depth_noise(depth_meters)
        
        return {
            'rgb': rgb_image,
            'depth': depth_meters,
            'depth_raw': depth_raw,
            'timestamp': self.data.time
        }
    
    def _process_depth_image(self, depth_image: np.ndarray) -> np.ndarray:
        """
        处理MuJoCo的深度图像，转换为真实距离
        
        Args:
            depth_image: MuJoCo渲染的深度图像
            
        Returns:
            深度图像，单位米
        """
        # MuJoCo的深度图像需要转换
        # 这里使用near和far平面来映射深度值
        near = 0.01  # 近平面
        far = 10.0   # 远平面
        
        # 将归一化深度转换为实际距离
        depth_meters = near / (1.0 - depth_image * (1.0 - near / far))
        
        # 限制深度范围
        depth_meters = np.clip(depth_meters, self.depth_range[0], self.depth_range[1])
        
        # 模拟RealSense的深度精度限制
        depth_meters = np.round(depth_meters, 3)  # 毫米级精度
        
        return depth_meters.astype(np.float32)
    
    def _add_rgb_noise(self, rgb_image: np.ndarray) -> np.ndarray:
        """
        为RGB图像添加真实传感器噪声
        
        Args:
            rgb_image: 输入RGB图像
            
        Returns:
            添加噪声后的RGB图像
        """
        # 添加高斯噪声
        noise = np.random.normal(0, 2, rgb_image.shape).astype(np.float32)
        noisy_image = rgb_image.astype(np.float32) + noise
        
        # 限制像素值范围
        noisy_image = np.clip(noisy_image, 0, 255)
        
        return noisy_image.astype(np.uint8)
    
    def _add_depth_noise(self, depth_image: np.ndarray) -> np.ndarray:
        """
        为深度图像添加真实传感器噪声
        
        Args:
            depth_image: 输入深度图像
            
        Returns:
            添加噪声后的深度图像
        """
        # RealSense深度噪声模型
        # 噪声随距离增加
        noise_std = 0.001 + 0.0002 * depth_image  # 基础噪声 + 距离相关噪声
        noise = np.random.normal(0, noise_std)
        
        noisy_depth = depth_image + noise
        
        # 限制深度范围
        noisy_depth = np.clip(noisy_depth, self.depth_range[0], self.depth_range[1])
        
        # 模拟深度传感器的空洞（无效测量）
        # 在远距离和反射表面容易出现
        invalid_mask = (
            (depth_image > 5.0) & (np.random.random(depth_image.shape) < 0.02)
        ) | (depth_image > self.depth_range[1] * 0.9)
        
        noisy_depth[invalid_mask] = 0.0  # 设置为无效深度
        
        return noisy_depth.astype(np.float32)
    
    def get_camera_pose(self) -> Dict[str, np.ndarray]:
        """
        获取相机在世界坐标系下的位姿
        
        Returns:
            Dict包含:
                - 'rgb_pose': RGB相机的4x4变换矩阵
                - 'depth_pose': 深度相机的4x4变换矩阵
        """
        # 获取RGB相机位姿
        rgb_pos = self.data.cam_xpos[self.rgb_camera_id]
        rgb_mat = self.data.cam_xmat[self.rgb_camera_id].reshape(3, 3)
        
        rgb_pose = np.eye(4)
        rgb_pose[:3, :3] = rgb_mat
        rgb_pose[:3, 3] = rgb_pos
        
        # 获取深度相机位姿 
        depth_pos = self.data.cam_xpos[self.depth_camera_id]
        depth_mat = self.data.cam_xmat[self.depth_camera_id].reshape(3, 3)
        
        depth_pose = np.eye(4)
        depth_pose[:3, :3] = depth_mat
        depth_pose[:3, 3] = depth_pos
        
        return {
            'rgb_pose': rgb_pose,
            'depth_pose': depth_pose
        }
    
    def pixel_to_world(self, u: int, v: int, depth: float, use_rgb: bool = True) -> np.ndarray:
        """
        将像素坐标和深度转换为世界坐标
        
        Args:
            u, v: 像素坐标
            depth: 深度值（米）
            use_rgb: 是否使用RGB相机参数
            
        Returns:
            世界坐标 (x, y, z)
        """
        # 选择相机参数
        intrinsics = self.rgb_intrinsics if use_rgb else self.depth_intrinsics
        camera_id = self.rgb_camera_id if use_rgb else self.depth_camera_id
        
        # 像素坐标转相机坐标
        x_cam = (u - intrinsics['cx']) * depth / intrinsics['fx']
        y_cam = (v - intrinsics['cy']) * depth / intrinsics['fy']
        z_cam = depth
        
        point_cam = np.array([x_cam, y_cam, z_cam, 1.0])
        
        # 相机坐标转世界坐标
        camera_pose = self.get_camera_pose()
        pose_matrix = camera_pose['rgb_pose'] if use_rgb else camera_pose['depth_pose']
        
        point_world = pose_matrix @ point_cam
        
        return point_world[:3]
    
    def world_to_pixel(self, world_point: np.ndarray, use_rgb: bool = True) -> Tuple[int, int, float]:
        """
        将世界坐标转换为像素坐标
        
        Args:
            world_point: 世界坐标 (x, y, z)
            use_rgb: 是否使用RGB相机参数
            
        Returns:
            (u, v, depth) 像素坐标和深度
        """
        # 选择相机参数
        intrinsics = self.rgb_intrinsics if use_rgb else self.depth_intrinsics
        camera_pose = self.get_camera_pose()
        pose_matrix = camera_pose['rgb_pose'] if use_rgb else camera_pose['depth_pose']
        
        # 世界坐标转相机坐标
        world_homogeneous = np.array([*world_point, 1.0])
        camera_homogeneous = np.linalg.inv(pose_matrix) @ world_homogeneous
        
        x_cam, y_cam, z_cam = camera_homogeneous[:3]
        
        # 相机坐标转像素坐标
        u = int(x_cam * intrinsics['fx'] / z_cam + intrinsics['cx'])
        v = int(y_cam * intrinsics['fy'] / z_cam + intrinsics['cy'])
        
        return u, v, z_cam
    
    def get_intrinsics(self) -> Dict[str, Dict[str, float]]:
        """
        获取相机内参
        
        Returns:
            Dict包含RGB和深度相机内参
        """
        return {
            'rgb': self.rgb_intrinsics.copy(),
            'depth': self.depth_intrinsics.copy()
        }
    
    def get_point_cloud(self, depth_image: np.ndarray, rgb_image: Optional[np.ndarray] = None) -> np.ndarray:
        """
        从深度图像生成点云
        
        Args:
            depth_image: 深度图像
            rgb_image: RGB图像（可选，用于着色）
            
        Returns:
            点云数组 (N, 3) 或 (N, 6) 如果包含颜色
        """
        height, width = depth_image.shape
        intrinsics = self.depth_intrinsics
        
        # 生成像素坐标网格
        u, v = np.meshgrid(np.arange(width), np.arange(height))
        
        # 过滤有效深度点
        valid_mask = (depth_image > 0) & (depth_image < self.depth_range[1])
        
        u_valid = u[valid_mask]
        v_valid = v[valid_mask]
        depth_valid = depth_image[valid_mask]
        
        # 像素坐标转相机坐标
        x_cam = (u_valid - intrinsics['cx']) * depth_valid / intrinsics['fx']
        y_cam = (v_valid - intrinsics['cy']) * depth_valid / intrinsics['fy']
        z_cam = depth_valid
        
        # 相机坐标转世界坐标
        points_cam = np.vstack([x_cam, y_cam, z_cam, np.ones_like(x_cam)])
        camera_pose = self.get_camera_pose()['depth_pose']
        points_world = (camera_pose @ points_cam)[:3].T
        
        # 如果提供了RGB图像，添加颜色信息
        if rgb_image is not None:
            colors = rgb_image[valid_mask] / 255.0  # 归一化到[0,1]
            points_with_color = np.hstack([points_world, colors])
            return points_with_color
        
        return points_world 

    def _generate_synthetic_depth(self, rgb_image: np.ndarray) -> np.ndarray:
        """
        生成合成深度图像（备用方法）
        
        Args:
            rgb_image: RGB图像
            
        Returns:
            合成的深度图像
        """
        h, w = rgb_image.shape[:2]
        
        # 基于图像内容生成深度估计
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        
        # 使用边缘检测和距离变换生成深度感
        edges = cv2.Canny(gray, 50, 150)
        distance_transform = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)
        
        # 归一化到合理的深度范围
        if np.max(distance_transform) > 0:
            depth_synthetic = distance_transform / np.max(distance_transform)
        else:
            depth_synthetic = np.ones_like(distance_transform) * 0.5
            
        depth_synthetic = self.depth_range[0] + depth_synthetic * (self.depth_range[1] - self.depth_range[0])
        
        # 添加一些深度变化
        y_coords, x_coords = np.mgrid[0:h, 0:w]
        center_y, center_x = h // 2, w // 2
        
        # 径向深度变化（中心近，边缘远）
        radial_dist = np.sqrt((y_coords - center_y) ** 2 + (x_coords - center_x) ** 2)
        if np.max(radial_dist) > 0:
            radial_dist = radial_dist / np.max(radial_dist)
        
        depth_synthetic += radial_dist * 0.5  # 添加径向深度变化
        
        # 确保在有效范围内
        depth_synthetic = np.clip(depth_synthetic, self.depth_range[0], self.depth_range[1])
        
        return depth_synthetic.astype(np.float32) 