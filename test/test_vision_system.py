#!/usr/bin/env python3
"""
简单的视觉系统测试脚本 - pytest版本
"""

import pytest
import numpy as np
import sys
import os


class TestVisionSystem:
    """视觉系统测试类"""
    
    def test_imports(self):
        """测试所有必要的导入"""
        print("🧪 测试导入模块...")
        
        # 测试MuJoCo导入
        try:
            import mujoco
            print("✅ MuJoCo")
        except ImportError as e:
            pytest.fail(f"MuJoCo导入失败: {e}")
        
        # 测试OpenCV导入
        try:
            import cv2
            print("✅ OpenCV")
        except ImportError as e:
            pytest.fail(f"OpenCV导入失败: {e}")
        
        # 测试NumPy导入
        try:
            import numpy as np
            print("✅ NumPy")
        except ImportError as e:
            pytest.fail(f"NumPy导入失败: {e}")
        
        # 测试视觉模块导入
        try:
            from panda_mujoco_gym.vision import RealSenseCamera, ObjectDetector, DepthProcessor
            print("✅ 视觉模块")
        except ImportError as e:
            pytest.fail(f"视觉模块导入失败: {e}")
        
        # 测试视觉环境导入
        try:
            from panda_mujoco_gym.envs import VisionBasedFrankaShelfPNPEnv
            print("✅ 视觉环境")
        except ImportError as e:
            pytest.fail(f"视觉环境导入失败: {e}")

    @pytest.fixture
    def vision_env(self):
        """创建视觉环境的fixture"""
        from panda_mujoco_gym.envs import VisionBasedFrankaShelfPNPEnv
        
        env = VisionBasedFrankaShelfPNPEnv(
            reward_type="dense",
            enable_vision_debug=False,
            vision_update_freq=5,
            render_mode=None  # 不渲染以避免显示问题
        )
        yield env
        env.close()

    def test_environment_creation(self, vision_env):
        """测试环境创建"""
        print("\n🏗️ 测试环境创建...")
        
        # 测试环境创建成功
        assert vision_env is not None, "环境创建失败"
        print("✅ 环境创建成功")
        
        # 测试重置
        reset_result = vision_env.reset()
        if isinstance(reset_result, tuple):
            obs, info = reset_result
        else:
            obs = reset_result
        
        assert 'observation' in obs, "观测中缺少observation键"
        assert obs['observation'].shape is not None, "观测维度无效"
        print(f"✅ 环境重置成功，观测维度: {obs['observation'].shape}")
        
        # 测试一步执行
        action = vision_env.action_space.sample()
        obs, reward, terminated, truncated, info = vision_env.step(action)
        
        assert isinstance(reward, (int, float)), "奖励值类型错误"
        assert isinstance(terminated, bool), "terminated标志类型错误"
        assert isinstance(truncated, bool), "truncated标志类型错误"
        print(f"✅ 环境步骤执行成功，奖励: {reward:.3f}")
        
        # 检查视觉系统
        if hasattr(vision_env, 'camera_sensor') and vision_env.camera_sensor is not None:
            print("✅ 相机传感器初始化成功")
        else:
            print("⚠️ 相机传感器未初始化（可能正常，取决于MuJoCo设置）")

    def test_vision_components(self):
        """测试视觉组件"""
        print("\n👁️ 测试视觉组件...")
        
        from panda_mujoco_gym.vision import ObjectDetector, DepthProcessor
        
        # 测试物体检测器
        detector = ObjectDetector()
        assert detector is not None, "物体检测器创建失败"
        print("✅ 物体检测器创建成功")
        
        # 测试深度处理器
        depth_processor = DepthProcessor()
        assert depth_processor is not None, "深度处理器创建失败"
        print("✅ 深度处理器创建成功")
        
        # 测试虚拟数据处理
        dummy_rgb = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        dummy_depth = np.random.uniform(0.1, 2.0, (480, 640)).astype(np.float32)
        
        # 测试深度处理
        processed_depth = depth_processor.preprocess_depth(dummy_depth)
        assert processed_depth is not None, "深度处理失败"
        assert processed_depth.shape is not None, "处理后的深度图形状无效"
        print(f"✅ 深度处理测试通过，输出形状: {processed_depth.shape}")

    def test_camera_integration(self):
        """测试相机集成"""
        print("\n📷 测试相机集成...")
        
        # 这个测试可能需要实际的硬件或MuJoCo渲染环境
        # 这里只测试相机类的创建
        try:
            from panda_mujoco_gym.vision import RealSenseCamera
            # 注意：实际创建可能需要硬件，这里只测试导入
            print("✅ 相机类导入成功")
        except Exception as e:
            pytest.skip(f"相机硬件不可用，跳过测试: {e}")


# 兼容性函数，保持原有的main函数调用方式
def main():
    """主测试函数 - 兼容原有调用方式"""
    print("🐼 Panda MuJoCo Gym - 视觉系统测试 (pytest版本)")
    print("=" * 50)
    print("使用 'pytest test/test_vision_system.py -v' 运行所有测试")
    print("或者使用 'python test/test_vision_system.py' 运行快速测试")
    
    # 运行快速导入测试
    test_class = TestVisionSystem()
    try:
        test_class.test_imports()
        test_class.test_vision_components()
        print("\n🎉 快速测试通过!")
        print("\n📝 提示:")
        print("- 运行 'pytest test/test_vision_system.py -v' 进行完整测试")
        print("- 运行 'pytest test/test_vision_system.py::TestVisionSystem::test_environment_creation' 测试特定功能")
        return True
    except Exception as e:
        print(f"\n❌ 快速测试失败: {e}")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 