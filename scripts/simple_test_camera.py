#!/usr/bin/env python3
"""
MuJoCo相机视觉系统测试工具
支持基础环境测试和相机信息显示
"""

import mujoco
import mujoco.viewer
import numpy as np
import cv2
import time
import threading


def test_gymnasium_basic():
    """测试gymnasium基础环境"""
    print("\n🧪 测试gymnasium基础环境...")
    
    try:
        import gymnasium as gym
        import panda_mujoco_gym
        
        env = gym.make("FrankaShelfPNPDense-v0", render_mode="human")
        obs = env.reset()
        
        print("✅ Gymnasium环境创建成功") 
        print("🎮 请测试鼠标交互...")
        
        for i in range(50):  # 5秒测试
            action = env.action_space.sample() * 0.01
            env.step(action)
            env.render()
            time.sleep(0.1)
        
        env.close()
        print("✅ Gymnasium基础环境测试完成")
        return True
        
    except Exception as e:
        print(f"❌ Gymnasium基础环境测试失败: {e}")
        return False


def test_vision_environment():
    """测试视觉环境和相机信息"""
    print("\n📷 测试视觉环境和相机信息...")
    
    try:
        from panda_mujoco_gym.envs import VisionBasedFrankaShelfPNPEnv
        
        # 创建视觉环境
        env = VisionBasedFrankaShelfPNPEnv(
            reward_type="dense",
            enable_vision_debug=True,
            vision_update_freq=2,
            render_mode="human"
        )
        
        print("✅ 视觉环境创建成功")
        
        # 重置环境
        obs = env.reset()
        if isinstance(obs, tuple):
            obs, _ = obs
        
        print("✅ 环境重置完成")
        print("💡 提示：在MuJoCo窗口中按Tab键可以切换到相机视角")
        print("📹 开始相机信息显示测试...")
        
        # 启动相机显示窗口（不使用线程，直接在主循环中处理）
        camera_display_active = True
        
        print("\n🎮 控制说明:")
        print("- 在MuJoCo窗口中用鼠标拖拽查看不同角度")
        print("- 按 'Tab' 键切换到相机视角")
        print("- 相机窗口会实时显示RGB和深度图像")
        print("- 按 'ESC' 或关闭窗口退出")
        
        # 主测试循环
        step_count = 0
        frame_count = 0
        last_debug_time = time.time()
        
        try:
            while step_count < 500:  # 运行50秒
                # 执行小幅随机动作
                action = env.action_space.sample() * 0.02
                obs, reward, terminated, truncated, info = env.step(action)
                
                # 渲染主视图
                env.render()
                
                # 处理相机显示
                if camera_display_active and step_count % 2 == 0:  # 每2步更新一次相机
                    try:
                        _update_camera_display(env, frame_count)
                        frame_count += 1
                        
                        # 检查ESC键退出
                        key = cv2.waitKey(1) & 0xFF
                        if key == 27:  # ESC键
                            break
                        elif key == ord('s'):  # S键保存图像
                            _save_debug_images_safe(env, frame_count)
                            
                    except Exception as e:
                        print(f"相机显示错误: {e}")
                        # 关闭有问题的窗口，继续运行
                        cv2.destroyAllWindows()
                        camera_display_active = False
                
                # 每隔一段时间打印状态
                if step_count % 50 == 0:
                    _print_camera_status(env, step_count, reward, info)
                
                # 调试信息（每10秒打印一次）
                current_time = time.time()
                if current_time - last_debug_time > 10.0:
                    _print_debug_info_safe(env, frame_count)
                    last_debug_time = current_time
                
                step_count += 1
                time.sleep(0.1)
                
                # 检查是否需要重置
                if terminated or truncated:
                    print("🔄 任务完成，重置环境...")
                    obs = env.reset()
                    if isinstance(obs, tuple):
                        obs, _ = obs
                
        except KeyboardInterrupt:
            print("\n⏹️ 用户中断测试")
        
        # 清理
        cv2.destroyAllWindows()
        env.close()
        print("✅ 视觉环境测试完成")
        return True
        
    except Exception as e:
        print(f"❌ 视觉环境测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def _update_camera_display(env, frame_count):
    """更新相机显示（在主线程中调用）"""
    try:
        # 更新视觉观测
        env._update_vision_observations()
        vision_data = env.get_latest_vision_data()
        
        # 显示RGB图像
        if vision_data.get('rgb_image') is not None:
            rgb_image = vision_data['rgb_image']
            
            # 添加检测结果可视化
            display_image = rgb_image.copy()
            if vision_data.get('detected_objects'):
                display_image = env.object_detector.visualize_detection_results(
                    rgb_image, vision_data['detected_objects']
                )
            
            # 添加状态信息
            _add_camera_info_overlay(display_image, vision_data, frame_count)
            
            # 显示RGB窗口
            cv2.imshow('Camera RGB View', cv2.cvtColor(display_image, cv2.COLOR_RGB2BGR))
        
        # 显示深度图像
        if vision_data.get('depth_image') is not None:
            try:
                depth_colored = env.depth_processor.visualize_depth(vision_data['depth_image'])
                
                # 添加深度统计信息
                depth_stats = _get_depth_statistics_safe(vision_data['depth_image'])
                _add_depth_info_overlay(depth_colored, depth_stats)
                
                cv2.imshow('Camera Depth View', depth_colored)
            except Exception as e:
                print(f"深度图像显示错误: {e}")
                
    except Exception as e:
        print(f"相机显示更新失败: {e}")


def _add_camera_info_overlay(image, vision_data, frame_count):
    """在图像上添加相机信息"""
    try:
        h, w = image.shape[:2]
        
        # 添加基本信息
        info_lines = [
            f"Frame: {frame_count}",
            f"Resolution: {w}x{h}",
            f"Objects: {len(vision_data['detected_objects']) if vision_data['detected_objects'] else 0}",
            f"Time: {time.strftime('%H:%M:%S')}"
        ]
        
        # 在图像左上角显示信息
        for i, line in enumerate(info_lines):
            y_pos = 25 + i * 25
            cv2.putText(image, line, (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # 显示检测到的物体信息
        if vision_data['detected_objects']:
            y_offset = 25 + len(info_lines) * 25 + 10
            cv2.putText(image, "Detected Objects:", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            for i, obj in enumerate(vision_data['detected_objects'][:5]):  # 最多显示5个
                obj_info = f"  {obj.color}: {obj.confidence:.2f}"
                y_pos = y_offset + 25 + i * 20
                cv2.putText(image, obj_info, (10, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # 添加控制提示
        controls = ["ESC: Exit", "S: Save Images"]
        for i, control in enumerate(controls):
            y_pos = h - 40 + i * 20
            cv2.putText(image, control, (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
    except Exception as e:
        print(f"添加相机信息失败: {e}")


def _add_depth_info_overlay(depth_colored, depth_stats):
    """在深度图像上添加统计信息"""
    try:
        h, w = depth_colored.shape[:2]
        
        info_lines = [
            f"Min: {depth_stats['min']:.2f}m",
            f"Max: {depth_stats['max']:.2f}m",
            f"Mean: {depth_stats['mean']:.2f}m",
            f"Valid: {depth_stats['valid_pixels']:.1f}%"
        ]
        
        for i, line in enumerate(info_lines):
            y_pos = 25 + i * 25
            cv2.putText(depth_colored, line, (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
    except Exception as e:
        print(f"添加深度信息失败: {e}")


def _get_depth_statistics_safe(depth_image):
    """安全的深度图像统计信息获取"""
    try:
        if depth_image is None or depth_image.size == 0:
            return {'min': 0.0, 'max': 0.0, 'mean': 0.0, 'valid_pixels': 0.0}
            
        # 创建有效像素掩码
        valid_mask = (depth_image > 0) & (~np.isnan(depth_image)) & (~np.isinf(depth_image))
        
        if not np.any(valid_mask):
            return {'min': 0.0, 'max': 0.0, 'mean': 0.0, 'valid_pixels': 0.0}
        
        valid_depths = depth_image[valid_mask]
        
        return {
            'min': float(np.min(valid_depths)),
            'max': float(np.max(valid_depths)),
            'mean': float(np.mean(valid_depths)),
            'valid_pixels': float(np.sum(valid_mask) / depth_image.size * 100)
        }
        
    except Exception as e:
        print(f"深度统计计算失败: {e}")
        return {'min': 0.0, 'max': 0.0, 'mean': 0.0, 'valid_pixels': 0.0}


def _print_debug_info_safe(env, frame_count):
    """安全的调试信息打印"""
    try:
        print(f"\n🔍 调试信息 (Frame {frame_count}):")
        print(f"   相机传感器: {'✅ 在线' if hasattr(env, 'camera_sensor') and env.camera_sensor else '❌ 离线'}")
        
        # 安全获取视觉数据
        try:
            vision_data = env.get_latest_vision_data()
            
            if vision_data.get('rgb_image') is not None:
                rgb_shape = vision_data['rgb_image'].shape
                print(f"   RGB图像: {rgb_shape}, 类型: {vision_data['rgb_image'].dtype}")
            else:
                print("   RGB图像: None")
                
            if vision_data.get('depth_image') is not None:
                depth_shape = vision_data['depth_image'].shape
                depth_stats = _get_depth_statistics_safe(vision_data['depth_image'])
                print(f"   深度图像: {depth_shape}, 有效像素: {depth_stats['valid_pixels']:.1f}%")
            else:
                print("   深度图像: None")
                
            detected_count = len(vision_data.get('detected_objects', []))
            print(f"   检测物体: {detected_count}")
            
        except Exception as e:
            print(f"   视觉数据获取失败: {e}")
        
    except Exception as e:
        print(f"调试信息打印失败: {e}")


def _save_debug_images_safe(env, frame_count):
    """安全的图像保存"""
    try:
        vision_data = env.get_latest_vision_data()
        
        import os
        save_dir = "debug_images"
        os.makedirs(save_dir, exist_ok=True)
        
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        
        # 保存RGB图像
        if vision_data.get('rgb_image') is not None:
            rgb_path = os.path.join(save_dir, f"rgb_{timestamp}_frame{frame_count}.png")
            cv2.imwrite(rgb_path, cv2.cvtColor(vision_data['rgb_image'], cv2.COLOR_RGB2BGR))
            print(f"💾 保存RGB图像: {rgb_path}")
        
        # 保存深度图像
        if vision_data.get('depth_image') is not None:
            depth_img = vision_data['depth_image']
            if np.max(depth_img) > np.min(depth_img):
                depth_normalized = ((depth_img - np.min(depth_img)) / 
                                  (np.max(depth_img) - np.min(depth_img)) * 255).astype(np.uint8)
            else:
                depth_normalized = np.ones_like(depth_img, dtype=np.uint8) * 128
            depth_path = os.path.join(save_dir, f"depth_{timestamp}_frame{frame_count}.png")
            cv2.imwrite(depth_path, depth_normalized)
            print(f"💾 保存深度图像: {depth_path}")
            
    except Exception as e:
        print(f"保存图像失败: {e}")


def _print_camera_status(env, step, reward, info):
    """打印相机状态信息"""
    try:
        vision_data = env.get_latest_vision_data()
        detected_count = len(vision_data['detected_objects']) if vision_data['detected_objects'] else 0
        
        # 获取相机基本信息
        camera_info = ""
        if hasattr(env, 'camera_sensor') and env.camera_sensor:
            camera_info = "✅ 相机在线"
        else:
            camera_info = "⚠️ 相机离线"
        
        print(f"\n📊 步骤 {step} | 奖励: {reward:.3f} | {camera_info} | "
              f"检测物体: {detected_count} | 成功: {info.get('is_success', False)}")
        
        # 显示检测到的物体详情
        if vision_data['detected_objects']:
            objects_info = ", ".join([f"{obj.color}({obj.confidence:.2f})" 
                                    for obj in vision_data['detected_objects'][:3]])
            print(f"   🎯 物体: {objects_info}")
        
    except Exception as e:
        print(f"状态打印失败: {e}")


def quick_camera_check():
    """快速相机检查"""
    print("\n🔍 快速相机系统检查...")
    
    try:
        # 检查依赖
        import cv2
        print("✅ OpenCV 已安装")
        
        from panda_mujoco_gym.vision import RealSenseCamera, ObjectDetector, DepthProcessor
        print("✅ 视觉模块可用")
        
        from panda_mujoco_gym.envs import VisionBasedFrankaShelfPNPEnv
        print("✅ 视觉环境可用")
        
        # 测试组件创建
        detector = ObjectDetector()
        depth_processor = DepthProcessor()
        print("✅ 视觉组件创建成功")
        
        return True
        
    except Exception as e:
        print(f"❌ 相机系统检查失败: {e}")
        return False


def main():
    """主函数"""
    print("🔧 MuJoCo相机视觉系统测试工具")
    print("=" * 50)
    
    # 选择测试模式
    print("\n请选择测试模式:")
    print("1. 基础Gymnasium环境测试")
    print("2. 视觉环境和相机信息测试 (推荐)")
    print("3. 快速相机系统检查")
    
    choice = input("\n请输入选择 (1-3): ").strip()
    
    if choice == "1":
        success = test_gymnasium_basic()
    elif choice == "3":
        success = quick_camera_check()
    else:  # 默认选择视觉测试
        print(f"\n🎥 启动视觉环境测试...")
        print("💡 提示：确保已安装所需依赖 (cv2, numpy)")
        success = test_vision_environment()
    
    if success:
        print(f"\n🎉 测试完成!")
    else:
        print(f"\n❌ 测试失败!")
    
    return success


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
    
