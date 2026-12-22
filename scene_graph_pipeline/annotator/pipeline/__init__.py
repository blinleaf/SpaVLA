"""
Pipeline核心模块

包含四个主要pipeline：
1. calibration - 相机标定pipeline
2. metric_3d - 物体3D度量pipeline
3. object_tracking - 跨视角物体追踪pipeline
4. subtasks - 子任务标注解析与可视化pipeline
"""

__all__ = ['calibration', 'metric_3d', 'object_tracking', 'subtasks']
