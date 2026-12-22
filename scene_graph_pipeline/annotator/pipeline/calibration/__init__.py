"""
Calibration Pipeline

相机标定模块，包括：
1. EEF追踪和检测
2. RANSAC DLT初始化
3. Bundle Adjustment优化
4. 深度尺度校正
5. 标定质量检查

Usage:
    from annotator.pipeline.calibration import CameraCalibrator

    calibrator = CameraCalibrator(config)
    results = calibrator.calibrate(episode_data)
"""

__all__ = ['camera_calibrator', 'eef_tracker', 'dlt_solver', 'ba_optimizer', 'depth_scaler', 'quality_check']
