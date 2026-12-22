"""
Object Tracking Pipeline

跨视角物体追踪模块，包括：
1. 单相机local track管理
2. 几何门控（极线约束、重投影）
3. 外观embedding匹配
4. 全局ID管理（3D Kalman Filter）
5. 大模型辅助消歧

Usage:
    from annotator.pipeline.object_tracking import MultiViewTracker

    tracker = MultiViewTracker(config)
    results = tracker.track(episode_data, metric_results)
"""

__all__ = ['local_tracker', 'geometric_matcher', 'appearance_matcher', 'global_id_manager', 'llm_disambiguator']
