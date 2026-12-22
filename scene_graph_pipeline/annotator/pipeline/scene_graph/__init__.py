"""
Scene Graph Pipeline

流程：
1. object_identifier: LLM识别图像中的物体（排除EEF gripper）
2. scene_graph_builder: 结合检测结果构建scene graph（支持2D和3D）
3. spatial_qa_generator: 从scene graph生成空间关系QA对

两种构建模式：
- 2D模式（SceneGraphBuilder）: 基于图像坐标的bbox
- 3D模式（SceneGraphBuilder3D）: 基于世界坐标的metric estimation结果
"""

from .object_identifier import ObjectIdentifier
from .scene_graph_builder import (
    SceneGraph,
    SceneGraphBuilder,
    SceneGraphBuilder3D,
    ObjectNode,
    ObjectNode3D,
    BBox,
    BBox3D,
    SpatialRelation,
)
from .hybrid_scene_graph import (
    AXIS_CONVENTION,
    FrameGeometry,
    HybridObjectNode,
    HybridSceneGraph,
    build_hybrid_scene_graph,
)

__all__ = [
    "ObjectIdentifier",
    "SceneGraph",
    "SceneGraphBuilder",
    "SceneGraphBuilder3D",
    "ObjectNode",
    "ObjectNode3D",
    "BBox",
    "BBox3D",
    "SpatialRelation",
    "AXIS_CONVENTION",
    "FrameGeometry",
    "HybridObjectNode",
    "HybridSceneGraph",
    "build_hybrid_scene_graph",
]
