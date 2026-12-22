"""
Scene Graph Builder - 从检测结果构建场景图

功能：
- 接收Grounding DINO/SAM2的检测结果
- 支持2D（图像坐标）和3D（世界坐标）空间关系
- 计算物体间的空间关系
- 构建结构化的场景图

Usage:
    from annotator.pipeline.scene_graph import SceneGraphBuilder, SceneGraphBuilder3D

    # 2D场景图（基于bbox）
    builder = SceneGraphBuilder()
    scene_graph = builder.build(detection_result, image_size=(480, 640))

    # 3D场景图（基于world xyz）
    builder_3d = SceneGraphBuilder3D()
    scene_graph = builder_3d.build_from_metrics(object_metrics)

    # 查询空间关系
    relations = scene_graph.get_relations('cup')
    # {'apple': 'left_of', 'table': 'on'}
"""

import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Set, Union
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class BBox:
    """2D边界框"""
    x1: float  # left
    y1: float  # top
    x2: float  # right
    y2: float  # bottom

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def bottom(self) -> float:
        return self.y2

    @property
    def top(self) -> float:
        return self.y1


@dataclass
class BBox3D:
    """3D边界框（世界坐标系）"""
    center: np.ndarray  # (3,) xyz
    extents: np.ndarray  # (3,) length, width, height
    rotation: Optional[np.ndarray] = None  # (3, 3) 旋转矩阵（可选）

    @property
    def x(self) -> float:
        return float(self.center[0])

    @property
    def y(self) -> float:
        return float(self.center[1])

    @property
    def z(self) -> float:
        return float(self.center[2])

    @property
    def length(self) -> float:
        return float(self.extents[0])

    @property
    def width(self) -> float:
        return float(self.extents[1])

    @property
    def height(self) -> float:
        return float(self.extents[2])

    @property
    def volume(self) -> float:
        return float(np.prod(self.extents))

    def distance_to(self, other: 'BBox3D') -> float:
        """计算到另一个bbox的距离"""
        return float(np.linalg.norm(self.center - other.center))


@dataclass
class ObjectNode:
    """场景图中的物体节点（2D）"""
    id: int
    label: str
    bbox: BBox
    confidence: float
    mask: Optional[np.ndarray] = None
    attributes: Dict = field(default_factory=dict)


@dataclass
class ObjectNode3D:
    """场景图中的物体节点（3D，包含世界坐标）"""
    id: int
    label: str
    bbox_2d: Optional[BBox] = None  # 2D bbox（图像坐标）
    bbox_3d: Optional[BBox3D] = None  # 3D bbox（世界坐标）
    center_world: Optional[np.ndarray] = None  # (3,) 世界坐标中心
    confidence: float = 1.0
    mask: Optional[np.ndarray] = None
    attributes: Dict = field(default_factory=dict)

    @property
    def has_3d(self) -> bool:
        return self.center_world is not None or self.bbox_3d is not None

    @property
    def position(self) -> Optional[np.ndarray]:
        """获取3D位置"""
        if self.bbox_3d is not None:
            return self.bbox_3d.center
        return self.center_world


@dataclass
class SpatialRelation:
    """空间关系"""
    subject: str  # 主体物体
    relation: str  # 关系类型
    object: str   # 客体物体
    confidence: float = 1.0

    def to_dict(self) -> Dict:
        return {
            'subject': self.subject,
            'relation': self.relation,
            'object': self.object,
            'confidence': self.confidence
        }

    def to_triple(self) -> Tuple[str, str, str]:
        return (self.subject, self.relation, self.object)

    def __str__(self) -> str:
        return f"({self.subject}, {self.relation}, {self.object})"


class SceneGraph:
    """场景图（支持2D和3D）"""

    def __init__(self, is_3d: bool = False):
        self.is_3d = is_3d
        self.nodes: Dict[int, Union[ObjectNode, ObjectNode3D]] = {}
        self.relations: List[SpatialRelation] = []
        self._label_to_ids: Dict[str, List[int]] = {}

    def add_node(self, node: Union[ObjectNode, ObjectNode3D]):
        """添加节点"""
        self.nodes[node.id] = node
        if node.label not in self._label_to_ids:
            self._label_to_ids[node.label] = []
        self._label_to_ids[node.label].append(node.id)

    def add_relation(self, relation: SpatialRelation):
        """添加关系"""
        self.relations.append(relation)

    def get_objects(self) -> List[str]:
        """获取所有物体标签"""
        return list(self._label_to_ids.keys())

    def get_node_by_label(self, label: str) -> Optional[Union[ObjectNode, ObjectNode3D]]:
        """根据标签获取节点"""
        ids = self._label_to_ids.get(label, [])
        if ids:
            return self.nodes.get(ids[0])
        return None

    def get_relations_for(self, label: str) -> Dict[str, str]:
        """获取某物体的所有关系"""
        result = {}
        for rel in self.relations:
            if rel.subject == label:
                result[rel.object] = rel.relation
        return result

    def get_all_relations(self) -> List[SpatialRelation]:
        """获取所有关系"""
        return self.relations

    def get_relation_triples(self) -> List[Tuple[str, str, str]]:
        """获取所有关系三元组"""
        return [rel.to_triple() for rel in self.relations]

    def to_dict(self) -> Dict:
        """导出为字典"""
        objects_data = []
        for node in self.nodes.values():
            obj_dict = {
                'id': node.id,
                'label': node.label,
                'confidence': node.confidence,
                'attributes': node.attributes
            }

            if isinstance(node, ObjectNode3D):
                if node.bbox_2d:
                    obj_dict['bbox_2d'] = [node.bbox_2d.x1, node.bbox_2d.y1,
                                           node.bbox_2d.x2, node.bbox_2d.y2]
                if node.center_world is not None:
                    obj_dict['center_world'] = node.center_world.tolist()
                if node.bbox_3d is not None:
                    obj_dict['bbox_3d'] = {
                        'center': node.bbox_3d.center.tolist(),
                        'extents': node.bbox_3d.extents.tolist()
                    }
            elif isinstance(node, ObjectNode):
                obj_dict['bbox'] = [node.bbox.x1, node.bbox.y1,
                                   node.bbox.x2, node.bbox.y2]

            objects_data.append(obj_dict)

        return {
            'is_3d': self.is_3d,
            'objects': objects_data,
            'relations': [rel.to_dict() for rel in self.relations]
        }

    def __repr__(self) -> str:
        mode = "3D" if self.is_3d else "2D"
        return f"SceneGraph({mode}, objects={len(self.nodes)}, relations={len(self.relations)})"


class SceneGraphBuilder:
    """场景图构建器"""

    # 空间关系类型
    RELATION_LEFT_OF = 'left_of'
    RELATION_RIGHT_OF = 'right_of'
    RELATION_ABOVE = 'above'
    RELATION_BELOW = 'below'
    RELATION_ON = 'on'
    RELATION_UNDER = 'under'
    RELATION_IN_FRONT_OF = 'in_front_of'
    RELATION_BEHIND = 'behind'
    RELATION_NEAR = 'near'
    RELATION_INSIDE = 'inside'
    RELATION_CONTAINS = 'contains'

    def __init__(
        self,
        horizontal_threshold: float = 0.3,  # 水平关系阈值（相对于bbox宽度）
        vertical_threshold: float = 0.3,    # 垂直关系阈值（相对于bbox高度）
        overlap_threshold: float = 0.5,     # 重叠阈值（IoU）
        near_threshold: float = 0.2,        # "near"关系的距离阈值（相对于图像对角线）
    ):
        """
        初始化场景图构建器

        Args:
            horizontal_threshold: 判断左右关系的阈值
            vertical_threshold: 判断上下关系的阈值
            overlap_threshold: 判断包含关系的重叠阈值
            near_threshold: 判断"靠近"关系的距离阈值
        """
        self.horizontal_threshold = horizontal_threshold
        self.vertical_threshold = vertical_threshold
        self.overlap_threshold = overlap_threshold
        self.near_threshold = near_threshold

    def build(
        self,
        detection_result: Dict,
        image_size: Optional[Tuple[int, int]] = None
    ) -> SceneGraph:
        """
        从检测结果构建场景图

        Args:
            detection_result: Grounding DINO/SAM2的检测结果
                {
                    'boxes': np.ndarray (N, 4),      # xyxy格式
                    'labels': List[str],             # 标签
                    'detection_scores': np.ndarray,  # 置信度
                    'masks': np.ndarray (optional)   # 分割mask
                }
            image_size: 图像尺寸 (height, width)

        Returns:
            SceneGraph对象
        """
        scene_graph = SceneGraph()

        boxes = detection_result.get('boxes', [])
        labels = detection_result.get('labels', [])
        scores = detection_result.get('detection_scores', detection_result.get('scores', []))
        masks = detection_result.get('masks', None)

        if len(boxes) == 0:
            logger.warning("No detections to build scene graph")
            return scene_graph

        # 创建节点
        for i, (box, label, score) in enumerate(zip(boxes, labels, scores)):
            bbox = BBox(x1=box[0], y1=box[1], x2=box[2], y2=box[3])
            mask = masks[i] if masks is not None else None
            node = ObjectNode(
                id=i,
                label=label,
                bbox=bbox,
                confidence=float(score),
                mask=mask
            )
            scene_graph.add_node(node)

        # 计算图像对角线（用于距离归一化）
        if image_size:
            img_diagonal = np.sqrt(image_size[0]**2 + image_size[1]**2)
        else:
            # 使用所有bbox估计图像大小
            all_boxes = np.array([[n.bbox.x1, n.bbox.y1, n.bbox.x2, n.bbox.y2]
                                   for n in scene_graph.nodes.values()])
            max_x = all_boxes[:, 2].max()
            max_y = all_boxes[:, 3].max()
            img_diagonal = np.sqrt(max_x**2 + max_y**2)

        # 计算空间关系
        nodes = list(scene_graph.nodes.values())
        for i, node_a in enumerate(nodes):
            for j, node_b in enumerate(nodes):
                if i >= j:  # 避免重复计算
                    continue

                relations = self._compute_relations(node_a, node_b, img_diagonal)
                for rel_type in relations:
                    scene_graph.add_relation(SpatialRelation(
                        subject=node_a.label,
                        relation=rel_type,
                        object=node_b.label
                    ))

        logger.info(f"Built scene graph: {scene_graph}")
        return scene_graph

    def build_from_grounded_sam2(
        self,
        client,
        image: np.ndarray,
        text_prompt: str,
        box_threshold: float = 0.25,
        segment: bool = False
    ) -> SceneGraph:
        """
        使用Grounded SAM2客户端构建场景图

        Args:
            client: GroundedSAM2Client实例
            image: 输入图像
            text_prompt: Grounding DINO的prompt
            box_threshold: 检测阈值
            segment: 是否进行分割

        Returns:
            SceneGraph对象
        """
        if segment:
            result = client.detect_and_segment(
                image, text_prompt,
                box_threshold=box_threshold
            )
        else:
            result = client.detect_only(
                image, text_prompt,
                box_threshold=box_threshold
            )

        h, w = image.shape[:2]
        return self.build(result, image_size=(h, w))

    def _compute_relations(
        self,
        node_a: ObjectNode,
        node_b: ObjectNode,
        img_diagonal: float
    ) -> List[str]:
        """计算两个物体间的空间关系"""
        relations = []
        bbox_a = node_a.bbox
        bbox_b = node_b.bbox

        # 计算中心点
        cx_a, cy_a = bbox_a.center
        cx_b, cy_b = bbox_b.center

        # 计算距离
        dx = cx_b - cx_a
        dy = cy_b - cy_a
        distance = np.sqrt(dx**2 + dy**2)

        # 归一化距离
        norm_distance = distance / img_diagonal

        # 计算相对位置阈值
        avg_width = (bbox_a.width + bbox_b.width) / 2
        avg_height = (bbox_a.height + bbox_b.height) / 2

        # 水平关系
        if abs(dx) > avg_width * self.horizontal_threshold:
            if dx > 0:
                relations.append(self.RELATION_LEFT_OF)  # A在B左边
            else:
                relations.append(self.RELATION_RIGHT_OF)  # A在B右边

        # 垂直关系
        if abs(dy) > avg_height * self.vertical_threshold:
            if dy > 0:
                relations.append(self.RELATION_ABOVE)  # A在B上方
            else:
                relations.append(self.RELATION_BELOW)  # A在B下方

        # "on" 关系（A在B上面，且A的底部接近B的顶部）
        if self._is_on(bbox_a, bbox_b):
            relations.append(self.RELATION_ON)

        # 包含关系
        iou = self._compute_iou(bbox_a, bbox_b)
        if iou > self.overlap_threshold:
            # 检查谁包含谁
            if bbox_a.area > bbox_b.area:
                relations.append(self.RELATION_CONTAINS)
            else:
                relations.append(self.RELATION_INSIDE)

        # "near" 关系
        if norm_distance < self.near_threshold:
            if self.RELATION_ON not in relations:  # 避免与"on"重复
                relations.append(self.RELATION_NEAR)

        return relations

    def _is_on(self, bbox_a: BBox, bbox_b: BBox) -> bool:
        """判断A是否在B上面"""
        # A的底部接近B的顶部
        vertical_gap = bbox_a.bottom - bbox_b.top
        # 水平方向有重叠
        horizontal_overlap = min(bbox_a.x2, bbox_b.x2) - max(bbox_a.x1, bbox_b.x1)

        if horizontal_overlap > 0:  # 有水平重叠
            # 允许一定的垂直间隙
            if -0.1 * bbox_b.height < vertical_gap < 0.3 * bbox_b.height:
                return True
        return False

    def _compute_iou(self, bbox_a: BBox, bbox_b: BBox) -> float:
        """计算IoU"""
        x1 = max(bbox_a.x1, bbox_b.x1)
        y1 = max(bbox_a.y1, bbox_b.y1)
        x2 = min(bbox_a.x2, bbox_b.x2)
        y2 = min(bbox_a.y2, bbox_b.y2)

        if x2 < x1 or y2 < y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        union = bbox_a.area + bbox_b.area - intersection

        return intersection / union if union > 0 else 0.0


class SceneGraphBuilder3D:
    """
    3D场景图构建器（基于世界坐标）

    使用metric estimation的结果构建3D场景图，
    空间关系基于真实世界坐标（米为单位）
    """

    # 3D空间关系类型
    RELATION_LEFT_OF = 'left_of'      # x轴负方向
    RELATION_RIGHT_OF = 'right_of'    # x轴正方向
    RELATION_IN_FRONT_OF = 'in_front_of'  # y轴负方向（靠近相机）
    RELATION_BEHIND = 'behind'        # y轴正方向（远离相机）
    RELATION_ABOVE = 'above'          # z轴正方向
    RELATION_BELOW = 'below'          # z轴负方向
    RELATION_ON = 'on'                # 在...上面（接触）
    RELATION_UNDER = 'under'          # 在...下面（被压）
    RELATION_NEAR = 'near'            # 靠近
    RELATION_FAR = 'far'              # 远离
    RELATION_INSIDE = 'inside'        # 在...里面
    RELATION_CONTAINS = 'contains'    # 包含

    def __init__(
        self,
        horizontal_threshold: float = 0.05,  # 水平方向阈值（米）
        depth_threshold: float = 0.05,       # 深度方向阈值（米）
        vertical_threshold: float = 0.03,    # 垂直方向阈值（米）
        near_threshold: float = 0.1,         # "near"关系阈值（米）
        on_vertical_gap: float = 0.02,       # "on"关系的最大垂直间隙（米）
    ):
        """
        初始化3D场景图构建器

        Args:
            horizontal_threshold: 判断左右关系的阈值（米）
            depth_threshold: 判断前后关系的阈值（米）
            vertical_threshold: 判断上下关系的阈值（米）
            near_threshold: 判断"靠近"关系的阈值（米）
            on_vertical_gap: 判断"on"关系的最大垂直间隙（米）
        """
        self.horizontal_threshold = horizontal_threshold
        self.depth_threshold = depth_threshold
        self.vertical_threshold = vertical_threshold
        self.near_threshold = near_threshold
        self.on_vertical_gap = on_vertical_gap

    def build_from_metrics(
        self,
        object_metrics: Dict[str, 'ObjectMetrics'],
        detection_result: Optional[Dict] = None,
        alignment_3d=None,
    ) -> SceneGraph:
        """
        从metric estimation结果构建3D场景图

        Args:
            object_metrics: 物体度量字典 {label: ObjectMetrics}
                ObjectMetrics应包含:
                - center: np.ndarray (3,) 中心（相机系或 base 系）
                - length, width, height: 尺寸
                - confidence: 置信度
            detection_result: 可选的2D检测结果（用于关联bbox）
            alignment_3d: 可选 Alignment3DResult。提供时把相机系 center/OBB 用
                X_base = R_cb @ (scale*X_cam) + t_cb 变换到 base 系再算空间关系。
                空间关系（above/below/in_front_of...）依赖 +Z 朝上的 base 系约定，
                相机系 (+Y 下/+Z 前) 会给出错误关系，故必须先变换。

        Returns:
            SceneGraph对象（3D模式）
        """
        scene_graph = SceneGraph(is_3d=True)

        if len(object_metrics) == 0:
            logger.warning("No object metrics to build 3D scene graph")
            return scene_graph

        # 相机系 → base 系的相似变换（点与方向分别处理）。
        def _to_base_point(p):
            if alignment_3d is None or p is None:
                return np.asarray(p, dtype=np.float64) if p is not None else p
            R = alignment_3d.R_cb
            t = alignment_3d.t_cb
            s = float(alignment_3d.scale)
            return R @ (s * np.asarray(p, dtype=np.float64)) + t

        def _to_base_rot(rot):
            if alignment_3d is None or rot is None:
                return rot
            return alignment_3d.R_cb @ np.asarray(rot, dtype=np.float64)

        # 创建3D节点
        for i, (label, metrics) in enumerate(object_metrics.items()):
            # 提取2D bbox（如果有检测结果）
            bbox_2d = None
            if detection_result is not None:
                labels = detection_result.get('labels', [])
                boxes = detection_result.get('boxes', [])
                for j, det_label in enumerate(labels):
                    if det_label == label:
                        box = boxes[j]
                        bbox_2d = BBox(x1=box[0], y1=box[1], x2=box[2], y2=box[3])
                        break

            center_base = _to_base_point(metrics.center)
            # 创建3D bbox
            bbox_3d = BBox3D(
                center=center_base,
                extents=np.array([metrics.length, metrics.width, metrics.height])
            )

            # 如果有OBB，使用OBB（center/rotation 同步变换到 base 系）
            if hasattr(metrics, 'obb_center') and metrics.obb_center is not None:
                bbox_3d = BBox3D(
                    center=_to_base_point(metrics.obb_center),
                    extents=metrics.obb_extents,
                    rotation=_to_base_rot(metrics.obb_rotation)
                )

            node = ObjectNode3D(
                id=i,
                label=label,
                bbox_2d=bbox_2d,
                bbox_3d=bbox_3d,
                center_world=center_base,
                confidence=metrics.confidence
            )
            scene_graph.add_node(node)

        # 计算3D空间关系
        nodes = list(scene_graph.nodes.values())
        for i, node_a in enumerate(nodes):
            for j, node_b in enumerate(nodes):
                if i >= j:
                    continue

                relations = self._compute_3d_relations(node_a, node_b)
                for rel_type, confidence in relations:
                    scene_graph.add_relation(SpatialRelation(
                        subject=node_a.label,
                        relation=rel_type,
                        object=node_b.label,
                        confidence=confidence
                    ))

        logger.info(f"Built 3D scene graph: {scene_graph}")
        return scene_graph

    def _compute_3d_relations(
        self,
        node_a: ObjectNode3D,
        node_b: ObjectNode3D
    ) -> List[Tuple[str, float]]:
        """
        计算两个物体间的3D空间关系

        Args:
            node_a: 物体A
            node_b: 物体B

        Returns:
            关系列表 [(relation_type, confidence), ...]
        """
        relations = []

        if not node_a.has_3d or not node_b.has_3d:
            logger.warning(f"Missing 3D info for {node_a.label} or {node_b.label}")
            return relations

        pos_a = node_a.position
        pos_b = node_b.position

        # 计算位置差异
        dx = pos_b[0] - pos_a[0]  # x: 左右
        dy = pos_b[1] - pos_a[1]  # y: 前后（深度）
        dz = pos_b[2] - pos_a[2]  # z: 上下

        distance = np.sqrt(dx**2 + dy**2 + dz**2)

        # 获取物体尺寸
        extents_a = node_a.bbox_3d.extents if node_a.bbox_3d else np.zeros(3)
        extents_b = node_b.bbox_3d.extents if node_b.bbox_3d else np.zeros(3)

        # 左右关系（x轴）
        if abs(dx) > self.horizontal_threshold:
            confidence = min(abs(dx) / (self.horizontal_threshold * 3), 1.0)
            if dx > 0:
                relations.append((self.RELATION_LEFT_OF, confidence))  # A在B左边
            else:
                relations.append((self.RELATION_RIGHT_OF, confidence))  # A在B右边

        # 前后关系（y轴，深度）
        if abs(dy) > self.depth_threshold:
            confidence = min(abs(dy) / (self.depth_threshold * 3), 1.0)
            if dy > 0:
                relations.append((self.RELATION_IN_FRONT_OF, confidence))  # A在B前面
            else:
                relations.append((self.RELATION_BEHIND, confidence))  # A在B后面

        # 上下关系（z轴）
        if abs(dz) > self.vertical_threshold:
            confidence = min(abs(dz) / (self.vertical_threshold * 3), 1.0)
            if dz > 0:
                relations.append((self.RELATION_BELOW, confidence))  # A在B下面
            else:
                relations.append((self.RELATION_ABOVE, confidence))  # A在B上面

        # "on" 关系检测
        # A在B上面，且垂直间隙小于阈值
        height_a = extents_a[2] if len(extents_a) > 2 else 0
        height_b = extents_b[2] if len(extents_b) > 2 else 0

        # A的底部接近B的顶部
        bottom_a = pos_a[2] - height_a / 2
        top_b = pos_b[2] + height_b / 2
        vertical_gap = bottom_a - top_b

        # 水平距离要足够近
        horizontal_dist = np.sqrt(dx**2 + dy**2)

        if (abs(vertical_gap) < self.on_vertical_gap and
            horizontal_dist < max(extents_a[0], extents_b[0], 0.1)):
            confidence = 1.0 - abs(vertical_gap) / self.on_vertical_gap
            relations.append((self.RELATION_ON, confidence))

        # "near" 关系
        if distance < self.near_threshold:
            confidence = 1.0 - distance / self.near_threshold
            # 避免与on关系重复
            if not any(r[0] == self.RELATION_ON for r in relations):
                relations.append((self.RELATION_NEAR, confidence))

        return relations

    def build_from_pipeline_result(
        self,
        pipeline_result: 'SingleViewMetricResult'
    ) -> SceneGraph:
        """
        从SingleViewMetricPipeline的结果构建场景图

        Args:
            pipeline_result: SingleViewMetricResult对象

        Returns:
            SceneGraph对象
        """
        return self.build_from_metrics(
            pipeline_result.object_metrics,
            detection_result=None,  # TODO: 从pipeline_result获取detection_result
            alignment_3d=getattr(pipeline_result, 'alignment_3d', None),
        )


if __name__ == "__main__":
    # 测试用例
    detection_result = {
        'boxes': np.array([
            [100, 200, 200, 300],  # cup
            [150, 250, 250, 350],  # apple (在cup右下)
            [50, 300, 300, 400],   # table (在两者下面)
        ]),
        'labels': ['cup', 'apple', 'table'],
        'detection_scores': np.array([0.9, 0.85, 0.95])
    }

    builder = SceneGraphBuilder()
    scene_graph = builder.build(detection_result, image_size=(480, 640))

    print("=== Scene Graph ===")
    print(scene_graph)

    print("\n=== Objects ===")
    for obj in scene_graph.get_objects():
        print(f"  - {obj}")

    print("\n=== Relations ===")
    for rel in scene_graph.get_all_relations():
        print(f"  - {rel}")

    print("\n=== Export ===")
    import json
    print(json.dumps(scene_graph.to_dict(), indent=2))
