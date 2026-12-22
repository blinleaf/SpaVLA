"""SAM 3 socket client using the established segmentation RPC contract."""

from __future__ import annotations

from typing import Optional

from annotator.utils.grounded_sam2_client import GroundedSAM2Client


class SAM3Client(GroundedSAM2Client):
    """Drop-in segmentation client for ``sam3_socket_service.py``."""

    def __init__(
        self,
        socket_path: str = "/tmp/sam3.1.sock",
        *,
        version: str = "sam3.1",
        timeout: float = 900.0,
        max_message_bytes: int = 2 * 1024**3,
    ) -> None:
        super().__init__(
            socket_path=socket_path,
            timeout=timeout,
            max_message_bytes=max_message_bytes,
        )
        self.version = str(version)
        self.backend_name = self.version
        # The SAM3 service consumes the raw array directly.  PNG/base64
        # preparation is only useful for GroundingDINO and would add a CPU
        # serialization bubble before every queued SAM3 request.
        self.prepare_grounding_images = False

    def health_check(self):
        health = super().health_check()
        health.setdefault("backend", self.version)
        return health

    def provenance(self):
        health = self.health_check()
        return {
            "backend": health.get("backend", self.version),
            "checkpoint": health.get("checkpoint"),
            "checkpoint_bytes": health.get("checkpoint_bytes"),
            "grouped_detection": health.get("grouped_detection"),
            "reuse_image_backbone": health.get("reuse_image_backbone"),
            "physical_gpu_index": health.get("physical_gpu_index"),
            "batch_items": health.get("batch_items"),
            "batch_image_sessions": health.get("batch_image_sessions"),
            "batch_image_backbone_cache_hits": health.get(
                "batch_image_backbone_cache_hits"
            ),
            "service_requests": health.get("requests"),
            "service_failures": health.get("failures"),
        }
