"""SpaVLA's four-step policy for the Google Robot spatial benchmark."""

from collections import deque
import socket

import numpy as np

from qwenvl.eval.local_protocol import recv_message, send_message


class SpatialPolicy:
    """Use a dedicated, trusted local server for one evaluation process."""


    def __init__(self, server_port=5556):
        self.connection = socket.create_connection(("127.0.0.1", server_port), timeout=180)
        self.pending = deque()
        self.instruction = None
        info = self._request("ping")
        if (info["action_steps"], info["action_dim"], info["answer_mode"]) != (4, 7, "first_frame_fixed"):
            raise RuntimeError("Expected the SpaVLA spatial server with four steps per request")

    def _request(self, kind, **fields):
        send_message(self.connection, dict(type=kind, **fields))
        reply = recv_message(self.connection)
        if reply is None or "error" in reply:
            raise RuntimeError(f"Local server failed to handle {kind}: {reply}")
        return reply

    def reset_with_seed(self, instruction, seed):
        reply = self._request("reset", inference_seed=seed)
        if reply.get("inference_seed") != seed:
            raise RuntimeError("Server did not confirm the episode seed")
        self.instruction = instruction
        self.pending.clear()

    def step(self, image, instruction, **kwargs):
        if instruction != self.instruction:
            self._request("reset")
            self.instruction = instruction
            self.pending.clear()
        if not self.pending:
            reply = self._request(
                "predict", image=image, instruction=instruction,
                robot_state=np.zeros(8, dtype=np.float32),
            )
            actions = np.asarray(reply["actions"])
            if actions.shape != (4, 7) or not np.isfinite(actions).all():
                raise ValueError("Expected four finite 7D actions")
            self.pending.extend(actions)
        # The evaluator handles gripper transitions. Rotation uses the robot base axes.
        return self.pending.popleft()
