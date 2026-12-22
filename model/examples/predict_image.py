"""Inspect a single RGB prediction from a trusted local SpaVLA server."""
import argparse
import json
import socket
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--port", type=int, default=5556)
    args = parser.parse_args()

    from qwenvl.eval.local_protocol import recv_message, send_message

    with Image.open(args.image) as image:
        rgb = np.asarray(image.convert("RGB"))

    # The server uses pickle and shares episode state. Use a dedicated local server.
    with socket.create_connection(("127.0.0.1", args.port), timeout=180) as conn:
        def request(kind, **values):
            send_message(conn, dict(type=kind, **values))
            reply = recv_message(conn)
            if reply is None or "error" in reply:
                raise RuntimeError(f"{kind} failed: {reply}")
            return reply

        info = request("ping")
        reset = request("reset", inference_seed=args.seed)
        response = request("predict", instruction=args.instruction, image=rgb)

    actions = np.asarray(response["actions"], dtype=np.float32)
    if actions.shape != (info["action_steps"], 7) or not np.isfinite(actions).all():
        raise ValueError(f"Unexpected action shape or nonfinite values: {actions.shape}")
    if info["answer_mode"] == "first_frame_fixed" and not response["answer_generated"]:
        raise ValueError("The first prediction did not generate an answer after reset")
    print(json.dumps(dict(server=info, seed=reset["inference_seed"],
                          shape=list(actions.shape), **response), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
