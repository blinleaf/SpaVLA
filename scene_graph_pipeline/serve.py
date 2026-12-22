"""Start the local inference services on a single GPU."""
import argparse
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
SOCKETS = {"sam2": "/tmp/gsam2_hf.sock", "sam3": "/tmp/sam3.1.sock"}


def services(weights, droid):
    if not droid:
        yield ("da3", "Depth-Anything-3/depth_service.py", "from depth_anything_3.api import DepthAnything3",
               weights / "DA3METRIC-LARGE", 5050, ["--port", "5050", "--device", "cuda", "--checkpoint", "{}"])
    yield ("grounding", "GroundingDINO/grounding_service_hf.py",
           "from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor",
           weights / "grounding-dino-base", 5053, ["--port", "5053", "--gpu", "0", "--model-path", "{}"])
    yield ("cotracker", "annotator/services/cotracker_service.py",
           "from cotracker.predictor import CoTrackerPredictor",
           weights / "scaled_offline.pth", 5051, ["--port", "5051", "--device", "cuda", "--checkpoint", "{}"])
    yield ("sam2", "Grounded-SAM-2/grounded_sam2_socket_service_hf.py",
           "from sam2.build_sam import build_sam2_video_predictor",
           weights / "sam2.1_hiera_large.pt", None,
           ["--socket-path", SOCKETS["sam2"], "--gpu", "0", "--grounding-host", "127.0.0.1",
            "--grounding-port", "5053", "--sam2-config", "configs/sam2.1/sam2.1_hiera_l.yaml",
            "--sam2-checkpoint", "{}", "--enable-video", "--client-timeout-s", "900"])
    yield ("sam3", "annotator/services/sam3_socket_service.py", "from sam3.model_builder import build_sam3_predictor",
           weights / "sam3.1_multiplex.pt", None,
           ["--version", "sam3.1", "--checkpoint", "{}", "--socket", SOCKETS["sam3"],
            "--max-objects", "16", "--multiplex-count", "16"])


def ready(name, port):
    try:
        if port:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
                return resp.status == 200
        if not Path(SOCKETS[name]).is_socket():
            return False
        if name == "sam2":
            from annotator.utils.grounded_sam2_client import GroundedSAM2Client as Client
        else:
            from annotator.utils.sam3_client import SAM3Client as Client
        client = Client(socket_path=SOCKETS[name], timeout=10)
        try:
            return client.health_check().get("status") == "healthy"
        finally:
            client.disconnect()
    except (OSError, ConnectionError, RuntimeError):
        return False


def main():
    # The single-GPU service imports SAM during preflight, before launching workers.
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        if key in os.environ and not os.environ[key].strip():
            del os.environ[key]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--logs", type=Path, default=Path("outputs/services"))
    p.add_argument("--backend", choices=("sam3.1", "grounded_sam2"), default="sam3.1")
    p.add_argument("--droid", action="store_true", help="Use DROID depth and omit DA3")
    p.add_argument("--check", action="store_true", help="Check checkpoints and Python imports only")
    args = p.parse_args()
    specs = list(services(args.weights.resolve(), args.droid))
    if args.backend == "grounded_sam2":
        specs = [spec for spec in specs if spec[0] != "sam3"]
    missing = [str(path) for _, _, _, path, _, _ in specs if not path.exists()]
    if missing:
        p.error("Missing weights\n" + "\n".join(missing))
    commands = {}
    for name, script, imports, weight, port, flags in specs:
        python = os.getenv(name.upper() + "_PYTHON", sys.executable)
        if args.check:
            subprocess.run([python, "-c", "import torch, numpy, PIL; " + imports], check=True)
        commands[name] = [python, "-u", str(ROOT / script), *(x.format(weight) for x in flags)]
        if name == "da3":
            commands[name].extend(["--log-dir", str(args.logs / "depth")])
        if args.check:
            subprocess.run([python, str(ROOT / script), "--help"], stdout=subprocess.DEVNULL, check=True)
            print(f"{name}  imports and arguments OK", flush=True)
    if args.check:
        return
    for name, _, _, _, port, _ in specs:
        if port:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", port))
        elif os.path.lexists(SOCKETS[name]):
            p.error(f"Socket path in use {SOCKETS[name]}")
    args.logs.mkdir(parents=True, exist_ok=True)
    procs = {}
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    def check_workers():
        for name, proc in procs.items():
            if proc.poll() is not None:
                raise RuntimeError(f"{name} exited, see {args.logs / (name + '.log')}")

    try:
        for name, _, _, _, port, _ in specs:
            with (args.logs / (name + ".log")).open("a") as log:
                procs[name] = subprocess.Popen(commands[name], stdout=log, stderr=subprocess.STDOUT)
            until = time.monotonic() + 600
            while not ready(name, port):
                check_workers()
                if time.monotonic() >= until:
                    raise TimeoutError(f"{name} did not start, see {args.logs}")
                time.sleep(2)
            print(f"{name} ready", flush=True)
        print("All services ready. Run scene_graph.py build on this machine.", flush=True)
        while True:
            check_workers()
            time.sleep(3)
    finally:
        for proc in reversed(list(procs.values())):
            if proc.poll() is None:
                proc.terminate()
        for proc in procs.values():
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()
