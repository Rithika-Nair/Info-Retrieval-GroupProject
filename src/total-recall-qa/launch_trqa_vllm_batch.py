import signal
import threading
import os
from dataclasses import replace

from reasoner_component.vllm_server import (
    VLLMServerManager,
    require_spec,
)
from reasoner_component.vllm_server.process import visible_gpus

MODEL = "vllm/Qwen/Qwen2.5-7B-Instruct"

spec = replace(
    require_spec(MODEL),
    port=int(os.environ["VLLM_PORT"]),
)
manager = VLLMServerManager()
shutdown_event = threading.Event()


def handle_shutdown(signum, frame):
    shutdown_event.set()


signal.signal(signal.SIGTERM, handle_shutdown)
signal.signal(signal.SIGINT, handle_shutdown)

try:
    worker_gpus = manager.start(
        [spec],
        total_gpus=len(visible_gpus())
    )

    print("Server ready:", spec.api_base, flush=True)
    print("Worker GPUs:", worker_gpus, flush=True)

    shutdown_event.wait()

finally:
    manager.shutdown()
