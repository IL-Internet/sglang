# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import torch
from huggingface_hub import snapshot_download

from sglang.multimodal_gen.runtime.utils.common import kill_process_tree


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _pick_visible_gpus(count: int) -> str:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    free_by_gpu: list[tuple[int, int]] = []
    for line in result.stdout.splitlines():
        index_text, free_text = [part.strip() for part in line.split(",")]
        free_by_gpu.append((int(index_text), int(free_text)))

    if len(free_by_gpu) < count:
        raise unittest.SkipTest(f"Need at least {count} GPUs, found {len(free_by_gpu)}")

    chosen = sorted(free_by_gpu, key=lambda item: item[1], reverse=True)[:count]
    return ",".join(str(index) for index, _ in chosen)


@unittest.skipUnless(
    os.environ.get("SGLANG_RUN_HEAVY_WEIGHT_CHECKER_TESTS") == "1",
    "Heavy 2-GPU Qwen weight-checker e2e tests are disabled by default",
)
@unittest.skipUnless(
    torch.cuda.device_count() >= 2, "At least 2 GPUs are required for this test"
)
class TestHttpWeightCheckerQwenMultiGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            snapshot_path = snapshot_download("Qwen/Qwen-Image", local_files_only=True)
        except Exception as exc:
            raise unittest.SkipTest(
                f"Local Qwen/Qwen-Image snapshot is unavailable: {exc}"
            )

        cls.model_root = tempfile.mkdtemp(prefix="sglang_qwen_model_")
        cls.model_path = os.path.join(cls.model_root, "Qwen-Image")
        os.symlink(snapshot_path, cls.model_path)
        cls.visible_gpus = _pick_visible_gpus(2)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.model_root, ignore_errors=True)

    def test_snapshot_compare_and_mismatch_detection_on_qwen_multigpu(self):
        stdout_path = (
            Path(tempfile.mkdtemp(prefix="sglang_qwen_weight_checker_")) / "server.log"
        )
        stdout_fh = stdout_path.open("w", encoding="utf-8", buffering=1)
        process = None
        try:
            process, port = self._start_server(stdout_fh)
            self._wait_for_health(process, port, stdout_path)

            snapshot_status, snapshot_body = self._post_action(port, "snapshot")
            self.assertEqual(snapshot_status, 200)
            self.assertEqual(snapshot_body, {"success": True, "message": "Success."})

            compare_status, compare_body = self._post_action(port, "compare")
            self.assertEqual(compare_status, 200, compare_body)
            self.assertEqual(compare_body, {"success": True, "message": "Success."})

            reset_status, reset_body = self._post_action(port, "reset_tensors")
            self.assertEqual(reset_status, 200, reset_body)
            self.assertEqual(reset_body, {"success": True, "message": "Success."})

            failed_status, failed_body = self._post_action(port, "compare")
            self.assertEqual(failed_status, 400, failed_body)
            self.assertFalse(failed_body["success"])
            self.assertIn("weight mismatch detected", failed_body["message"])
        finally:
            if process is not None:
                if process.poll() is None:
                    kill_process_tree(process.pid)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            stdout_fh.close()
            shutil.rmtree(stdout_path.parent, ignore_errors=True)

    def _start_server(self, stdout_fh) -> tuple[subprocess.Popen, int]:
        port = _get_free_port()
        scheduler_port = _get_free_port()
        master_port = _get_free_port()

        cmd = [
            sys.executable,
            "-m",
            "sglang.multimodal_gen.runtime.entrypoints.cli.main",
            "serve",
            "--model-path",
            self.model_path,
            "--num-gpus",
            "2",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--scheduler-port",
            str(scheduler_port),
            "--master-port",
            str(master_port),
            "--log-level",
            "info",
        ]

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = self.visible_gpus
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"

        process = subprocess.Popen(
            cmd,
            cwd=str(Path(__file__).resolve().parents[3]),
            env=env,
            stdout=stdout_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return process, port

    def _wait_for_health(
        self,
        process: subprocess.Popen,
        port: int,
        stdout_path: Path,
        deadline: float = 1800.0,
    ) -> None:
        end = time.time() + deadline
        while time.time() < end:
            if process.poll() is not None:
                self.fail(
                    f"Server exited early with code {process.returncode}.\n"
                    f"{self._log_tail(stdout_path)}"
                )
            try:
                status, body = self._get_json(port, "/health")
                if status == 200 and body == {"status": "ok"}:
                    return
            except URLError:
                pass
            time.sleep(5)

        self.fail(
            f"Server did not become healthy within {deadline} seconds.\n{self._log_tail(stdout_path)}"
        )

    def _get_json(self, port: int, path: str) -> tuple[int, dict]:
        request = Request(f"http://127.0.0.1:{port}{path}", method="GET")
        with urlopen(request, timeout=30) as response:
            return response.getcode(), json.loads(response.read().decode("utf-8"))

    def _post_action(self, port: int, action: str) -> tuple[int, dict]:
        payload = json.dumps({"action": action}).encode("utf-8")
        request = Request(
            f"http://127.0.0.1:{port}/weights_checker",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=600) as response:
                return response.getcode(), json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def _log_tail(self, stdout_path: Path, lines: int = 200) -> str:
        if not stdout_path.exists():
            return ""
        try:
            content = stdout_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return ""
        return "\n".join(content.splitlines()[-lines:])


if __name__ == "__main__":
    unittest.main()
