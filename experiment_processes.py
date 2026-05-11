from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, List, Sequence


DEBUG_RUN = False
DEBUG_YOLO_NODE = "fake_yolo_publisher.py"
FULL_RUN_YOLO_NODE = "yolo_node.py"
FAKE_YOLO_DETECTIONS_FILE = "saved_yolo_detections.json"
FAKE_YOLO_RATE_HZ = 2.0

DETECTION_SCRIPT_BY_MODEL_TYPE = {
    "jackal": "jackal_detections_node.py",
    "turtlebot": "turtlebot3_detections_node.py",
    "turtlebot3": "turtlebot3_detections_node.py",
}

SHOW_CHILD_OUTPUT = True


def launch_process(command: Sequence[str], name: str, cwd: Path) -> subprocess.Popen:
    stdout = None if SHOW_CHILD_OUTPUT else subprocess.DEVNULL
    stderr = None if SHOW_CHILD_OUTPUT else subprocess.DEVNULL

    print(f"Launching {name}: {' '.join(command)}")

    return subprocess.Popen(
        list(command),
        cwd=str(cwd),
        stdout=stdout,
        stderr=stderr,
        preexec_fn=os.setsid,
    )


def terminate_processes(processes: Iterable[subprocess.Popen]) -> None:
    for proc in processes:
        if proc.poll() is not None:
            continue

        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass

    deadline = time.time() + 3.0

    for proc in processes:
        if proc.poll() is not None:
            continue

        remaining = max(0.1, deadline - time.time())

        try:
            proc.wait(timeout=remaining)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


def launch_yolo_node(script_dir: Path) -> subprocess.Popen:
    if DEBUG_RUN:
        yolo_path = script_dir / DEBUG_YOLO_NODE
        detections_path = script_dir / FAKE_YOLO_DETECTIONS_FILE

        command = [
            sys.executable,
            str(yolo_path),
            str(detections_path),
            "--rate",
            str(FAKE_YOLO_RATE_HZ),
        ]

        return launch_process(command, "fake YOLO publisher", script_dir)

    yolo_path = script_dir / FULL_RUN_YOLO_NODE

    command = [
        sys.executable,
        str(yolo_path),
    ]

    return launch_process(command, "full YOLO node", script_dir)


def launch_detection_nodes(robots, script_dir: Path) -> List[subprocess.Popen]:
    processes: List[subprocess.Popen] = []

    for robot in robots:
        script_name = DETECTION_SCRIPT_BY_MODEL_TYPE.get(robot.model_type)

        if script_name is None:
            print(
                f"WARNING: No detection script configured for "
                f"model_type={robot.model_type!r}; skipping {robot.name}"
            )
            continue

        script_path = script_dir / script_name

        if not script_path.exists():
            print(f"WARNING: Detection script not found: {script_path}")
            continue

        command = [
            sys.executable,
            str(script_path),
            "--ros-args",
            "-p",
            f"robot_name:={robot.name}",
        ]

        processes.append(
            launch_process(
                command,
                f"detection script {robot.name}",
                script_dir,
            )
        )

    return processes