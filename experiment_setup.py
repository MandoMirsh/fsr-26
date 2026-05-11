#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
import threading
from pathlib import Path
from typing import List

from experiment_processes import (
    launch_detection_nodes,
    launch_yolo_node,
    terminate_processes,
)
from experiment_stats_viewer import (
    CameraStats,
    DetectionViewer,
    SharedState,
    read_visibility_json,
    run_ros_statistics_thread,
)

DEFAULT_WS_DIR = "~/robot_ws"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch cone-detection experiment and viewer."
    )
    parser.add_argument("--data", required=True, help="Path to visibility JSON file.")
    parser.add_argument("--workspace", default=None, help="Kept for compatibility.")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--no-launch", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    data_path = Path(args.data).expanduser().resolve()
    script_dir = Path(__file__).resolve().parent

    data, robots, demand_points, gray_img = read_visibility_json(data_path)
    print(f"Loaded {len(robots)} robots and {len(demand_points)} demand points")

    shared = SharedState()
    for robot in robots:
        shared.camera_stats[robot.name] = CameraStats()

    processes: List[subprocess.Popen] = []

    def cleanup():
        terminate_processes(processes)

    try:
        if not args.no_launch:
            processes.append(launch_yolo_node(script_dir))
            processes.extend(launch_detection_nodes(robots, script_dir))
        else:
            print("--no-launch set; not launching YOLO or detection processing nodes")

        ros_thread = threading.Thread(
            target=run_ros_statistics_thread,
            args=(robots, demand_points, shared),
            daemon=True,
        )
        ros_thread.start()

        app = DetectionViewer(
            gray_img=gray_img,
            robots=robots,
            demand_points=demand_points,
            shared=shared,
            scale=args.scale,
            on_close=cleanup,
        )
        app.mainloop()

    finally:
        cleanup()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())