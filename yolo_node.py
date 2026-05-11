#!/usr/bin/env python3

"""
Online ROS 2 YOLO OBB detection pipeline.

Merged from the offline/debug pipeline:
  1. discover camera image topics
  2. receive latest camera frames
  3. run YOLOv8 OBB inference in-memory
  4. publish vision_msgs/Detection2DArray per robot namespace

Primary output expected by the current viewer:
  /<robot_ns>/detections

Optional compatibility output:
  /<robot_ns>/detections_array

Optional debug output:
  /<robot_ns>/detections_debug
  /<robot_ns>/detections_array_debug
"""

import argparse
import json
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image
from std_msgs.msg import Header, String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from ultralytics import YOLO


DEFAULT_WEIGHTS_DIR = "weights"

TOPIC_RE = re.compile(
    r"^/(?:"
    r".+_\d+_camera"
    r"|"
    r"[^/]+/[^/]+_camera"
    r")/image_raw$"
)


@dataclass
class CameraState:
    topic: str
    robot_ns: str
    frame_id: str
    latest_frame: Optional[np.ndarray] = None
    latest_stamp_msg: Optional[object] = None
    latest_seq: int = 0
    processed_seq: int = 0
    latest_detections: List[dict] = field(default_factory=list)


def ros_image_to_rgb_array(msg: Image) -> np.ndarray:
    encoding = msg.encoding.lower()

    if encoding in ("rgb8", "bgr8"):
        channels = 3
        dtype = np.uint8
    elif encoding in ("rgba8", "bgra8"):
        channels = 4
        dtype = np.uint8
    elif encoding in ("mono8", "8uc1"):
        channels = 1
        dtype = np.uint8
    else:
        raise ValueError(f"Unsupported image encoding: {msg.encoding}")

    array = np.frombuffer(msg.data, dtype=dtype)

    if channels == 1:
        array = array.reshape((msg.height, msg.step))
        array = array[:, : msg.width]
        array = np.stack([array, array, array], axis=-1)
        return array.copy()

    array = array.reshape((msg.height, msg.step // channels, channels))
    array = array[:, : msg.width, :]

    if encoding == "bgr8":
        array = array[:, :, [2, 1, 0]]
    elif encoding == "bgra8":
        array = array[:, :, [2, 1, 0]]
    elif encoding == "rgba8":
        array = array[:, :, :3]

    return array.copy()


def robot_namespace_from_camera_topic(topic_name: str) -> str:
    """
      /jackal_sensor_model_1_camera/image_raw -> jackal_sensor_model_1
      /pi_custom_2/front_camera/image_raw -> pi_custom_2
      /robot_1/robot_1_camera/image_raw -> robot_1
    """
    parts = topic_name.strip("/").split("/")

    if len(parts) == 2 and parts[1] == "image_raw" and parts[0].endswith("_camera"):
        return parts[0][: -len("_camera")]

    if len(parts) >= 3:
        return parts[0]

    return parts[0] if parts else "camera"


def frame_id_from_camera_topic(topic_name: str, robot_ns: str) -> str:
    parts = topic_name.strip("/").split("/")

    if len(parts) == 2 and parts[0].endswith("_camera"):
        return parts[0]

    if len(parts) >= 2:
        return parts[1]

    return f"{robot_ns}_camera"


def detection_topic_from_robot_ns(robot_ns: str, suffix: str = "detections", debug: bool = False) -> str:
    if debug:
        suffix = f"{suffix}_debug"
    return f"/{robot_ns}/{suffix}"


def detection_json_topic_from_robot_ns(robot_ns: str) -> str:
    return f"/{robot_ns}/detections_json"


def detection_text_topic_from_robot_ns(robot_ns: str) -> str:
    return f"/{robot_ns}/detections_text"


def obb_polygon_to_bbox(polygon: List[List[float]]) -> dict:
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]

    return {
        "x1": float(min(xs)),
        "y1": float(min(ys)),
        "x2": float(max(xs)),
        "y2": float(max(ys)),
    }


class OnlineYOLODetectionPipeline(Node):
    def __init__(
        self,
        weights_path: Path,
        confidence_threshold: float,
        inference_rate: float,
        discovery_rate: float,
        publish_empty: bool,
        publish_array_alias: bool,
        debug_topics: bool,
        save_json_path: Optional[Path],
    ):
        super().__init__("online_yolo_detection_pipeline")

        self.weights_path = weights_path
        self.confidence_threshold = confidence_threshold
        self.inference_rate = inference_rate
        self.discovery_rate = discovery_rate
        self.publish_empty = publish_empty
        self.publish_array_alias = publish_array_alias
        self.debug_topics = debug_topics
        self.save_json_path = save_json_path

        self.lock = threading.Lock()
        self.cameras: Dict[str, CameraState] = {}
        self.image_subscriptions = {}

        self.detection_pubs = {}
        self.detection_array_alias_pubs = {}
        self.json_pubs = {}
        self.text_pubs = {}

        self.common_json_pub = self.create_publisher(String, "/yolo_detection/combined_json", 10)
        self.common_text_pub = self.create_publisher(String, "/yolo_detection/combined_text", 10)

        self.get_logger().info(f"Loading YOLO model: {self.weights_path}")
        self.model = YOLO(str(self.weights_path))
        self.get_logger().info(f"YOLO model task: {self.model.task}")

        if self.model.task != "obb":
            self.get_logger().warn("model.task is not 'obb'. This pipeline expects a YOLO OBB model.")

        self.discovery_timer = self.create_timer(1.0 / self.discovery_rate, self.discover_and_subscribe)
        self.inference_timer = self.create_timer(1.0 / self.inference_rate, self.process_latest_frames)

        self.discover_and_subscribe()

    def discover_image_topics(self) -> List[str]:
        result = []
        for topic_name, topic_types in self.get_topic_names_and_types():
            if "sensor_msgs/msg/Image" not in topic_types:
                continue
            if TOPIC_RE.match(topic_name):
                result.append(topic_name)
        return sorted(result)

    def discover_and_subscribe(self):
        for topic in self.discover_image_topics():
            if topic in self.image_subscriptions:
                continue

            robot_ns = robot_namespace_from_camera_topic(topic)
            frame_id = frame_id_from_camera_topic(topic, robot_ns)

            with self.lock:
                self.cameras[topic] = CameraState(topic=topic, robot_ns=robot_ns, frame_id=frame_id)

            sub = self.create_subscription(
                Image,
                topic,
                lambda msg, topic_name=topic: self.image_callback(topic_name, msg),
                qos_profile_sensor_data,
            )
            self.image_subscriptions[topic] = sub

            self.ensure_publishers(robot_ns)
            self.get_logger().info(f"Subscribed to camera: {topic}; publishing detections for namespace: {robot_ns}")

    def ensure_publishers(self, robot_ns: str):
        if robot_ns not in self.detection_pubs:
            self.detection_pubs[robot_ns] = self.create_publisher(
                Detection2DArray,
                detection_topic_from_robot_ns(robot_ns, "detections", self.debug_topics),
                10,
            )
            self.get_logger().info(
                f"Detection publisher: {detection_topic_from_robot_ns(robot_ns, 'detections', self.debug_topics)}"
            )

        if self.publish_array_alias and robot_ns not in self.detection_array_alias_pubs:
            self.detection_array_alias_pubs[robot_ns] = self.create_publisher(
                Detection2DArray,
                detection_topic_from_robot_ns(robot_ns, "detections_array", self.debug_topics),
                10,
            )
            self.get_logger().info(
                f"Detection alias publisher: {detection_topic_from_robot_ns(robot_ns, 'detections_array', self.debug_topics)}"
            )

        if robot_ns not in self.json_pubs:
            self.json_pubs[robot_ns] = self.create_publisher(String, detection_json_topic_from_robot_ns(robot_ns), 10)

        if robot_ns not in self.text_pubs:
            self.text_pubs[robot_ns] = self.create_publisher(String, detection_text_topic_from_robot_ns(robot_ns), 10)

    def image_callback(self, topic_name: str, msg: Image):
        try:
            frame = ros_image_to_rgb_array(msg)
        except Exception as exc:
            self.get_logger().error(f"Could not convert image from {topic_name}: {exc}")
            return

        with self.lock:
            state = self.cameras.get(topic_name)
            if state is None:
                robot_ns = robot_namespace_from_camera_topic(topic_name)
                frame_id = frame_id_from_camera_topic(topic_name, robot_ns)
                state = CameraState(topic=topic_name, robot_ns=robot_ns, frame_id=frame_id)
                self.cameras[topic_name] = state

            state.latest_frame = frame
            state.latest_stamp_msg = msg.header.stamp
            state.latest_seq += 1

    def run_yolo_on_frame(self, frame: np.ndarray, state: CameraState) -> Tuple[List[dict], int]:
        results = self.model(frame, verbose=False)

        detections = []
        raw_detection_count = 0

        for result in results:
            obb = result.obb
            if obb is None:
                continue

            raw_detection_count += len(obb)

            for i in range(len(obb)):
                confidence = float(obb.conf[i])
                class_id = int(obb.cls[i])
                class_name = str(self.model.names[class_id])
                polygon = obb.xyxyxyxy[i].tolist()
                bbox = obb_polygon_to_bbox(polygon)

                if confidence < self.confidence_threshold:
                    continue

                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": confidence,
                        "obb_polygon": polygon,
                        "bbox": bbox,
                        "camera_id": state.robot_ns,
                        "robot_id": state.robot_ns,
                        "camera_topic": state.topic,
                    }
                )

        return detections, raw_detection_count

    def detection_dict_to_msg(self, det: dict, state: CameraState, stamp) -> Detection2D:
        detection = Detection2D()
        detection.header = Header()
        detection.header.stamp = stamp
        detection.header.frame_id = state.frame_id

        bbox = det["bbox"]
        x1 = float(bbox["x1"])
        y1 = float(bbox["y1"])
        x2 = float(bbox["x2"])
        y2 = float(bbox["y2"])

        detection.bbox.center.position.x = float((x1 + x2) / 2.0)
        detection.bbox.center.position.y = float((y1 + y2) / 2.0)
        detection.bbox.center.theta = 0.0
        detection.bbox.size_x = float(x2 - x1)
        detection.bbox.size_y = float(y2 - y1)

        hypothesis = ObjectHypothesisWithPose()
        hypothesis.hypothesis.class_id = str(det["class_name"])
        hypothesis.hypothesis.score = float(det["confidence"])
        detection.results.append(hypothesis)

        detection.id = f"{state.robot_ns}:{det['class_name']}:{int(x1)}:{int(y1)}"
        return detection

    def publish_robot_detections(self, state: CameraState, detections: List[dict], raw_detection_count: int):
        if not detections and not self.publish_empty:
            return

        stamp = self.get_clock().now().to_msg()
        timestamp = self.get_clock().now().nanoseconds / 1e9

        detection_array = Detection2DArray()
        detection_array.header = Header()
        detection_array.header.stamp = stamp
        detection_array.header.frame_id = state.frame_id

        for det in detections:
            detection_array.detections.append(self.detection_dict_to_msg(det, state, stamp))

        self.detection_pubs[state.robot_ns].publish(detection_array)

        if self.publish_array_alias and state.robot_ns in self.detection_array_alias_pubs:
            self.detection_array_alias_pubs[state.robot_ns].publish(detection_array)

        json_data = {
            "timestamp": timestamp,
            "robot_id": state.robot_ns,
            "camera_topic": state.topic,
            "raw_detections_before_confidence_filter": raw_detection_count,
            "confidence_threshold": self.confidence_threshold,
            "total_detections": len(detections),
            "detections": detections,
        }

        json_msg = String()
        json_msg.data = json.dumps(json_data, indent=2)
        self.json_pubs[state.robot_ns].publish(json_msg)

        text_msg = String()
        if detections:
            lines = [f"{state.robot_ns} ({state.topic}):"]
            for det in detections:
                bbox = det["bbox"]
                lines.append(
                    f"  - {det['class_name']}: "
                    f"confidence={float(det['confidence']):.2f}, "
                    f"bbox=[{bbox['x1']:.0f}, {bbox['y1']:.0f}, {bbox['x2']:.0f}, {bbox['y2']:.0f}]"
                )
            text_msg.data = "\n".join(lines)
        else:
            text_msg.data = f"{state.robot_ns} ({state.topic}): No detections"

        self.text_pubs[state.robot_ns].publish(text_msg)

    def publish_common(self):
        timestamp = self.get_clock().now().nanoseconds / 1e9

        with self.lock:
            states = list(self.cameras.values())
            all_detections = []
            for state in states:
                for det in state.latest_detections:
                    copied = dict(det)
                    copied["robot_id"] = state.robot_ns
                    copied["camera_topic"] = state.topic
                    all_detections.append(copied)

        common_json = {
            "timestamp": timestamp,
            "num_cameras": len(states),
            "total_detections": len(all_detections),
            "detections": all_detections,
        }

        json_msg = String()
        json_msg.data = json.dumps(common_json, indent=2)
        self.common_json_pub.publish(json_msg)

        text_msg = String()
        if all_detections:
            lines = [f"[{timestamp:.3f}] Total detections: {len(all_detections)}"]
            for det in all_detections:
                lines.append(
                    f"  {det['robot_id']} ({det['camera_topic']}): "
                    f"{det['class_name']} (conf={float(det['confidence']):.2f})"
                )
            text_msg.data = "\n".join(lines)
        else:
            text_msg.data = f"[{timestamp:.3f}] No detections"

        self.common_text_pub.publish(text_msg)

        if self.save_json_path is not None:
            try:
                with open(self.save_json_path, "w", encoding="utf-8") as f:
                    json.dump(common_json, f, indent=2)
            except Exception as exc:
                self.get_logger().error(f"Could not save JSON snapshot to {self.save_json_path}: {exc}")

    def process_latest_frames(self):
        work_items = []

        with self.lock:
            for topic, state in self.cameras.items():
                if state.latest_frame is None:
                    continue
                if state.latest_seq == state.processed_seq:
                    continue

                frame = state.latest_frame.copy()
                state.processed_seq = state.latest_seq
                work_items.append((topic, frame, state.robot_ns, state.frame_id))

        if not work_items:
            return

        for topic, frame, robot_ns, frame_id in work_items:
            state_snapshot = CameraState(topic=topic, robot_ns=robot_ns, frame_id=frame_id)

            try:
                detections, raw_count = self.run_yolo_on_frame(frame, state_snapshot)
            except Exception as exc:
                self.get_logger().error(f"YOLO inference failed for {topic}: {exc}")
                continue

            with self.lock:
                current_state = self.cameras.get(topic)
                if current_state is not None:
                    current_state.latest_detections = detections
                    state_for_publish = CameraState(
                        topic=current_state.topic,
                        robot_ns=current_state.robot_ns,
                        frame_id=current_state.frame_id,
                    )
                else:
                    state_for_publish = state_snapshot

            self.publish_robot_detections(state_for_publish, detections, raw_count)

        self.publish_common()


def resolve_weights_path(args_weights: Optional[str]) -> Path:
    script_dir = Path(__file__).resolve().parent

    if args_weights is not None:
        weights_path = Path(args_weights)
    else:
        weights_dir = script_dir / DEFAULT_WEIGHTS_DIR
        weight_files = sorted(weights_dir.glob("*.pt"))
        if not weight_files:
            raise RuntimeError(f"No .pt weights found in {weights_dir}")
        weights_path = weight_files[0]

    if not weights_path.exists():
        raise RuntimeError(f"Weights file does not exist: {weights_path}")

    return weights_path


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--weights",
        default=None,
        help="Path to YOLO weights. Defaults to first weights/*.pt next to this script.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.35,
        help="Confidence threshold for detections.",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=2.0,
        help="YOLO inference/publish rate in Hz.",
    )
    parser.add_argument(
        "--discovery-rate",
        type=float,
        default=0.5,
        help="Camera topic discovery rate in Hz.",
    )
    parser.add_argument(
        "--no-empty",
        action="store_true",
        help="Do not publish empty Detection2DArray messages when no detections pass the confidence threshold.",
    )
    parser.add_argument(
        "--publish-array-alias",
        action="store_true",
        help="Also publish /<robot_ns>/detections_array for compatibility.",
    )
    parser.add_argument(
        "--debug-topics",
        action="store_true",
        help="Publish Detection2DArray to /<robot_ns>/detections_debug instead of /<robot_ns>/detections.",
    )
    parser.add_argument(
        "--save-json",
        default=None,
        help="Optional path for periodically saving the latest combined JSON snapshot.",
    )

    args = parser.parse_args()

    if args.rate <= 0:
        raise RuntimeError("--rate must be greater than zero")
    if args.discovery_rate <= 0:
        raise RuntimeError("--discovery-rate must be greater than zero")

    weights_path = resolve_weights_path(args.weights)

    rclpy.init()
    node = OnlineYOLODetectionPipeline(
        weights_path=weights_path,
        confidence_threshold=args.confidence,
        inference_rate=args.rate,
        discovery_rate=args.discovery_rate,
        publish_empty=not args.no_empty,
        publish_array_alias=args.publish_array_alias,
        debug_topics=args.debug_topics,
        save_json_path=Path(args.save_json) if args.save_json else None,
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Stopping online YOLO detection pipeline")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()