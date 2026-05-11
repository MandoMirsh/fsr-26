#!/usr/bin/env python3

import threading
import re
import tkinter as tk
from tkinter import ttk

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image
import numpy as np

from PIL import Image as PILImage
from PIL import ImageTk

from vision_msgs.msg import Detection2DArray
from PIL import ImageDraw


TOPIC_RE = re.compile(
    r"^/(?:"
    r".+_\d+_camera"
    r"|"
    r"[^/]+/[^/]+_camera"
    r")/image_raw$"
)

DETECTION_TOPIC_NAMES = (
    "detections",
    "detections_array",
)

DEBUG_SUFFIX = "_debug"


def robot_namespace_from_topic(topic_name):
    return topic_name.strip("/").split("/")[0]


def possible_detection_topics_for_camera(camera_topic, debug=False):
    robot_ns = robot_namespace_from_topic(camera_topic)

    topics = []
    for name in DETECTION_TOPIC_NAMES:
        if debug:
            topics.append(f"/{robot_ns}/{name}{DEBUG_SUFFIX}")
        else:
            topics.append(f"/{robot_ns}/{name}")

    return topics

def ros_image_to_rgb_array(msg):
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
        array = array[:, :msg.width]
        array = np.stack([array, array, array], axis=-1)
        return array.copy()

    array = array.reshape((msg.height, msg.step // channels, channels))
    array = array[:, :msg.width, :]

    if encoding == "bgr8":
        array = array[:, :, [2, 1, 0]]
    elif encoding == "bgra8":
        array = array[:, :, [2, 1, 0]]
    elif encoding == "rgba8":
        array = array[:, :, :3]

    return array.copy()

def topic_to_label(topic_name):
    robot_name = topic_name.strip("/").split("/")[0]

    match = re.match(r"^([a-zA-Z]+)\d*_(\d+)$", robot_name)
    if not match:
        return robot_name

    prefix, robot_number = match.groups()

    prefix_map = {
        "tb": "turtlebot",
        "tb3": "turtlebot",
        "jck": "jackal",
        "jck1": "jackal",
    }

    readable_prefix = prefix_map.get(prefix, prefix)

    return f"{readable_prefix} {robot_number}"


class ImageViewerNode(Node):
    def __init__(self):
        super().__init__("camera_image_viewer")
#
        self.subscription = None
        self.current_topic = None
        self.latest_frame = None
        self.detection_subscription = None
        self.current_detection_topic = None
        self.latest_detections = []
        self.available_detection_topics = set()
        self.lock = threading.Lock()

    def discover_image_topics(self):
        result = []

        for topic_name, topic_types in self.get_topic_names_and_types():
            if "sensor_msgs/msg/Image" not in topic_types:
                continue

            if TOPIC_RE.match(topic_name):
                result.append(topic_name)

        return sorted(result)

    def switch_topic(self, topic_name):
        if topic_name == self.current_topic:
            return

        if self.subscription is not None:
            self.destroy_subscription(self.subscription)
            self.subscription = None

        self.current_topic = topic_name
        self.latest_frame = None

        self.subscription = self.create_subscription(
            Image,
            topic_name,
            self.image_callback,
            qos_profile_sensor_data,
        )

        self.get_logger().info(f"Subscribed to {topic_name}")

    def image_callback(self, msg):
        try:
            frame = ros_image_to_rgb_array(msg)
        except Exception as exc:
            self.get_logger().error(f"Could not convert image: {exc}")
            return

        with self.lock:
            self.latest_frame = frame
    def refresh_detection_topics(self):
        self.available_detection_topics.clear()

        for topic_name, topic_types in self.get_topic_names_and_types():
            if "vision_msgs/msg/Detection2DArray" in topic_types:
                self.available_detection_topics.add(topic_name)

        return sorted(self.available_detection_topics)
    
    def find_detection_topic_for_camera(self, camera_topic, debug=False):
        candidates = possible_detection_topics_for_camera(camera_topic, debug=debug)

        for topic in candidates:
            if topic in self.available_detection_topics:
                return topic

        return None
    
    def switch_detection_topic(self, detection_topic):
        if detection_topic == self.current_detection_topic:
            return

        if self.detection_subscription is not None:
            self.destroy_subscription(self.detection_subscription)
            self.detection_subscription = None

        self.current_detection_topic = detection_topic

        with self.lock:
            self.latest_detections = []

        if detection_topic is None:
            return

        self.detection_subscription = self.create_subscription(
            Detection2DArray,
            detection_topic,
            self.detection_callback,
            10,
        )

        self.get_logger().info(f"Subscribed to detections: {detection_topic}")

    def detection_callback(self, msg):
        detections = []

        for det in msg.detections:
            cx = det.bbox.center.position.x
            cy = det.bbox.center.position.y
            w = det.bbox.size_x
            h = det.bbox.size_y

            x1 = cx - w / 2.0
            y1 = cy - h / 2.0
            x2 = cx + w / 2.0
            y2 = cy + h / 2.0

            label = "object"
            score = None

            if det.results:
                hyp = det.results[0].hypothesis
                label = hyp.class_id
                score = hyp.score

            detections.append({
                "bbox": (x1, y1, x2, y2),
                "label": label,
                "score": score,                })

        with self.lock:
            self.latest_detections = detections


class CameraViewerApp:

    def __init__(self, root, node):
        self.root = root
        self.node = node

        self.root.title("ROS 2 Camera Viewer")

        self.topic_var = tk.StringVar()

        self.show_detections_var = tk.BooleanVar(value=False)
        self.debug_detections_var = tk.BooleanVar(value=False)
        self.current_detection_topic = None


        self.topic_combo = ttk.Combobox(
            root,
            textvariable=self.topic_var,
            state="readonly",
            width=80,
        )
        self.topic_combo.pack(padx=8, pady=8)
        self.topic_combo.bind("<<ComboboxSelected>>", self.on_topic_selected)

        self.refresh_button = ttk.Button(
            root,
            text="Refresh topics",
            command=self.refresh_topics,
        )
        self.refresh_button.pack(padx=8, pady=4)

        self.show_detections_checkbox = ttk.Checkbutton(
            root,
            text="Show detections",
            variable=self.show_detections_var,
            command=self.on_detection_toggle,
            state="disabled",
        )
        self.show_detections_checkbox.pack(padx=8, pady=4)

        self.debug_detections_checkbox = ttk.Checkbutton(
            root,
            text="Use debug detections",
            variable=self.debug_detections_var,
            command=self.on_detection_toggle,
        )
        self.debug_detections_checkbox.pack(padx=8, pady=4)


        self.image_label = ttk.Label(root)
        self.image_label.pack(padx=8, pady=8)

        self.label_to_topic = {}

        self.refresh_topics()
        self.update_image()

    def refresh_topics(self):
        topics = self.node.discover_image_topics()
        self.node.refresh_detection_topics()

        self.label_to_topic = {
            topic_to_label(topic): topic
            for topic in topics
        }

        labels = list(self.label_to_topic.keys())
        self.topic_combo["values"] = labels

        if labels and not self.topic_var.get():
            first_label = labels[0]
            self.topic_var.set(first_label)
            self.node.switch_topic(self.label_to_topic[first_label])

        self.update_detection_availability()
    
    def on_topic_selected(self, _event=None):
        label = self.topic_var.get()
        topic = self.label_to_topic.get(label)

        if topic:
            self.show_detections_var.set(False)
            self.node.switch_topic(topic)
            self.update_detection_availability()

    def update_image(self):
        with self.node.lock:
            frame = self.node.latest_frame.copy() if self.node.latest_frame is not None else None
            detections = list(self.node.latest_detections)

        if frame is not None:
            img = PILImage.fromarray(frame)

            if self.show_detections_var.get() and self.current_detection_topic is not None:
                draw = ImageDraw.Draw(img)

                for det in detections:
                    x1, y1, x2, y2 = det["bbox"]
                    label = det["label"]
                    score = det["score"]

                    draw.rectangle((x1, y1, x2, y2), outline="red", width=3)

                    if score is not None:
                        text = f"{label} {score:.2f}"
                    else:
                        text = str(label)
                    draw.text((x1, max(0, y1 - 15)), text, fill="red")

            img.thumbnail((960, 540))

            tk_img = ImageTk.PhotoImage(img)
            self.image_label.configure(image=tk_img)
            self.image_label.image = tk_img

        self.root.after(30, self.update_image)

        
    def update_detection_availability(self):
        label = self.topic_var.get()
        camera_topic = self.label_to_topic.get(label)

        if not camera_topic:
            self.current_detection_topic = None
            self.node.switch_detection_topic(None)
            self.show_detections_var.set(False)
            self.show_detections_checkbox.configure(state="disabled")
            return

        detection_topic = self.node.find_detection_topic_for_camera(
            camera_topic,
            debug=self.debug_detections_var.get(),
        )

        self.current_detection_topic = detection_topic

        if detection_topic is None:
            self.show_detections_var.set(False)
            self.show_detections_checkbox.configure(state="disabled")
            self.node.switch_detection_topic(None)
        else:
            self.show_detections_checkbox.configure(state="normal")

            if self.show_detections_var.get():
                self.node.switch_detection_topic(detection_topic)
            else:
                self.node.switch_detection_topic(None)


    def on_detection_toggle(self):
        self.update_detection_availability()


def main():
    rclpy.init()

    node = ImageViewerNode()

    ros_thread = threading.Thread(
        target=rclpy.spin,
        args=(node,),
        daemon=True,
    )
    ros_thread.start()

    root = tk.Tk()
    app = CameraViewerApp(root, node)

    try:
        root.mainloop()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()