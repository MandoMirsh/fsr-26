#!/usr/bin/env python3

import json
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from geometry_msgs.msg import Pose2D
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Imu
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(q) -> float:
    x = q.x
    y = q.y
    z = q.z
    w = q.w

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)

    return math.atan2(siny_cosp, cosy_cosp)


class TurtleBot3DetectionsNode(Node):
    def __init__(self):
        super().__init__("turtlebot3_detections_node")

        self.declare_parameter("robot_name", "tb3_1")
        self.declare_parameter("camera_frame", "tb3_1_frame")

        self.declare_parameter("camera_offset_x_m", 0.076)
        self.declare_parameter("camera_offset_y_m", 0.0)
        self.declare_parameter("camera_mount_yaw_rad", 0.0)

        self.robot_name = self.get_parameter("robot_name").value
        self.camera_frame = self.get_parameter("camera_frame").value

        self.camera_offset_x_m = float(self.get_parameter("camera_offset_x_m").value)
        self.camera_offset_y_m = float(self.get_parameter("camera_offset_y_m").value)
        self.camera_mount_yaw_rad = float(
            self.get_parameter("camera_mount_yaw_rad").value
        )

        ns = f"/{self.robot_name}"

        self.detections_topic = f"{ns}/detections"
        self.camera_info_topic = f"{ns}/camera_info"
        self.imu_topic = f"{ns}/imu"
        self.odom_topic = f"{ns}/odom"

        self.output_topic = f"{ns}/detected_object_bearing_cones"

        self.latest_camera_info = None
        self.latest_odom = None
        self.latest_imu_yaw = None

        self.create_subscription(
            CameraInfo,
            self.camera_info_topic,
            self.camera_info_callback,
            qos_profile_sensor_data,
        )

        self.create_subscription(
            Imu,
            self.imu_topic,
            self.imu_callback,
            qos_profile_sensor_data,
        )

        self.create_subscription(
            Odometry,
            self.odom_topic,
            self.odom_callback,
            qos_profile_sensor_data,
        )

        self.create_subscription(
            Detection2DArray,
            self.detections_topic,
            self.detections_callback,
            qos_profile_sensor_data,
        )

        self.publisher = self.create_publisher(
            String,
            self.output_topic,
            10,
        )

        self.get_logger().info("TurtleBot3 detections node started")
        self.get_logger().info(f"Robot: {self.robot_name}")
        self.get_logger().info(f"Sub detections: {self.detections_topic}")
        self.get_logger().info(f"Sub camera info: {self.camera_info_topic}")
        self.get_logger().info(f"Sub IMU: {self.imu_topic}")
        self.get_logger().info(f"Sub odom: {self.odom_topic}")
        self.get_logger().info(f"Pub JSON bearing cones: {self.output_topic}")

    def camera_info_callback(self, msg: CameraInfo):
        self.latest_camera_info = msg

    def imu_callback(self, msg: Imu):
        self.latest_imu_yaw = yaw_from_quaternion(msg.orientation)

    def odom_callback(self, msg: Odometry):
        self.latest_odom = msg

    def get_robot_pose_2d(self) -> Pose2D:
        pose = self.latest_odom.pose.pose

        robot_pose = Pose2D()
        robot_pose.x = pose.position.x
        robot_pose.y = pose.position.y
        robot_pose.theta = yaw_from_quaternion(pose.orientation)

        return robot_pose

    def get_camera_pose_2d(self, robot_pose: Pose2D) -> Pose2D:
        camera_pose = Pose2D()

        x_offset = self.camera_offset_x_m
        y_offset = self.camera_offset_y_m

        camera_pose.x = (
            robot_pose.x
            + math.cos(robot_pose.theta) * x_offset
            - math.sin(robot_pose.theta) * y_offset
        )

        camera_pose.y = (
            robot_pose.y
            + math.sin(robot_pose.theta) * x_offset
            + math.cos(robot_pose.theta) * y_offset
        )

        camera_pose.theta = normalize_angle(
            robot_pose.theta + self.camera_mount_yaw_rad
        )

        return camera_pose

    def detections_callback(self, msg: Detection2DArray):
        if self.latest_camera_info is None:
            self.get_logger().warn("No CameraInfo received yet.")
            return

        if self.latest_odom is None:
            self.get_logger().warn("No odom received yet.")
            return

        fx = self.latest_camera_info.k[0]
        cx = self.latest_camera_info.k[2]

        if fx == 0.0:
            self.get_logger().warn("CameraInfo fx is zero.")
            return

        robot_pose = self.get_robot_pose_2d()
        camera_pose = self.get_camera_pose_2d(robot_pose)

        base_yaw = camera_pose.theta

        output = {
            "robot_name": self.robot_name,
            "camera_frame": self.camera_frame,
            "stamp_sec": float(self.get_clock().now().nanoseconds) / 1e9,
            "objects": [],
        }

        for detection in msg.detections:
            if len(detection.results) == 0:
                continue

            best_result = detection.results[0]

            class_name = best_result.hypothesis.class_id
            confidence = float(best_result.hypothesis.score)

            bbox_center_x = float(detection.bbox.center.position.x)
            bbox_center_y = float(detection.bbox.center.position.y)
            bbox_width = float(detection.bbox.size_x)
            bbox_height = float(detection.bbox.size_y)

            bbox_left_x = bbox_center_x - bbox_width / 2.0
            bbox_right_x = bbox_center_x + bbox_width / 2.0

            relative_yaw_left = math.atan2(bbox_left_x - cx, fx)
            relative_yaw_center = math.atan2(bbox_center_x - cx, fx)
            relative_yaw_right = math.atan2(bbox_right_x - cx, fx)

            absolute_yaw_left = normalize_angle(base_yaw + relative_yaw_left)
            absolute_yaw_center = normalize_angle(base_yaw + relative_yaw_center)
            absolute_yaw_right = normalize_angle(base_yaw + relative_yaw_right)

            yaw_half_width = abs(relative_yaw_right - relative_yaw_left) / 2.0

            output["objects"].append(
                {
                    "robot_name": self.robot_name,
                    "camera_frame": self.camera_frame,

                    "robot_x": float(robot_pose.x),
                    "robot_y": float(robot_pose.y),
                    "robot_theta": float(robot_pose.theta),

                    "camera_x": float(camera_pose.x),
                    "camera_y": float(camera_pose.y),
                    "camera_theta": float(camera_pose.theta),

                    "camera_latitude": None,
                    "camera_longitude": None,
                    "camera_altitude": None,

                    "class_name": class_name,
                    "confidence": confidence,

                    "relative_yaw_center_rad": relative_yaw_center,
                    "relative_yaw_left_rad": relative_yaw_left,
                    "relative_yaw_right_rad": relative_yaw_right,

                    "absolute_yaw_center_rad": absolute_yaw_center,
                    "absolute_yaw_left_rad": absolute_yaw_left,
                    "absolute_yaw_right_rad": absolute_yaw_right,

                    "yaw_half_width_rad": yaw_half_width,

                    "bbox_center_x": bbox_center_x,
                    "bbox_center_y": bbox_center_y,
                    "bbox_width": bbox_width,
                    "bbox_height": bbox_height,
                }
            )

        ros_msg = String()
        ros_msg.data = json.dumps(output)
        self.publisher.publish(ros_msg)


def main(args=None):
    rclpy.init(args=args)

    node = TurtleBot3DetectionsNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()