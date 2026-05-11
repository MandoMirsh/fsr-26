#!/usr/bin/env python3

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import CameraInfo, Imu, NavSatFix
from vision_msgs.msg import Detection2DArray

import json
from std_msgs.msg import String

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


def offset_gps(lat_deg: float, lon_deg: float, east_m: float, north_m: float):
    lat_rad = math.radians(lat_deg)

    meters_per_deg_lat = 111320.0
    meters_per_deg_lon = 111320.0 * math.cos(lat_rad)

    if abs(meters_per_deg_lon) < 1e-9:
        return lat_deg, lon_deg

    lat = lat_deg + north_m / meters_per_deg_lat
    lon = lon_deg + east_m / meters_per_deg_lon

    return lat, lon


class JackalDetectionsNode(Node):
    def __init__(self):
        super().__init__("jackal_detections_node")

        self.declare_parameter("robot_name", "jackal_sensor_model_1")

        self.declare_parameter("camera_frame", "front_camera_sensor_link")

        self.declare_parameter("camera_offset_x_m", 0.305)
        self.declare_parameter("camera_offset_y_m", 0.0)
        self.declare_parameter("camera_offset_z_m", 0.304)

        self.declare_parameter("camera_mount_yaw_rad", 0.0)

        self.robot_name = self.get_parameter("robot_name").value
        self.camera_frame = self.get_parameter("camera_frame").value

        self.camera_offset_x_m = float(self.get_parameter("camera_offset_x_m").value)
        self.camera_offset_y_m = float(self.get_parameter("camera_offset_y_m").value)
        self.camera_offset_z_m = float(self.get_parameter("camera_offset_z_m").value)

        self.camera_mount_yaw_rad = float(
            self.get_parameter("camera_mount_yaw_rad").value
        )

        ns = f"/{self.robot_name}"

        self.detections_topic = f"{ns}/detections"
        self.camera_info_topic = f"{ns}/front_camera/camera_info"
        self.gps_topic = f"{ns}/gps/data"
        self.imu_topic = f"{ns}/imu/data_raw"

        self.output_topic = f"{ns}/detected_object_bearing_cones"

        self.latest_camera_info = None
        self.latest_gps = None
        self.latest_robot_yaw = None

        self.create_subscription(
            CameraInfo,
            self.camera_info_topic,
            self.camera_info_callback,
            qos_profile_sensor_data,
        )

        self.create_subscription(
            NavSatFix,
            self.gps_topic,
            self.gps_callback,
            qos_profile_sensor_data,
        )

        self.create_subscription(
            Imu,
            self.imu_topic,
            self.imu_callback,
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

        self.get_logger().info("Jackal detections node started")
        self.get_logger().info(f"Robot: {self.robot_name}")
        self.get_logger().info(f"Sub detections: {self.detections_topic}")
        self.get_logger().info(f"Sub camera info: {self.camera_info_topic}")
        self.get_logger().info(f"Sub GPS: {self.gps_topic}")
        self.get_logger().info(f"Sub IMU: {self.imu_topic}")
        self.get_logger().info(f"Pub bearing cones: {self.output_topic}")

    def camera_info_callback(self, msg: CameraInfo):
        self.latest_camera_info = msg

    def gps_callback(self, msg: NavSatFix):
        self.latest_gps = msg

    def imu_callback(self, msg: Imu):
        self.latest_robot_yaw = yaw_from_quaternion(msg.orientation)

    def make_camera_gps(self) -> NavSatFix:
        robot_lat = self.latest_gps.latitude
        robot_lon = self.latest_gps.longitude

        robot_yaw = self.latest_robot_yaw

        camera_x = self.camera_offset_x_m
        camera_y = self.camera_offset_y_m

        east_offset = (
            math.cos(robot_yaw) * camera_x
            - math.sin(robot_yaw) * camera_y
        )

        north_offset = (
            math.sin(robot_yaw) * camera_x
            + math.cos(robot_yaw) * camera_y
        )

        camera_lat, camera_lon = offset_gps(
            robot_lat,
            robot_lon,
            east_offset,
            north_offset,
        )

        camera_gps = NavSatFix()
        camera_gps.header = self.latest_gps.header
        camera_gps.status = self.latest_gps.status

        camera_gps.latitude = camera_lat
        camera_gps.longitude = camera_lon
        camera_gps.altitude = self.latest_gps.altitude + self.camera_offset_z_m

        camera_gps.position_covariance = self.latest_gps.position_covariance
        camera_gps.position_covariance_type = self.latest_gps.position_covariance_type

        return camera_gps

    def detections_callback(self, msg: Detection2DArray):
        if self.latest_camera_info is None:
            self.get_logger().warn("No CameraInfo received yet.")
            return

        if self.latest_gps is None:
            self.get_logger().warn("No GPS received yet.")
            return

        if self.latest_robot_yaw is None:
            self.get_logger().warn("No IMU orientation received yet.")
            return

        fx = self.latest_camera_info.k[0]
        cx = self.latest_camera_info.k[2]

        if fx == 0.0:
            self.get_logger().warn("CameraInfo fx is zero.")
            return

        camera_gps = self.make_camera_gps()

        base_yaw = normalize_angle(
            self.latest_robot_yaw + self.camera_mount_yaw_rad
        )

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

            relative_yaw_center = -math.atan2(bbox_center_x - cx, fx)
            relative_yaw_left = -math.atan2(bbox_left_x - cx, fx)
            relative_yaw_right = -math.atan2(bbox_right_x - cx, fx)

            absolute_yaw_left = normalize_angle(base_yaw + relative_yaw_left)
            absolute_yaw_center = normalize_angle(base_yaw + relative_yaw_center)
            absolute_yaw_right = normalize_angle(base_yaw + relative_yaw_right)

            yaw_half_width = abs(relative_yaw_right - relative_yaw_left) / 2.0
            
            output["objects"].append(
                {
                    "robot_name": self.robot_name,
                    "camera_frame": self.camera_frame,

                    "camera_x": None,
                    "camera_y": None,
                    "camera_latitude": float(camera_gps.latitude),
                    "camera_longitude": float(camera_gps.longitude),
                    "camera_altitude": float(camera_gps.altitude),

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

    node = JackalDetectionsNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()