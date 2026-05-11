from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String
except Exception:
    rclpy = None
    Node = object
    qos_profile_sensor_data = None
    String = None


TARGET_CLASS = "red_spere"

CAMERA_MAX_RANGE_BY_MODEL_TYPE = {
    "jackal": 50.0,
    "turtlebot": 100.0,
    "turtlebot3": 100.0,
}

RANGE_EPSILON_PER_50M = 1.0
MIN_CONES_FOR_LOCATED_OBJECT = 2
MIN_INTERSECTION_AREA_M2 = 0.25
SECTOR_ARC_STEPS = 28
DEMAND_POINT_MATCH_RADIUS_M = 2.0
GUI_REFRESH_MS = 500

Point2 = Tuple[float, float]
Polygon = List[Point2]


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def safe_float(d: Dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(d.get(key, default))
    except (TypeError, ValueError):
        return default


def gps_to_local_xy(
    lat_deg: float,
    lon_deg: float,
    ref_lat_deg: float,
    ref_lon_deg: float,
) -> Tuple[float, float]:
    lat_rad = math.radians(ref_lat_deg)
    meters_per_deg_lat = 111320.0
    meters_per_deg_lon = 111320.0 * math.cos(lat_rad)
    return (
        (lon_deg - ref_lon_deg) * meters_per_deg_lon,
        (lat_deg - ref_lat_deg) * meters_per_deg_lat,
    )


def polygon_area(poly: Polygon) -> float:
    if len(poly) < 3:
        return 0.0
    area = 0.0
    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        area += p[0] * q[1] - q[0] * p[1]
    return abs(area) * 0.5


def polygon_centroid(poly: Polygon) -> Optional[Point2]:
    if len(poly) < 3:
        return None

    signed_area_twice = 0.0
    cx = 0.0
    cy = 0.0

    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        cross = p[0] * q[1] - q[0] * p[1]
        signed_area_twice += cross
        cx += (p[0] + q[0]) * cross
        cy += (p[1] + q[1]) * cross

    if abs(signed_area_twice) < 1e-12:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        return sum(xs) / len(xs), sum(ys) / len(ys)

    return cx / (3.0 * signed_area_twice), cy / (3.0 * signed_area_twice)


def ensure_ccw(poly: Polygon) -> Polygon:
    if len(poly) < 3:
        return poly

    signed = 0.0
    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        signed += p[0] * q[1] - q[0] * p[1]

    return list(reversed(poly)) if signed < 0.0 else poly


def is_left_of_edge(p: Point2, a: Point2, b: Point2) -> bool:
    return (
        (b[0] - a[0]) * (p[1] - a[1])
        - (b[1] - a[1]) * (p[0] - a[0])
    ) >= -1e-9


def line_intersection(p1: Point2, p2: Point2, q1: Point2, q2: Point2) -> Point2:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = q1
    x4, y4 = q2

    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)

    if abs(den) < 1e-12:
        return p2

    px = (
        ((x1 * y2 - y1 * x2) * (x3 - x4))
        - ((x1 - x2) * (x3 * y4 - y3 * x4))
    ) / den

    py = (
        ((x1 * y2 - y1 * x2) * (y3 - y4))
        - ((y1 - y2) * (x3 * y4 - y3 * x4))
    ) / den

    return px, py


def convex_polygon_intersection(subject: Polygon, clip: Polygon) -> Polygon:
    if len(subject) < 3 or len(clip) < 3:
        return []

    output = ensure_ccw(subject)
    clip = ensure_ccw(clip)

    for i, a in enumerate(clip):
        b = clip[(i + 1) % len(clip)]
        input_poly = output
        output = []

        if not input_poly:
            break

        s = input_poly[-1]

        for e in input_poly:
            e_inside = is_left_of_edge(e, a, b)
            s_inside = is_left_of_edge(s, a, b)

            if e_inside:
                if not s_inside:
                    output.append(line_intersection(s, e, a, b))
                output.append(e)
            elif s_inside:
                output.append(line_intersection(s, e, a, b))

            s = e

    return output


@dataclass
class CameraSpecs:
    max_range: float

    @property
    def effective_range(self) -> float:
        return self.max_range + (self.max_range / 50.0) * RANGE_EPSILON_PER_50M


@dataclass
class RobotInfo:
    name: str
    model_type: str
    x: float
    y: float
    image_u: float
    image_v: float
    camera_specs: CameraSpecs


@dataclass
class DemandPointInfo:
    name: str
    x: float
    y: float
    image_u: float
    image_v: float


@dataclass
class DetectionCone:
    robot_name: str
    camera_frame: str
    class_name: str
    confidence: float
    camera_x: float
    camera_y: float
    yaw_left: float
    yaw_center: float
    yaw_right: float
    yaw_half_width: float
    max_range: float
    stamp_sec: float

    def sector_polygon(self) -> Polygon:
        points: Polygon = [(self.camera_x, self.camera_y)]

        start = self.yaw_center - self.yaw_half_width
        end = self.yaw_center + self.yaw_half_width

        for i in range(SECTOR_ARC_STEPS + 1):
            t = i / max(1, SECTOR_ARC_STEPS)
            a = start + t * (end - start)
            points.append(
                (
                    self.camera_x + math.cos(a) * self.max_range,
                    self.camera_y + math.sin(a) * self.max_range,
                )
            )

        return ensure_ccw(points)


@dataclass
class LocatedObject:
    class_name: str
    cones: List[DetectionCone]
    intersection_polygon: Polygon
    estimated_x: float
    estimated_y: float
    matched_demand_point: Optional[str] = None


@dataclass
class CameraStats:
    total_detections: int = 0
    target_detections: int = 0
    located_detections: int = 0


@dataclass
class SharedState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    camera_stats: Dict[str, CameraStats] = field(default_factory=dict)
    latest_target_cones: List[DetectionCone] = field(default_factory=list)
    located_objects: List[LocatedObject] = field(default_factory=list)
    matched_demand_points: set[str] = field(default_factory=set)
    total_detections: int = 0
    total_target_detections: int = 0
    unique_detections: int = 0
    status: str = "Starting"
    recompute_callback: Optional[Callable[[], None]] = None


def load_heightmap_grayscale(path: str | Path) -> Image.Image:
    return Image.open(path).convert("L")


def read_visibility_json(
    path: Path,
) -> Tuple[Dict[str, Any], List[RobotInfo], List[DemandPointInfo], Image.Image]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    terrain = data.get("terrain", {})
    heightmap_path = terrain.get("heightmap_path")

    if not heightmap_path:
        raise ValueError("data['terrain']['heightmap_path'] is missing")

    robots: List[RobotInfo] = []

    for i, robot in enumerate(data.get("robots", [])):
        model_type = str(robot.get("model_type", "")).strip().lower()
        name = str(robot.get("name") or f"{model_type}_{i + 1}")

        max_range = CAMERA_MAX_RANGE_BY_MODEL_TYPE.get(model_type)

        if max_range is None:
            print(
                f"WARNING: Unknown model_type={model_type!r} "
                f"for robot={name}; using 50 m range"
            )
            max_range = 50.0

        robots.append(
            RobotInfo(
                name=name,
                model_type=model_type,
                x=safe_float(robot, "x"),
                y=safe_float(robot, "y"),
                image_u=safe_float(robot, "image_u"),
                image_v=safe_float(robot, "image_v"),
                camera_specs=CameraSpecs(max_range=max_range),
            )
        )

    points: List[DemandPointInfo] = []

    for i, point in enumerate(data.get("demand_points", [])):
        points.append(
            DemandPointInfo(
                name=str(point.get("name") or f"point_{i + 1}"),
                x=safe_float(point, "x"),
                y=safe_float(point, "y"),
                image_u=safe_float(point, "image_u"),
                image_v=safe_float(point, "image_v"),
            )
        )

    gray_img = load_heightmap_grayscale(heightmap_path)
    return data, robots, points, gray_img


def match_to_demand_point(
    x: float,
    y: float,
    demand_points: List[DemandPointInfo],
) -> Optional[str]:
    best: Optional[DemandPointInfo] = None
    best_dist = float("inf")

    for point in demand_points:
        d = math.hypot(point.x - x, point.y - y)
        if d < best_dist:
            best = point
            best_dist = d

    if best is not None and best_dist <= DEMAND_POINT_MATCH_RADIUS_M:
        return best.name

    return None


def group_cones_into_located_objects(
    cones: List[DetectionCone],
    demand_points: List[DemandPointInfo],
) -> List[LocatedObject]:
    target_cones = [c for c in cones if c.class_name == TARGET_CLASS]
    target_cones.sort(key=lambda c: c.confidence, reverse=True)

    used: set[int] = set()
    located: List[LocatedObject] = []
    polygons = [cone.sector_polygon() for cone in target_cones]

    for i, _cone in enumerate(target_cones):
        if i in used:
            continue

        group_indices = [i]
        group_region = polygons[i]

        improved = True

        while improved:
            improved = False
            best_j: Optional[int] = None
            best_region: Polygon = []
            best_area = 0.0

            for j, _other in enumerate(target_cones):
                if j in used or j in group_indices:
                    continue

                candidate_region = convex_polygon_intersection(group_region, polygons[j])
                area = polygon_area(candidate_region)

                if area >= MIN_INTERSECTION_AREA_M2 and area > best_area:
                    best_j = j
                    best_region = candidate_region
                    best_area = area

            if best_j is not None:
                group_indices.append(best_j)
                group_region = best_region
                improved = True

        if len(group_indices) < MIN_CONES_FOR_LOCATED_OBJECT:
            continue

        area = polygon_area(group_region)
        centroid = polygon_centroid(group_region)

        if centroid is None or area < MIN_INTERSECTION_AREA_M2:
            continue

        for idx in group_indices:
            used.add(idx)

        estimated_x, estimated_y = centroid
        matched_name = match_to_demand_point(estimated_x, estimated_y, demand_points)

        located.append(
            LocatedObject(
                class_name=TARGET_CLASS,
                cones=[target_cones[idx] for idx in group_indices],
                intersection_polygon=group_region,
                estimated_x=estimated_x,
                estimated_y=estimated_y,
                matched_demand_point=matched_name,
            )
        )

    return located


class ConeStatisticsNode(Node):
    def __init__(
        self,
        robots: List[RobotInfo],
        demand_points: List[DemandPointInfo],
        shared: SharedState,
    ):
        super().__init__("cone_unique_detection_statistics_node")

        self.robots = {robot.name: robot for robot in robots}
        self.demand_points = demand_points
        self.shared = shared

        #self.gps_ref: Optional[Tuple[float, float]] = None
        #self.world_ref: Optional[Tuple[float, float]] = None
        
        self.gps_ref_by_robot: Dict[str, Tuple[float, float]] = {}
        self.world_ref_by_robot: Dict[str, Tuple[float, float]] = {}

        self.latest_cones_by_robot: Dict[str, List[DetectionCone]] = {
            robot.name: [] for robot in robots
        }

        for robot in robots:
            topic = f"/{robot.name}/detected_object_bearing_cones"

            self.create_subscription(
                String,
                topic,
                self.make_callback(robot.name),
                qos_profile_sensor_data,
            )

            self.get_logger().info(f"Subscribed JSON: {topic}")

        self.timer = self.create_timer(0.5, self.recompute_statistics)
        self.shared.recompute_callback = self.recompute_statistics

    def make_callback(self, expected_robot_name: str):
        def callback(msg):
            try:
                payload = json.loads(msg.data)
            except Exception as e:
                self.get_logger().warn(f"Invalid JSON detection message: {e}")
                return

            cones: List[DetectionCone] = []
            total_count = 0
            target_count = 0

            for obj in payload.get("objects", []):
                total_count += 1

                robot_name = str(obj.get("robot_name") or expected_robot_name)
                model_robot = self.robots.get(
                    robot_name,
                    self.robots.get(expected_robot_name),
                )

                if model_robot is None:
                    continue

                class_name = str(obj.get("class_name", ""))

                if class_name == TARGET_CLASS:
                    target_count += 1

                camera_x = obj.get("camera_x")
                camera_y = obj.get("camera_y")

                if camera_x is not None and camera_y is not None:
                    camera_x = float(camera_x)
                    camera_y = float(camera_y)
                else:
                    camera_lat = obj.get("camera_latitude")
                    camera_lon = obj.get("camera_longitude")

                    if camera_lat is None or camera_lon is None:
                        camera_x = model_robot.x
                        camera_y = model_robot.y
                    else:
                        camera_x, camera_y = self.camera_gps_to_world_xy(
                            float(camera_lat),
                            float(camera_lon),
                            model_robot,
                        )

                cones.append(
                    DetectionCone(
                        robot_name=robot_name,
                        camera_frame=str(obj.get("camera_frame", "")),
                        class_name=class_name,
                        confidence=float(obj.get("confidence", 0.0)),
                        camera_x=float(camera_x),
                        camera_y=float(camera_y),
                        yaw_left=float(obj.get("absolute_yaw_left_rad", 0.0)),
                        yaw_center=float(obj.get("absolute_yaw_center_rad", 0.0)),
                        yaw_right=float(obj.get("absolute_yaw_right_rad", 0.0)),
                        yaw_half_width=abs(float(obj.get("yaw_half_width_rad", 0.0))),
                        max_range=model_robot.camera_specs.effective_range,
                        stamp_sec=time.time(),
                    )
                )

            self.latest_cones_by_robot[expected_robot_name] = cones

            with self.shared.lock:
                stats = self.shared.camera_stats.setdefault(
                    expected_robot_name,
                    CameraStats(),
                )
                stats.total_detections = total_count
                stats.target_detections = target_count
                self.shared.status = "Receiving JSON detections"

            self.recompute_statistics()

        return callback

    def camera_gps_to_world_xy(self, lat: float, lon: float, robot: RobotInfo,) -> Tuple[float, float]:
        robot_name = robot.name

        if robot_name not in self.gps_ref_by_robot:
            self.gps_ref_by_robot[robot_name] = (lat, lon)
            self.world_ref_by_robot[robot_name] = (robot.x, robot.y)
            return robot.x, robot.y

        ref_lat, ref_lon = self.gps_ref_by_robot[robot_name]
        ref_x, ref_y = self.world_ref_by_robot[robot_name]

        east, north = gps_to_local_xy(lat, lon, ref_lat, ref_lon)

        return ref_x + east, ref_y + north

    def recompute_statistics(self):
        all_cones: List[DetectionCone] = []

        for cones in self.latest_cones_by_robot.values():
            all_cones.extend(cones)

        located_objects = group_cones_into_located_objects(
            all_cones,
            self.demand_points,
        )

        matched = {
            obj.matched_demand_point
            for obj in located_objects
            if obj.matched_demand_point
        }

        located_count_by_robot: Dict[str, int] = {
            name: 0 for name in self.latest_cones_by_robot
        }

        for obj in located_objects:
            for cone in obj.cones:
                located_count_by_robot[cone.robot_name] = (
                    located_count_by_robot.get(cone.robot_name, 0) + 1
                )

        with self.shared.lock:
            self.shared.latest_target_cones = [
                c for c in all_cones if c.class_name == TARGET_CLASS
            ]
            self.shared.located_objects = located_objects
            self.shared.matched_demand_points = matched
            self.shared.total_detections = sum(
                s.total_detections for s in self.shared.camera_stats.values()
            )
            self.shared.total_target_detections = sum(
                s.target_detections for s in self.shared.camera_stats.values()
            )
            self.shared.unique_detections = len(located_objects)

            for robot_name, count in located_count_by_robot.items():
                stats = self.shared.camera_stats.setdefault(robot_name, CameraStats())
                stats.located_detections = count


def run_ros_statistics_thread(
    robots: List[RobotInfo],
    demand_points: List[DemandPointInfo],
    shared: SharedState,
):
    if rclpy is None or String is None:
        with shared.lock:
            shared.status = "ROS/std_msgs imports unavailable. Is ROS sourced?"
        return

    rclpy.init(args=None)
    node = ConeStatisticsNode(robots, demand_points, shared)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        shared.recompute_callback = None
        node.destroy_node()
        rclpy.shutdown()


class DetectionViewer(tk.Tk):
    

    def __init__(
        self,
        gray_img: Image.Image,
        robots: List[RobotInfo],
        demand_points: List[DemandPointInfo],
        shared: SharedState,
        scale: float,
        on_close,
    ):
        super().__init__()

        self.title("ROS 2 Unique Cone Detection Viewer")

        self.gray_img = gray_img
        self.robots = robots
        self.demand_points = demand_points
        self.shared = shared
        #self.scale = scale
        self.on_close = on_close

        self.world_to_image = WorldImageTransform.from_points(
            robots,
            demand_points,
        )

        rgb = gray_img.convert("RGB")

        MIN_DISPLAY_WIDTH = 900
        MIN_DISPLAY_HEIGHT = 700
        
        auto_scale = max(scale, MIN_DISPLAY_WIDTH / rgb.width, 
                            MIN_DISPLAY_HEIGHT / rgb.height
        )

        if auto_scale != 1.0:
            new_size = (
                max(1, int(rgb.width * auto_scale)),
                max(1, int(rgb.height * auto_scale)),
            )
            rgb = rgb.resize(new_size, Image.NEAREST)
        
        self.scale = auto_scale

        self.tk_img = ImageTk.PhotoImage(rgb)

        self.canvas = tk.Canvas(
            self,
            width=self.tk_img.width(),
            height=self.tk_img.height(),
            bg="black",
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)

        self.side = ttk.Frame(self, padding=8)
        self.side.grid(row=0, column=1, sticky="ns")

        controls = ttk.Frame(self.side)
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 8))

        self.show_cones_var = tk.BooleanVar(value=True)

        ttk.Checkbutton(
            controls,
            text="Show cones",
            variable=self.show_cones_var,
            command=self.redraw_dynamic,
        ).grid(row=0, column=0, sticky="w")

        ttk.Button(
            controls,
            text="Refresh",
            command=self.force_refresh,
        ).grid(row=0, column=1, padx=(8, 0))

        self.summary = tk.Text(self.side, width=72, height=36, wrap="word")
        self.summary.grid(row=1, column=0, sticky="nsew")

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self.side.grid_rowconfigure(1, weight=1)

        self.static_items: List[int] = []
        self.dynamic_items: List[int] = []

        self.draw_static_scene()
        self.after(GUI_REFRESH_MS, self.refresh_loop)
        self.protocol("WM_DELETE_WINDOW", self.close)

    def force_refresh(self):
        recompute = self.shared.recompute_callback
        if recompute is not None:
            recompute()
        self.redraw_dynamic()

    def sx(self, u: float) -> float:
        return u * self.scale

    def sy(self, v: float) -> float:
        return v * self.scale

    def world_to_canvas(self, x: float, y: float) -> Tuple[float, float]:
        u, v = self.world_to_image.world_to_image(x, y)
        return self.sx(u), self.sy(v)

    def draw_static_scene(self):
        for item in self.static_items:
            self.canvas.delete(item)

        self.static_items.clear()

        for robot in self.robots:
            u = self.sx(robot.image_u)
            v = self.sy(robot.image_v)
            r = 6

            self.static_items.append(
                self.canvas.create_rectangle(
                    u - r,
                    v - r,
                    u + r,
                    v + r,
                    fill="yellow",
                    outline="black",
                )
            )

            self.static_items.append(
                self.canvas.create_text(
                    u + 8,
                    v + 8,
                    text=robot.name,
                    fill="yellow",
                    anchor="w",
                )
            )

    def redraw_dynamic(self):
        for item in self.dynamic_items:
            self.canvas.delete(item)

        self.dynamic_items.clear()

        with self.shared.lock:
            cones = list(self.shared.latest_target_cones)
            located_objects = list(self.shared.located_objects)
            matched = set(self.shared.matched_demand_points)
            stats_snapshot = self.make_stats_text_locked()

        if self.show_cones_var.get():
            for cone in cones:
                print(
                    "CONE",
                    cone.robot_name,
                    "x", cone.camera_x,
                    "y", cone.camera_y,
                    "yaw_deg", math.degrees(cone.yaw_center),
                )
                poly = cone.sector_polygon()
                coords: List[float] = []

                for x, y in poly:
                    cx, cy = self.world_to_canvas(x, y)
                    coords.extend([cx, cy])

                if len(coords) >= 6:
                    self.dynamic_items.append(
                        self.canvas.create_polygon(
                            coords,
                            outline="orange",
                            fill="",
                            width=1,
                        )
                    )

        for point in self.demand_points:
            u = self.sx(point.image_u)
            v = self.sy(point.image_v)
            r = 5
            color = "lime green" if point.name in matched else "red"

            self.dynamic_items.append(
                self.canvas.create_oval(
                    u - r,
                    v - r,
                    u + r,
                    v + r,
                    fill=color,
                    outline="black",
                )
            )

            self.dynamic_items.append(
                self.canvas.create_text(
                    u + 8,
                    v - 8,
                    text=point.name,
                    fill=color,
                    anchor="w",
                )
            )

        for i, obj in enumerate(located_objects, start=1):
            cx, cy = self.world_to_canvas(obj.estimated_x, obj.estimated_y)
            r = 6

            self.dynamic_items.append(
                self.canvas.create_oval(
                    cx - r,
                    cy - r,
                    cx + r,
                    cy + r,
                    fill="deep sky blue",
                    outline="black",
                )
            )

            label = f"est_{i}"

            if obj.matched_demand_point:
                label += f" -> {obj.matched_demand_point}"

            self.dynamic_items.append(
                self.canvas.create_text(
                    cx + 8,
                    cy + 8,
                    text=label,
                    fill="deep sky blue",
                    anchor="w",
                )
            )

        self.summary.configure(state="normal")
        self.summary.delete("1.0", "end")
        self.summary.insert("end", stats_snapshot)
        self.summary.configure(state="disabled")

    def make_stats_text_locked(self) -> str:
        lines = [
            f"Status: {self.shared.status}",
            "",
            f"Target class: {TARGET_CLASS}",
            f"Total detections: {self.shared.total_detections}",
            f"Target detections: {self.shared.total_target_detections}",
            f"Unique detections: {self.shared.unique_detections}",
            "",
            "Legend:",
            "  yellow = camera/robot",
            "  green  = demand point successfully located",
            "  red    = demand point not located",
            "  blue   = estimated located target",
            "  orange = current target bearing cone",
            "",
            "Statistics per camera:",
        ]

        for robot in self.robots:
            s = self.shared.camera_stats.get(robot.name, CameraStats())

            lines.extend(
                [
                    f"  {robot.name}:",
                    f"    total detections: {s.total_detections}",
                    f"    target detections: {s.target_detections}",
                    f"    detections used in located objects: {s.located_detections}",
                ]
            )

        lines.append("")
        lines.append("Located objects:")

        for i, obj in enumerate(self.shared.located_objects, start=1):
            matched = obj.matched_demand_point or "not matched to demand point"

            lines.append(
                f"  {i}. {obj.class_name}: "
                f"x={obj.estimated_x:.2f}, "
                f"y={obj.estimated_y:.2f}, "
                f"cones={len(obj.cones)}, "
                f"{matched}"
            )

        return "\n".join(lines)

    def refresh_loop(self):
        self.redraw_dynamic()
        self.after(GUI_REFRESH_MS, self.refresh_loop)

    def close(self):
        self.on_close()
        self.destroy()


@dataclass
class WorldImageTransform:
    ax: float
    bx: float
    ay: float
    by: float

    @classmethod
    def from_points(
        cls,
        robots: List[RobotInfo],
        demand_points: List[DemandPointInfo],
    ) -> "WorldImageTransform":
        world_x: List[float] = []
        img_u: List[float] = []
        world_y: List[float] = []
        img_v: List[float] = []

        for robot in robots:
            world_x.append(robot.x)
            world_y.append(robot.y)
            img_u.append(robot.image_u)
            img_v.append(robot.image_v)

        for point in demand_points:
            world_x.append(point.x)
            world_y.append(point.y)
            img_u.append(point.image_u)
            img_v.append(point.image_v)

        ax, bx = fit_line(world_x, img_u)
        ay, by = fit_line(world_y, img_v)

        return cls(ax=ax, bx=bx, ay=ay, by=by)

    def world_to_image(self, x: float, y: float) -> Tuple[float, float]:
        return self.ax * x + self.bx, self.ay * y + self.by


def fit_line(xs: List[float], ys: List[float]) -> Tuple[float, float]:
    if len(xs) < 2:
        return 1.0, 0.0

    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)

    var_x = sum((x - mean_x) ** 2 for x in xs)

    if var_x < 1e-12:
        return 1.0, mean_y - mean_x

    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))

    a = cov / var_x
    b = mean_y - a * mean_x

    return a, b