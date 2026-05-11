#!/usr/bin/env python3
"""
Visibility / line-of-sight viewer for Gazebo-style heightmaps.

What this script does:

1. Loads terrain/camera/demand-point data from a JSON file.
2. Uses robot model_type to choose camera specs.
3. Checks whether each demand point is inside each camera's horizontal/vertical FOV and range.
4. Uses 2D fast voxel traversal over heightmap pixels to check terrain obstruction.
5. Shows the heightmap in Tkinter and draws camera-to-demand-point rays.

Expected call style from another script:
    python visibility_los_viewer.py --data path/to/data.json

The JSON should contain the structure:
    {
        "terrain": {...},
        "robots": [...],
        "demand_points": [...]
    }

Important assumptions:
- robot["image_u"], robot["image_v"], point["image_u"], point["image_v"] are heightmap image pixel coordinates.
- robot["x"], robot["y"], robot["z"] and point["x"], point["y"], point["z"] are world/Gazebo meters.
- robot["yaw"] is in radians.
- camera FOVs are in radians.
- camera height in CAMERA_SPECS_DB means height above robot placement/world z.
- demand-point height is configurable and defaults to 1.7 m.
- max_range is in meters.

Install dependency:
    pip install pillow
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, messagebox

DEBUG_CONFIG = True
######################## Camera specs #######################

@dataclass(frozen=True)
class CameraSpecs:
    camera_type: int
    height: float              # meters above robot placement/world z
    horizontal_fov: float      # radians
    vertical_fov: float        # radians
    max_range: float           # meters


CAMERA_SPECS_DB: Dict[int, CameraSpecs] = {
    1: CameraSpecs(
        camera_type=1,
        height=0.3675,
        horizontal_fov=1.047,
        vertical_fov=0.817,
        max_range=50.0,
    ),
    2: CameraSpecs(
        camera_type=2,
        height=0.103,
        horizontal_fov=1.085595,
        vertical_fov=0.851,
        max_range=100.0,
    ),
}

CAMERA_TYPE_TO_NAME = {
    1: "jackal",
    2: "turtlebot",
}

CAMERA_NAME_TO_TYPE = {
    "jackal": 1,
    "turtlebot": 2,
    "pi": 2
}


######################## Basic math/helpers #######################

def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def angle_diff_rad(a: float, b: float) -> float:
    """Smallest signed difference a - b in radians, in [-pi, pi]."""
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def safe_float(d: Dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(d.get(key, default))
    except (TypeError, ValueError):
        return default


def safe_int(d: Dict[str, Any], key: str, default: int = 0) -> int:
    try:
        return int(round(float(d.get(key, default))))
    except (TypeError, ValueError):
        return default


def get_camera_specs(robot: Dict[str, Any]) -> Optional[CameraSpecs]:
    model_type = str(robot.get("model_type", "")).strip().lower()
    camera_type = CAMERA_NAME_TO_TYPE.get(model_type)
    if camera_type is None:
        return None
    return CAMERA_SPECS_DB.get(camera_type)


######################## Heightmap conversion #######################


def load_heightmap_grayscale(path: str | Path) -> Image.Image:
    """Load heightmap image as grayscale. Supports common PIL-readable formats."""
    img = Image.open(path)
    return img.convert("L")


def pixel_intensity_to_world_height(intensity: int, terrain: Dict[str, Any]) -> float:
    """
    Convert grayscale pixel intensity to world height.

    For a Gazebo-style heightmap, size_z is treated as the vertical terrain span.
    pos_z is treated as the terrain vertical offset.

    If your existing code already stores demand/camera z from Gazebo placement,
    this conversion is mainly used for obstruction heights between them.
    """
    size_z = safe_float(terrain, "size_z", 1.0)
    pos_z = safe_float(terrain, "pos_z", 0.0)
    return pos_z + (float(intensity) / 255.0) * size_z


def terrain_height_at_pixel(gray_img: Image.Image, u: int, v: int, terrain: Dict[str, Any]) -> Optional[float]:
    w, h = gray_img.size
    if u < 0 or v < 0 or u >= w or v >= h:
        return None
    return pixel_intensity_to_world_height(gray_img.getpixel((u, v)), terrain)



######################## 2D fast voxel traversal #######################

def fast_voxel_traversal_2d(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    width: int,
    height: int,
) -> List[Tuple[int, int, float]]:
    """
    Return grid cells touched by the segment from (x0, y0) to (x1, y1).

    Coordinates are in pixel/grid space. Returned list contains:
        (cell_u, cell_v, t_enter)
    where t_enter is the parametric distance along the segment in [0, 1].

    This is the 2D version of fast voxel traversal / Amanatides-Woo style stepping.
    """
    cells: List[Tuple[int, int, float]] = []

    dx = x1 - x0
    dy = y1 - y0

    ix = int(math.floor(x0))
    iy = int(math.floor(y0))
    end_ix = int(math.floor(x1))
    end_iy = int(math.floor(y1))

    if not (0 <= ix < width and 0 <= iy < height):
        return cells

    step_x = 1 if dx > 0 else -1 if dx < 0 else 0
    step_y = 1 if dy > 0 else -1 if dy < 0 else 0

    if step_x != 0:
        next_grid_x = ix + 1 if step_x > 0 else ix
        t_max_x = (next_grid_x - x0) / dx
        t_delta_x = 1.0 / abs(dx)
    else:
        t_max_x = math.inf
        t_delta_x = math.inf

    if step_y != 0:
        next_grid_y = iy + 1 if step_y > 0 else iy
        t_max_y = (next_grid_y - y0) / dy
        t_delta_y = 1.0 / abs(dy)
    else:
        t_max_y = math.inf
        t_delta_y = math.inf

    t_enter = 0.0
    max_steps = width + height + 10

    for _ in range(max_steps):
        if 0 <= ix < width and 0 <= iy < height:
            cells.append((ix, iy, clamp(t_enter, 0.0, 1.0)))
        else:
            break

        if ix == end_ix and iy == end_iy:
            break

        # Tie handling: when crossing a corner, step both axes.
        # This makes the traversal conservative/supercover-like.
        if abs(t_max_x - t_max_y) < 1e-12:
            t_enter = t_max_x
            ix += step_x
            iy += step_y
            t_max_x += t_delta_x
            t_max_y += t_delta_y
        elif t_max_x < t_max_y:
            t_enter = t_max_x
            ix += step_x
            t_max_x += t_delta_x
        else:
            t_enter = t_max_y
            iy += step_y
            t_max_y += t_delta_y

        if t_enter > 1.0:
            break

    return cells



####################### Visibility logic #################################


@dataclass
class VisibilityResult:
    camera_name: str
    point_name: str
    camera_image_u: float
    camera_image_v: float
    point_image_u: float
    point_image_v: float
    visible: bool
    inside_frustum: bool
    clear_los: bool
    reason: str
    traversed_cells: List[Tuple[int, int, float]]
    blocking_cell: Optional[Tuple[int,int]] = None


def inside_camera_frustum(
    robot: Dict[str, Any],
    point: Dict[str, Any],
    specs: CameraSpecs,
    object_height: float,
) -> Tuple[bool, str]:
    cam_x = safe_float(robot, "x")
    cam_y = safe_float(robot, "y")
    cam_z = safe_float(robot, "z") + specs.height

    obj_x = safe_float(point, "x")
    obj_y = safe_float(point, "y")
    obj_z = safe_float(point, "z") + object_height

    dx = obj_x - cam_x
    dy = obj_y - cam_y
    dz = obj_z - cam_z

    horizontal_dist = math.hypot(dx, dy)
    if (DEBUG_CONFIG):
        print(
            f"DEBUG camera={robot.get('name')} point={point.get('name')}: "
            f"cam=({cam_x:.5f}, {cam_y:.5f}, {cam_z:.5f}) "
            f"obj=({obj_x:.5f}, {obj_y:.5f}, {obj_z:.5f}) "
            f"dx={dx:.5f} dy={dy:.5f} dz={dz:.5f} "
            f"horizontal_dist={horizontal_dist:.5f} "
            f"range={specs.max_range:.5f}"
        )

    if horizontal_dist > specs.max_range:
        return False, f"outside range: {horizontal_dist:.2f} m > {specs.max_range:.2f} m"

    yaw = safe_float(robot, "yaw")
    target_yaw = math.atan2(dy, dx)
    h_angle = abs(angle_diff_rad(target_yaw, yaw))
    if h_angle > specs.horizontal_fov / 2.0:
        return False, f"outside horizontal FOV: {math.degrees(h_angle):.1f} deg"

    # optical axis assumed horizontal 
    # vertical angle is just elevation angle
    v_angle = abs(math.atan2(dz, max(horizontal_dist, 1e-9)))
    if v_angle > specs.vertical_fov / 2.0:
        return False, f"outside vertical FOV: {math.degrees(v_angle):.1f} deg"

    return True, "inside frustum"


def line_of_sight_clear(
    gray_img: Image.Image,
    terrain: Dict[str, Any],
    robot: Dict[str, Any],
    point: Dict[str, Any],
    specs: CameraSpecs,
    object_height: float,
    terrain_margin: float = 0.0,
) -> Tuple[bool, str, List[Tuple[int, int, float]], Optional[Tuple[int, int]]]:
    w, h = gray_img.size

    u0 = safe_float(robot, "image_u")
    v0 = safe_float(robot, "image_v")
    u1 = safe_float(point, "image_u")
    v1 = safe_float(point, "image_v")

    cam_z = safe_float(robot, "z") + specs.height
    obj_z = safe_float(point, "z") + object_height

    cells = fast_voxel_traversal_2d(u0, v0, u1, v1, w, h)
    if not cells:
        return False, "ray starts outside heightmap", cells, None

    # first cell contains the camera and the last cell contains the target
    interior = cells[1:-1]

    worst_block: Optional[Tuple[int, int, float, float]] = None

    for u, v, t in interior:
        terrain_z = terrain_height_at_pixel(gray_img, u, v, terrain)
        if terrain_z is None:
            return False, "ray left heightmap", cells, None

        ray_z = cam_z + t * (obj_z - cam_z)

        if terrain_z > ray_z + terrain_margin:
            worst_block = (u, v, terrain_z, ray_z)
            break

    if worst_block is not None:
        u, v, terrain_z, ray_z = worst_block
        return (
            False,
            f"blocked at pixel ({u}, {v}): terrain {terrain_z:.2f} m > ray {ray_z:.2f} m",
            cells, (u,v)
        )

    return True, "clear line of sight", cells, None


def evaluate_visibility(
    gray_img: Image.Image,
    data: Dict[str, Any],
    object_height: float,
    terrain_margin: float,
) -> List[VisibilityResult]:
    terrain = data["terrain"]
    robots = data.get("robots", [])
    points = data.get("demand_points", [])

    results: List[VisibilityResult] = []

    for robot in robots:
        specs = get_camera_specs(robot)
        camera_name = str(robot.get("name", robot.get("model_type", "camera")))

        if specs is None:
            for point in points:
                results.append(
                    VisibilityResult(
                        camera_name=camera_name,
                        point_name=str(point.get("name", "point")),
                        camera_image_u=safe_float(robot, "image_u"),
                        camera_image_v=safe_float(robot, "image_v"),
                        point_image_u=safe_float(point, "image_u"),
                        point_image_v=safe_float(point, "image_v"),
                        visible=False,
                        inside_frustum=False,
                        clear_los=False,
                        reason=f"unknown camera model_type: {robot.get('model_type')}",
                        traversed_cells=[],
                    )
                )
            continue

        for point in points:
            point_name = str(point.get("name", "point"))

            inside, reason = inside_camera_frustum(robot, point, specs, object_height)
            if not inside:
                cells = fast_voxel_traversal_2d(
                    safe_float(robot, "image_u"),
                    safe_float(robot, "image_v"),
                    safe_float(point, "image_u"),
                    safe_float(point, "image_v"),
                    gray_img.size[0],
                    gray_img.size[1],
                )
                results.append(
                    VisibilityResult(
                        camera_name=camera_name,
                        point_name=point_name,
                        camera_image_u=safe_float(robot, "image_u"),
                        camera_image_v=safe_float(robot, "image_v"),
                        point_image_u=safe_float(point, "image_u"),
                        point_image_v=safe_float(point, "image_v"),
                        visible=False,
                        inside_frustum=False,
                        clear_los=False,
                        reason=reason,
                        traversed_cells=cells,
                        blocking_cell=None

                    )
                )
                continue

            clear, los_reason, cells, blocking_cell = line_of_sight_clear(
                gray_img=gray_img,
                terrain=terrain,
                robot=robot,
                point=point,
                specs=specs,
                object_height=object_height,
                terrain_margin=terrain_margin,
            )

            results.append(
                VisibilityResult(
                    camera_name=camera_name,
                    point_name=point_name,
                    camera_image_u=safe_float(robot, "image_u"),
                    camera_image_v=safe_float(robot, "image_v"),
                    point_image_u=safe_float(point, "image_u"),
                    point_image_v=safe_float(point, "image_v"),
                    visible=clear,
                    inside_frustum=True,
                    clear_los=clear,
                    reason=los_reason,
                    traversed_cells=cells,
                    blocking_cell=blocking_cell
                )
            )

    return results


######################## Tkinter viewer #########################

class VisibilityViewer(tk.Tk):
    def __init__(
        self,
        gray_img: Image.Image,
        data: Dict[str, Any],
        results: List[VisibilityResult],
        scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.title("Heightmap Line-of-Sight Viewer")

        self.gray_img = gray_img
        self.data = data
        self.results = results
        #self.scale = scale

        rgb = gray_img.convert("RGB")

        MIN_DISPLAY_WIDTH = 500
        MIN_DISPLAY_HEIGHT = 500
        auto_scale = max( scale, MIN_DISPLAY_WIDTH / rgb.width,
            MIN_DISPLAY_HEIGHT / rgb.height,
        )

        if auto_scale != 1.0:
            new_size = (max(1, int(rgb.width * auto_scale)), max(1, int(rgb.height * auto_scale)))
            rgb = rgb.resize(new_size, Image.NEAREST)
        
        self.scale = auto_scale

        self.tk_img = ImageTk.PhotoImage(rgb)

        self.canvas = tk.Canvas(self, width=self.tk_img.width(), height=self.tk_img.height(), bg="black")
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)

        self.connection_item_ids: List[int] = []
        self.show_connections_var = tk.BooleanVar(value=False)

        self.side = ttk.Frame(self, padding=8)
        self.side.grid(row=0, column=1, sticky="ns")

        controls = ttk.Frame(self.side)
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 8))

        self.show_connections_check = ttk.Checkbutton(
            controls,
            text="Show connections",
            variable=self.show_connections_var,
            command=self.toggle_connections,
        )
        self.show_connections_check.grid(row=0, column=0, sticky="w")

        self.coverage_stats_button = ttk.Button(
            controls,
            text="Coverage statistics",
            command=self.show_coverage_statistics,
        )
        self.coverage_stats_button.grid(row=0, column=1, sticky="w", padx=(8, 0))

        self.summary = tk.Text(self.side, width=72, height=36, wrap="word")
        self.summary.grid(row=1, column=0, sticky="nsew")

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self.side.grid_rowconfigure(1, weight=1)

        self.draw_scene()
        self.fill_summary()

    def sx(self, u: float) -> float:
        return u * self.scale

    def sy(self, v: float) -> float:
        return v * self.scale

    def draw_scene(self) -> None:
        robots = self.data.get("robots", [])
        points = self.data.get("demand_points", [])

        # drawing demand points
        for point in points:
            u = safe_float(point, "image_u")
            v = safe_float(point, "image_v")
            name = str(point.get("name", "point"))
            r = 5
            self.canvas.create_oval(
                self.sx(u) - r, self.sy(v) - r,
                self.sx(u) + r, self.sy(v) + r,
                fill="cyan", outline="black",
            )
            self.canvas.create_text(
                self.sx(u) + 8, self.sy(v) - 8,
                text=name,
                fill="cyan",
                anchor="w",
            )

        # drawing cameras last
        for robot in robots:
            u = safe_float(robot, "image_u")
            v = safe_float(robot, "image_v")
            yaw = safe_float(robot, "yaw")
            name = str(robot.get("name", robot.get("model_type", "camera")))
            specs = get_camera_specs(robot)

            r = 6
            self.canvas.create_rectangle(
                self.sx(u) - r, self.sy(v) - r,
                self.sx(u) + r, self.sy(v) + r,
                fill="yellow", outline="black",
            )
            self.canvas.create_text(
                self.sx(u) + 8, self.sy(v) + 8,
                text=name,
                fill="yellow",
                anchor="w",
            )

            # approximate horizontal FOV rays on image plane
            if specs is not None:
                ray_len_px = 60
                for sign in (-1, 1):
                    a = yaw + sign * specs.horizontal_fov / 2.0
                    # u -> right,  v -> down
                    x2 = self.sx(u + math.cos(a) * ray_len_px)
                    y2 = self.sy(v - math.sin(a) * ray_len_px)
                    self.canvas.create_line(self.sx(u), self.sy(v), x2, y2, fill="yellow", dash=(4, 3))

    def toggle_connections(self) -> None:
        if self.show_connections_var.get():
            self.draw_connections()
        else:
            self.clear_connections()

    def clear_connections(self) -> None:
        for item_id in self.connection_item_ids:
            self.canvas.delete(item_id)
        self.connection_item_ids.clear()

    def draw_connections(self) -> None:
        self.clear_connections()

        # only show pairs inside the corresponding camera cone/frustum
        # green = clear view, red = terrain-obstructed
        for res in self.results:
            if not res.inside_frustum:
                continue

            color = "lime green" if res.visible else "red"

            line_id = self.canvas.create_line(
                self.sx(res.camera_image_u), self.sy(res.camera_image_v),
                self.sx(res.point_image_u), self.sy(res.point_image_v),
                fill=color,
                width=2,
            )
            self.connection_item_ids.append(line_id)

            #for u, v, _t in res.traversed_cells:
            #    x0 = self.sx(u)
            #    y0 = self.sy(v)
            #    x1 = self.sx(u + 1)
            #    y1 = self.sy(v + 1)
            #    rect_id = self.canvas.create_rectangle(x0, y0, x1, y1, outline=color)
            #    self.connection_item_ids.append(rect_id)
            if res.blocking_cell is not None:
                u, v = res.blocking_cell
                x0 = self.sx(u)
                y0 = self.sy(v)
                x1 = self.sx(u + 1)
                y1 = self.sy(v + 1)
                rect_id = self.canvas.create_rectangle(x0, y0, x1, y1, outline="red", width=3)
                self.connection_item_ids.append(rect_id)

    def coverage_statistics(self) -> Tuple[int, int, int, Dict[str, int]]:
        points = self.data.get("demand_points", [])
        point_names = [str(point.get("name", "point")) for point in points]
        coverage_by_point = {name: 0 for name in point_names}

        for res in self.results:
            if res.visible:
                coverage_by_point[res.point_name] = coverage_by_point.get(res.point_name, 0) + 1

        total = len(point_names)
        covered_once = sum(1 for name in point_names if coverage_by_point.get(name, 0) >= 1)
        covered_twice = sum(1 for name in point_names if coverage_by_point.get(name, 0) >= 2)
        return total, covered_once, covered_twice, coverage_by_point

    def show_coverage_statistics(self) -> None:
        total, covered_once, covered_twice, coverage_by_point = self.coverage_statistics()
        not_covered = total - covered_once

        lines = [
            f"Total demand points: {total}",
            f"Covered at least once: {covered_once}",
            f"Covered at least twice: {covered_twice}",
            f"Not covered: {not_covered}",
            "",
            "Coverage by demand point:",
        ]

        for name, count in sorted(coverage_by_point.items()):
            lines.append(f"  {name}: {count}")

        messagebox.showinfo("Coverage statistics", "\n".join(lines))

    def fill_summary(self) -> None:
        visible_count = sum(1 for r in self.results if r.visible)
        self.summary.insert("end", f"Visibility results: {visible_count}/{len(self.results)} camera-point pairs visible\n\n")
        self.summary.insert("end", "Legend:\n")
        self.summary.insert("end", "  green  = visible connection, shown only when enabled\n")
        self.summary.insert("end", "  red    = inside FOV/range but terrain-blocked, shown only when enabled\n")
        self.summary.insert("end", "  cyan   = demand point\n")
        self.summary.insert("end", "  yellow = camera/robot\n\n")

        total, covered_once, covered_twice, _coverage_by_point = self.coverage_statistics()
        self.summary.insert("end", "Coverage summary:\n")
        self.summary.insert("end", f"  total demand points: {total}\n")
        self.summary.insert("end", f"  covered at least once: {covered_once}\n")
        self.summary.insert("end", f"  covered at least twice: {covered_twice}\n\n")

        for r in self.results:
            status = "VISIBLE" if r.visible else "NOT VISIBLE"
            self.summary.insert(
                "end",
                f"[{status}] camera={r.camera_name} -> point={r.point_name}\n"
                f"    inside_frustum={r.inside_frustum}, clear_los={r.clear_los}\n"
                f"    reason: {r.reason}\n"
                f"    traversed cells: {len(r.traversed_cells)}\n\n",
            )

        self.summary.configure(state="disabled")


######################## CLI #######################

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize camera line-of-sight over a heightmap.")
    parser.add_argument("--data", required=True, help="Path to JSON data file.")
    parser.add_argument(
        "--object-height",
        type=float,
        default=1.7,
        help="Height of demand object above its placement z, in meters. Default: 1.7",
    )
    parser.add_argument(
        "--terrain-margin",
        type=float,
        default=0.0,
        help="Allowed terrain/ray tolerance in meters. Positive values make blocking less sensitive. Default: 0.0",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Display scale for Tkinter image. Default: 1.0",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Only print results, do not open Tkinter viewer.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    data_path = Path(args.data)
    with data_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    terrain = data.get("terrain", {})
    heightmap_path = terrain.get("heightmap_path")
    if not heightmap_path:
        raise ValueError("data['terrain']['heightmap_path'] is missing")

    gray_img = load_heightmap_grayscale(heightmap_path)

    results = evaluate_visibility(
        gray_img=gray_img,
        data=data,
        object_height=args.object_height,
        terrain_margin=args.terrain_margin,
    )

    for r in results:
        status = "VISIBLE" if r.visible else "NOT_VISIBLE"
        print(
            f"{status}: camera={r.camera_name} point={r.point_name} "
            f"inside_frustum={r.inside_frustum} clear_los={r.clear_los} reason={r.reason}"
        )

    if not args.no_gui:
        app = VisibilityViewer(gray_img=gray_img, data=data, results=results, scale=args.scale)
        app.mainloop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
