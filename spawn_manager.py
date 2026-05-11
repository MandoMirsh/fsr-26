#!/usr/bin/env python3
"""
ROS 2 / Gazebo classic spawn manager GUI.

Expected layout beside this script:

models/
  terrain_1_model/
    model.sdf or model_1.sdf
    materials/textures/heightmap.png
  ... terrain_10_model/
  jackal_sensor_model_1/model.sdf
  ... jackal_sensor_model_10/model.sdf
  pi_custom_1/model-1_4_.sdf
  ... pi_custom_10/model-1_4_.sdf

Run after Gazebo has been started with the factory plugin, for example:
  gazebo --verbose -s libgazebo_ros_factory.so

Requires:
  sudo apt install ros-$ROS_DISTRO-gazebo-ros-pkgs python3-pil python3-pil.imagetk
"""

from __future__ import annotations

import math
import re
import sys
import subprocess
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox, ttk, simpledialog
from typing import Optional
import xml.etree.ElementTree as ET

from PIL import Image, ImageTk

import rclpy
from gazebo_msgs.srv import SpawnEntity
from geometry_msgs.msg import Pose, Quaternion

from visibility_los_viewer import evaluate_visibility

import json
import tempfile


TERRAIN_RE = re.compile(r"^terrain_(\d+)_model$")
JACKAL_RE = re.compile(r"^jackal_sensor_model_(\d+)$")
PI_RE = re.compile(r"^pi_custom_(\d+)$")

DISPLAY_MAX_W = 760
DISPLAY_MAX_H = 560
DEFAULT_CLEARANCE_M = 0.15


@dataclass(frozen=True)
class HeightmapInfo:
    name: str
    model_dir: Path
    sdf_path: Path
    image_path: Path
    size_x: float
    size_y: float
    size_z: float
    pos_x: float
    pos_y: float
    pos_z: float


@dataclass(frozen=True)
class SpawnTarget:
    name: str
    sdf_path: Path


def parse_vec3(text: Optional[str], default: tuple[float, float, float]) -> tuple[float, float, float]:
    if not text:
        return default
    parts = [float(x) for x in text.split()[:3]]
    if len(parts) != 3:
        return default
    return parts[0], parts[1], parts[2]


def find_sdf(model_dir: Path) -> Path:
    preferred = [model_dir / "model.sdf", model_dir / "model_1.sdf"]
    for path in preferred:
        if path.exists():
            return path
    matches = sorted(model_dir.glob("*.sdf"))
    if not matches:
        raise FileNotFoundError(f"No .sdf file in {model_dir}")
    return matches[0]


def load_heightmap_info(model_dir: Path) -> HeightmapInfo:
    sdf_path = model_dir / "model_1.sdf"
    image_path = model_dir / "materials" / "textures" / "heightmap.png"

    if not sdf_path.exists():
        raise FileNotFoundError(f"Missing terrain SDF: {sdf_path}")
    if not image_path.exists():
        raise FileNotFoundError(f"Missing terrain heightmap: {image_path}")

    text = sdf_path.read_text(encoding="utf-8-sig").lstrip()
    root = ET.fromstring(text)

    heightmap = root.find(".//heightmap")
    if heightmap is None:
        raise ValueError(f"No <heightmap> found in {sdf_path}")

    size_text = heightmap.findtext("size", default="100 100 10").strip()
    pos_text = heightmap.findtext("pos", default="0 0 0").strip()

    size_x, size_y, size_z = map(float, size_text.split())
    pos_x, pos_y, pos_z = map(float, pos_text.split())

    return HeightmapInfo(
        name=model_dir.name,
        model_dir=model_dir,
        sdf_path=sdf_path,
        image_path=image_path,
        size_x=size_x,
        size_y=size_y,
        size_z=size_z,
        pos_x=pos_x,
        pos_y=pos_y,
        pos_z=pos_z,
    )


def yaw_to_quaternion(yaw: float) -> Quaternion:
    q = Quaternion()
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw / 2.0)
    q.w = math.cos(yaw / 2.0)
    return q


class GazeboSpawner:
    def __init__(self) -> None:
        rclpy.init(args=None)
        self.node = rclpy.create_node("spawn_manager_gui")
        self.client = self.node.create_client(SpawnEntity, "/spawn_entity")

    def spawn_sdf(self, entity_name: str, sdf_path: Path, x: float, y: float, z: float, yaw: float = 0.0) -> tuple[bool, str]:
        if not self.client.wait_for_service(timeout_sec=5.0):
            return False, "Gazebo /spawn_entity service is not available. Did you start Gazebo with libgazebo_ros_factory.so?"

        request = SpawnEntity.Request()
        request.name = entity_name
        request.xml = sdf_path.read_text(encoding="utf-8")
        request.robot_namespace = entity_name
        request.reference_frame = "world"
        request.initial_pose = Pose()
        request.initial_pose.position.x = float(x)
        request.initial_pose.position.y = float(y)
        request.initial_pose.position.z = float(z)
        request.initial_pose.orientation = yaw_to_quaternion(yaw)

        future = self.client.call_async(request)
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=10.0)
        if future.result() is None:
            return False, "Spawn service call timed out or failed."
        result = future.result()
        return bool(result.success), str(result.status_message)

    def shutdown(self) -> None:
        self.node.destroy_node()
        rclpy.shutdown()


class YawDial(tk.Canvas):
    def __init__(self, master: tk.Misc, command=None, **kwargs) -> None:
        super().__init__(master, width=160, height=160, bg="white", highlightthickness=1, **kwargs)
        self.command = command
        self.yaw = 0.0
        self.enabled = False
        self.bind("<Button-1>", self.on_event)
        self.bind("<B1-Motion>", self.on_event)
        self.draw()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        self.draw()

    def on_event(self, event) -> None:
        if not self.enabled:
            return
        cx = cy = 80
        # Canvas y grows downward; make positive yaw counter-clockwise in world convention.
        self.yaw = math.atan2(cy - event.y, event.x - cx)
        self.draw()
        if self.command:
            self.command(self.yaw)

    def draw(self) -> None:
        self.delete("all")
        cx = cy = 80
        r = 60
        color = "black" if self.enabled else "gray"
        self.create_oval(cx - r, cy - r, cx + r, cy + r, outline=color, width=2)
        self.create_line(cx, cy, cx + r * math.cos(self.yaw), cy - r * math.sin(self.yaw), fill=color, width=4, arrow=tk.LAST)
        self.create_text(cx, cy + 70, text=f"yaw: {math.degrees(self.yaw):.1f}°", fill=color)



class SpawnManagerGUI(tk.Tk):
    def __init__(self, models_dir: Path) -> None:
        super().__init__()
        self.title("Model Spawn Manager Window")
        self.models_dir = models_dir
        self.spawner = GazeboSpawner()

        self.terrains: dict[str, HeightmapInfo] = self.discover_terrains()
        self.robot_dirs = self.discover_robots()
        self.next_jackal = 1
        self.next_pi = 1
        self.first_robot_spawned = False

        self.selected_terrain: Optional[HeightmapInfo] = None
        self.height_img: Optional[Image.Image] = None
        self.height_gray: Optional[Image.Image] = None
        self.preview_img: Optional[ImageTk.PhotoImage] = None
        self.preview_scale = 2.0
        self.spawn_x = 0.0
        self.spawn_y = 0.0
        self.spawn_z = DEFAULT_CLEARANCE_M
        self.clearance = tk.DoubleVar(value=DEFAULT_CLEARANCE_M)

        self.video_viewer_process = None

        self.experiment_runner_process = None

        self.spawned_robots = []
        self.active_terrain_info = None

        self.show_positions_var = tk.BooleanVar(value=True)
        
        self.heightmap_photo = None
        self.robot_dot_ids = []

        self.demand_points = []
        self.demand_point_dot_ids = []
        self.demand_point_placement_active = False
        self.max_demand_points = 5

        self.candidate_coverage_point_names = set()

        self.build_ui()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def update_candidate_camera_coverage(self) -> None:
        """
        Preview which demand points would be covered by the currently selected
        unspawned camera pose.
        Green = covered by candidate camera.
        Red = not covered by candidate camera.
        """
        self.candidate_coverage_point_names = set()

        if (
            self.active_terrain_info is None
            or self.height_gray is None
            or not self.demand_points
            or not hasattr(self, "selected_image_u")
            or not hasattr(self, "selected_image_v")
        ):
            self.redraw_heightmap_overlays()
            return

        robot_type = self.robot_var.get()
        model_type = "turtlebot" if robot_type == "pi" else robot_type

        candidate_robot = {
            "name": "candidate_camera",
            "model_type": model_type,
            "x": self.spawn_x,
            "y": self.spawn_y,
            "z": self.spawn_z,
            "yaw": self.yaw_dial.yaw,
            "image_u": self.selected_image_u,
            "image_v": self.selected_image_v,
        }

        data = {
            "terrain": {
                "heightmap_path": str(self.active_terrain_info.image_path),
                "size_x": self.active_terrain_info.size_x,
                "size_y": self.active_terrain_info.size_y,
                "size_z": self.active_terrain_info.size_z,
                "pos_x": self.active_terrain_info.pos_x,
                "pos_y": self.active_terrain_info.pos_y,
                "pos_z": self.active_terrain_info.pos_z,
            },
            "robots": [candidate_robot],
            "demand_points": self.demand_points,
        }

        results = evaluate_visibility(
            gray_img=self.height_gray,
            data=data,
            object_height=1.7,
            terrain_margin=0.0,
        )

        self.candidate_coverage_point_names = {
            res.point_name for res in results if res.visible
        }

        self.redraw_heightmap_overlays()

    def update_simulation_run_button_state(self):
        if self.spawned_robots and self.demand_points:
            self.simulation_run_button.config(state="normal")
        else:
            self.simulation_run_button.config(state="disabled")

    def discover_terrains(self) -> dict[str, HeightmapInfo]:
        out = {}
        for d in sorted(self.models_dir.iterdir() if self.models_dir.exists() else [], key=lambda p: p.name):
            m = TERRAIN_RE.match(d.name)
            if d.is_dir() and m and 1 <= int(m.group(1)) <= 10:
                out[d.name] = load_heightmap_info(d)
        return out

    def discover_robots(self) -> dict[str, dict[int, Path]]:
        robots = {"jackal": {}, "pi": {}}
        for d in sorted(self.models_dir.iterdir() if self.models_dir.exists() else [], key=lambda p: p.name):
            if not d.is_dir():
                continue
            jm = JACKAL_RE.match(d.name)
            pm = PI_RE.match(d.name)
            if jm:
                n = int(jm.group(1))
                path = d / "model.sdf"
                if 1 <= n <= 10 and path.exists():
                    robots["jackal"][n] = path
            elif pm:
                n = int(pm.group(1))
                path = d / "model-1_4_.sdf"
                if 1 <= n <= 10 and path.exists():
                    robots["pi"][n] = path
        return robots
    
    def open_video_viewer(self):
        script_path = Path(__file__).resolve().parent / "look_the_videos.py"

        if not script_path.exists():
            messagebox.showerror("Missing script", f"Could not find:\n{script_path}")
            return

        if self.video_viewer_process is not None and self.video_viewer_process.poll() is None:
            messagebox.showinfo("Already running", "Video viewer is already running.")
            return

        try:
            self.video_viewer_process = subprocess.Popen(
                [sys.executable, str(script_path)],
                cwd=str(script_path.parent),
            )
        except Exception as e:
            messagebox.showerror("Launch failed", str(e))
    def open_experiment_runner(self):
        if not self.spawned_robots:
            messagebox.showwarning(
                "No robots",
                "Spawn at least one robot before running simulation.",
            )
            return

        if not self.demand_points:
            messagebox.showwarning(
                "No demand points",
                "Place at least one demand point before running simulation.",
            )
            return

        script_path = Path(__file__).resolve().parent / "experiment_setup.py"

        if not script_path.exists():
            messagebox.showerror("Missing script", f"Could not find:\n{script_path}")
            return

        try:
            context_path = self.export_scene_context()
            if (
                self.experiment_runner_process is not None
                and self.experiment_runner_process.poll() is None
            ):
                messagebox.showinfo("Already running", "Experiment runner is already running.")
                self.simulation_run_button.config(state="disabled")
                return


            self.experiment_runner_process = subprocess.Popen(
                [sys.executable, str(script_path), "--data", str(context_path)],
                cwd=str(script_path.parent),
            )

            self.simulation_run_button.config(state="disabled")

        except Exception as e:
            messagebox.showerror("Simulation launch failed", str(e))
    
    def build_ui(self) -> None:
        main = ttk.Frame(self, padding=10)
        main.grid(sticky="nsew")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        top = ttk.Frame(main)
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(1, weight=1)

        ttk.Label(top, text="Terrain:").grid(row=0, column=0, sticky="w")
        self.terrain_var = tk.StringVar()
        self.terrain_combo = ttk.Combobox(top, textvariable=self.terrain_var, values=list(self.terrains.keys()), state="readonly")
        self.terrain_combo.grid(row=0, column=1, sticky="ew", padx=6)
        self.terrain_combo.bind("<<ComboboxSelected>>", lambda _e: self.load_selected_terrain_preview())
        self.fix_button = ttk.Button(top, text="OK / spawn terrain", command=self.fix_terrain)
        self.fix_button.grid(row=0, column=2, sticky="e")

        self.image_canvas = tk.Canvas(main, width=DISPLAY_MAX_W, height=DISPLAY_MAX_H, bg="#d9d8d8", highlightthickness=1)
        self.image_canvas.grid(row=1, column=0, sticky="nsew", pady=10)
        self.image_canvas.bind("<Button-1>", self.on_heightmap_click)
        main.rowconfigure(1, weight=1)
        main.columnconfigure(0, weight=1)

        bottom = ttk.Frame(main)
        bottom.grid(row=2, column=0, sticky="ew")
        bottom.columnconfigure(1, weight=1)

        ttk.Label(bottom, text="Robot type:").grid(row=0, column=0, sticky="w")
        self.robot_var = tk.StringVar(value="jackal")
        self.robot_combo = ttk.Combobox(bottom, textvariable=self.robot_var, values=["jackal", "pi"], state="disabled", width=12)
        self.robot_combo.grid(row=0, column=1, sticky="w", padx=6)

        self.show_positions_check = ttk.Checkbutton(
            bottom,
            text="Show positions",
            variable=self.show_positions_var,
            command=self.redraw_heightmap_overlays,
        )

        ttk.Label(bottom, text="clearance z +m:").grid(row=0, column=2, sticky="e")
        self.clearance_spin = ttk.Spinbox(bottom, from_=0.0, to=2.0, increment=0.05, textvariable=self.clearance, width=6, state="disabled")
        self.clearance_spin.grid(row=0, column=3, sticky="w", padx=6)

        self.coord_label = ttk.Label(bottom, text="click terrain to choose x/y/z")
        self.coord_label.grid(row=1, column=0, columnspan=4, sticky="w", pady=6)

        self.yaw_dial = YawDial(bottom, command=lambda _yaw: self.update_candidate_camera_coverage())
        self.yaw_dial.grid(row=0, column=4, rowspan=3, padx=10)

        self.spawn_button = ttk.Button(bottom, text="spawn", command=self.spawn_robot, state="disabled")
        self.spawn_button.grid(row=0, column=5, sticky="ew", padx=4)
        self.future_button_1 = ttk.Button(bottom, text="show cameras", command=self.open_video_viewer, state="disabled")
        self.future_button_1.grid(row=1, column=5, sticky="ew", padx=4)
        self.future_button_2 = ttk.Button(bottom, text="camera coverage", command=self.open_camera_coverage, state="disabled")
        self.future_button_2.grid(row=2, column=5, sticky="ew", padx=4)
        self.future_button_3 = ttk.Button(bottom, text="place demand points", command=self.start_demand_point_placement, state="disabled")
        self.future_button_3.grid(row=3, column=5, sticky="ew", padx=4)
        self.simulation_run_button = ttk.Button(
            bottom,
            text="simulation run",
            command=self.open_experiment_runner,
            state="disabled",
        )
        self.simulation_run_button.grid(row=4, column=5, sticky="ew", padx=4)

        self.show_positions_check.grid(row=6, column=0, columnspan=2, sticky="w", pady=(4, 8))

        if self.terrains:
            first = next(iter(self.terrains))
            self.terrain_var.set(first)
            self.load_selected_terrain_preview()
        else:
            messagebox.showwarning("No terrain models", f"No terrain_N_model directories found in {self.models_dir}")

    def load_selected_terrain_preview(self) -> None:

        MIN_DISPLAY_W = 500
        MIN_DISPLAY_H = 500

        name = self.terrain_var.get()
        info = self.terrains.get(name)
        if not info:
            return
        self.selected_terrain = info
        self.height_img = Image.open(info.image_path).convert("RGB")
        self.height_gray = self.height_img.convert("L")
        
        fit_scale = min(
            DISPLAY_MAX_W / self.height_img.width,
            DISPLAY_MAX_H / self.height_img.height,
        )
        
        min_scale = max(
            MIN_DISPLAY_W / self.height_img.width,
            MIN_DISPLAY_H / self.height_img.height,
        )

        scale = max(min_scale, 1.0)

        # very large images may exceed the wrapper preview area. DON'T.
        if self.height_img.width * scale > DISPLAY_MAX_W or self.height_img.height * scale > DISPLAY_MAX_H:
            scale = fit_scale

        self.preview_scale = scale

        preview = self.height_img.resize((int(self.height_img.width * scale), int(self.height_img.height * scale)))
        self.preview_img = ImageTk.PhotoImage(preview)
        canvas_w = preview.width
        canvas_h = preview.height

        self.image_canvas.config(
            width=canvas_w,
            height=canvas_h,
        )

        self.image_canvas.delete("all")
        self.image_canvas.create_image(0, 0, image=self.preview_img, anchor="nw")
        self.image_canvas.config(scrollregion=(0, 0, preview.width, preview.height))
        self.coord_label.config(text=f"{name}: SDF size={info.size_x:g} x {info.size_y:g} x {info.size_z:g} m")

    def start_demand_point_placement(self):
        if self.active_terrain_info is None:
            messagebox.showwarning("No terrain", "Choose and spawn terrain first.")
            return

        count = simpledialog.askinteger(
            title="Demand points",
            prompt="How many demand points do you want to spawn?",
            initialvalue=5,
            minvalue=1,
            maxvalue=100,
            parent=self,
        )

        if count is None:
            return

        self.demand_points.clear()
        self.max_demand_points = count
        self.demand_point_placement_active = True

        self.coord_label.config(
            text=f"Demand point mode: click {self.max_demand_points} points on the map."
        )

    def fix_terrain(self) -> None:
        if not self.selected_terrain:
            return
        name = self.selected_terrain.model_dir.name.replace("_model", "")
        
        ok, msg = self.spawner.spawn_sdf(name, self.selected_terrain.sdf_path, 0.0, 0.0, 0.0, 0.0)
        if not ok:
            messagebox.showerror("Terrain spawn failed", msg)
            return
        
        self.terrain_combo.config(state="disabled")
        self.fix_button.config(state="disabled")
        self.robot_combo.config(state="readonly")
        self.clearance_spin.config(state="normal")
        self.yaw_dial.set_enabled(True)
        self.spawn_button.config(state="normal")

        self.future_button_3.config(state="normal")

        self.active_terrain_info = self.selected_terrain
        
        messagebox.showinfo("Terrain spawned", msg or f"Spawned {name}")

    def redraw_heightmap_overlays(self):
        for dot_id in self.robot_dot_ids:
            self.image_canvas.delete(dot_id)
        self.robot_dot_ids.clear()

        if not self.show_positions_var.get():
            return

        radius = 5

        for robot in self.spawned_robots:
            if "image_u" not in robot or "image_v" not in robot:
                continue

            u = robot.get("canvas_u", robot["image_u"] * self.preview_scale)
            v = robot.get("canvas_v", robot["image_v"] * self.preview_scale)

            model_type = robot.get("model_type", "")

            if model_type == "jackal":
                color = "purple"
            else:
                color = "blue"

            dot_id = self.image_canvas.create_oval(
                u - radius,
                v - radius,
                u + radius,
                v + radius,
                fill=color,
                outline="white",
                width=1,
            )
            self.robot_dot_ids.append(dot_id)
            
        for point in self.demand_points:
            u = point.get("canvas_u", point["image_u"] * self.preview_scale)
            v = point.get("canvas_v", point["image_v"] * self.preview_scale)
            radius = 5

            point_name = point.get("name", "")
            color = "lime green" if point_name in self.candidate_coverage_point_names else "red"

            dot_id = self.image_canvas.create_oval(
                u - radius,
                v - radius,
                u + radius,
                v + radius,
                fill=color,
                outline="white",
                width=1,
            )
            self.robot_dot_ids.append(dot_id)

    def on_heightmap_click(self, event) -> None:
        if not self.selected_terrain or not self.height_gray:
            return
        u = int(event.x / self.preview_scale)
        v = int(event.y / self.preview_scale)
        w, h = self.height_gray.size
        if not (0 <= u < w and 0 <= v < h):
            return
        #demand point placer
        if self.demand_point_placement_active:
            self.add_demand_point(event)
            return

        info = self.selected_terrain

        self.selected_image_u = u
        self.selected_image_v = v
        self.selected_canvas_u = event.x
        self.selected_canvas_v = event.y

        # Pixel -> world. Center of the heightmap is pos_x,pos_y. Canvas y is downward, so Y is flipped.
        self.spawn_x = info.pos_x + ((u / max(w - 1, 1)) - 0.5) * info.size_x
        self.spawn_y = info.pos_y + (0.5 - (v / max(h - 1, 1))) * info.size_y
        intensity = self.height_gray.getpixel((u, v)) / 255.0
        self.spawn_z = info.pos_z + intensity * info.size_z + float(self.clearance.get())

        self.load_selected_terrain_preview()
        self.update_candidate_camera_coverage()
        r = 5
        self.image_canvas.create_oval(event.x - r, event.y - r, event.x + r, event.y + r, fill="yellow", outline="white")
        
        self.coord_label.config(
            text=f"spawn pose: \n        x={self.spawn_x:.3f}, y={self.spawn_y:.3f}, "
                    f"z={self.spawn_z:.3f}, \n        yaw={math.degrees(self.yaw_dial.yaw):.1f}°"
        )

    
    def canvas_click_to_world(self, canvas_x, canvas_y):
        if self.active_terrain_info is None or self.height_gray is None:
            raise RuntimeError("Terrain is not ready.")

        info = self.active_terrain_info

        u = int(canvas_x / self.preview_scale)
        v = int(canvas_y / self.preview_scale)

        w, h = self.height_gray.size

        if not (0 <= u < w and 0 <= v < h):
            raise RuntimeError("Click is outside the heightmap.")

        x = info.pos_x + ((u / max(w - 1, 1)) - 0.5) * info.size_x
        y = info.pos_y + (0.5 - (v / max(h - 1, 1))) * info.size_y

        intensity = self.height_gray.getpixel((u, v)) / 255.0
        z = info.pos_z + intensity * info.size_z

        return x, y, z


    def add_demand_point(self, event):
        if len(self.demand_points) >= self.max_demand_points:
            self.demand_point_placement_active = False
            return

        try:
            x, y, z = self.canvas_click_to_world(event.x, event.y)
        except RuntimeError as e:
            messagebox.showwarning("Invalid point", str(e))
            return

        z += float(self.clearance.get())

        idx = len(self.demand_points) + 1
        name = f"demand_point_{idx}"

        ok = self.spawn_demand_point_entity(name, x, y, z)
        if not ok:
            return

        self.demand_points.append({
            "name": name,
            "x": x,
            "y": y,
            "z": z,
            "image_u": int(event.x / self.preview_scale),
            "image_v": int(event.y / self.preview_scale),
            "canvas_u": event.x,
            "canvas_v": event.y,
        })

        self.redraw_heightmap_overlays()
        self.update_simulation_run_button_state()

        remaining = self.max_demand_points - len(self.demand_points)

        if remaining == 0:
            self.demand_point_placement_active = False
            self.coord_label.config(text="All demand points placed.")
        else:
            self.coord_label.config(text=f"Demand point mode: {remaining} left.")


    def next_robot_target(self) -> Optional[SpawnTarget]:
        robot_type = self.robot_var.get()
        if robot_type == "jackal":
            n = self.next_jackal
            path = self.robot_dirs["jackal"].get(n)
            if not path:
                return None
            return SpawnTarget(f"jackal_sensor_model_{n}", path)
        n = self.next_pi
        path = self.robot_dirs["pi"].get(n)
        if not path:
            return None
        return SpawnTarget(f"pi_custom_{n}", path)

    def spawn_robot(self) -> None:
        target = self.next_robot_target()
        if target is None:
            messagebox.showerror("No model", f"No next model found for {self.robot_var.get()} in {self.models_dir}")
            return
        ok, msg = self.spawner.spawn_sdf(target.name, target.sdf_path, self.spawn_x, self.spawn_y, self.spawn_z, self.yaw_dial.yaw)
        if not ok:
            messagebox.showerror("Robot spawn failed", msg)
            return

        if self.robot_var.get() == "jackal":
            self.next_jackal += 1
        else:
            self.next_pi += 1
        
        self.spawned_robots.append({
            "name": target.name,
            "model_type": self.robot_var.get(),
            "model_path": str(target.sdf_path),
            "x": self.spawn_x,
            "y": self.spawn_y,
            "z": self.spawn_z,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": self.yaw_dial.yaw,
            "image_u": self.selected_image_u,
            "image_v": self.selected_image_v,
            "canvas_u": self.selected_canvas_u,
            "canvas_v": self.selected_canvas_v,
        })

        self.first_robot_spawned = True
        self.future_button_1.config(state="normal")
        self.future_button_2.config(state="normal")
        messagebox.showinfo("Robot spawned", msg or f"Spawned {target.name}")
        self.redraw_heightmap_overlays()
        self.update_simulation_run_button_state()

    def spawn_demand_point_entity(self, name, x, y, z):
        size = 0.35

        sdf_xml = f"""<?xml version="1.0" ?>
    <sdf version="1.6">
      <model name="{name}">
        <static>true</static>
        <link name="link">
          <visual name="visual">
            <geometry>
              <sphere>
                <radius>{size}</radius>
              </sphere>
            </geometry>
            <material>
              <script>
                <name>Gazebo/Red</name>
                <uri>file://media/materials/scripts/gazebo.material</uri>
              </script>
            </material>
          </visual>
          <collision name="collision">
            <geometry>
              <sphere>
                <radius>{size}</radius>
              </sphere>
            </geometry>
          </collision>
        </link>
      </model>
    </sdf>
    """
    
        if not self.spawner.client.wait_for_service(timeout_sec=5.0):
            messagebox.showerror("Spawn failed", "Gazebo /spawn_entity service is not available.")
            return False
        
        request = SpawnEntity.Request()
        request.name = name
        request.xml = sdf_xml
        request.robot_namespace = name
        request.reference_frame = "world"
        request.initial_pose.position.x = float(x)
        request.initial_pose.position.y = float(y)
        request.initial_pose.position.z = float(z) + 0.2

        if not self.spawner.client.wait_for_service(timeout_sec=5.0):
            messagebox.showerror("Spawn failed", "Gazebo /spawn_entity service is not available.")
            return

        future = self.spawner.client.call_async(request)
        rclpy.spin_until_future_complete(self.spawner.node, future, timeout_sec=5.0)

        response = future.result()
        if response is None or not response.success:
            messagebox.showerror("Spawn failed", f"Could not spawn {name}")
        
        return True

    def export_scene_context(self) -> Path:
        if self.active_terrain_info is None:
            raise RuntimeError("No terrain selected yet.")

        data = {
            "terrain": {
                "name": self.active_terrain_info.name,
                "model_dir": str(self.active_terrain_info.model_dir),
                "sdf_path": str(self.active_terrain_info.sdf_path),
                "heightmap_path": str(self.active_terrain_info.image_path),
                "size_x": self.active_terrain_info.size_x,
                "size_y": self.active_terrain_info.size_y,
                "size_z": self.active_terrain_info.size_z,
                "pos_x": self.active_terrain_info.pos_x,
                "pos_y": self.active_terrain_info.pos_y,
                "pos_z": self.active_terrain_info.pos_z,
            },
            "robots": self.spawned_robots,
            "demand_points": self.demand_points,
        }

        out_path = Path(tempfile.gettempdir()) / "spawn_manager_scene_context.json"

        with out_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        return out_path

    def open_camera_coverage(self):
        if not self.spawned_robots:
            messagebox.showwarning(
                "No robots",
                "Spawn at least one robot before opening camera coverage.",
            )
            return

        script_path = Path(__file__).resolve().parent / "visibility_los_viewer.py"

        if not script_path.exists():
            messagebox.showerror("Missing script", f"Could not find:\n{script_path}")
            return

        try:
            context_path = self.export_scene_context()

            subprocess.Popen(
                #[sys.executable, str(script_path), "--scene", str(context_path)],
                [sys.executable, str(script_path), "--data", str(context_path)],
                cwd=str(script_path.parent),
            )
        except Exception as e:
            messagebox.showerror("Coverage launch failed", str(e))


    
    def reserved_3(self) -> None:
        messagebox.showinfo("Reserved", "The model stats shower will be here")

    def on_close(self) -> None:
        self.spawner.shutdown()
        self.destroy()


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    app = SpawnManagerGUI(script_dir / "models")
    app.geometry("715x821")
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())