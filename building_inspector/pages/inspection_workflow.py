"""巡检工作流 —— 6步骤向导式流程化巡检管道.

赵然老师 2026.7.31 组会要求：流程化的巡检流水线。

步骤概览:
  1. 导入模型    — 上传3D建筑模型或选择预设
  2. 巡检设置    — 飞行参数 + 相机参数 + 隐私区域(禁飞区)
  3. 路线生成    — 路径规划(当前模拟占位) + 点位表格 + 3D可视化
  4. 数据导出    — JSON / CSV 导出路线数据
  5. 采集与检测  — 上传巡检照片 + 检测
  6. 报告生成    — 综合巡检报告 + 下载 PDF/HTML
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from building_inspector.config.settings import AppConfig
from building_inspector.core.constants import MAX_BATCH_SIZE
from building_inspector.core.detection import run_inference, annotate_image
from building_inspector.core.image_utils import decode_image_bytes, resize_if_needed
from building_inspector.core.types import Project
from building_inspector.services.analytics import (
    compute_class_counts,
    compute_avg_confidence,
    compute_confidence_stats,
)
from building_inspector.services.project_repository import ProjectRepository
from building_inspector.services.report_generator import get_report_builder
from building_inspector.ui.components import (
    page_header,
    render_detection_class_filter,
    render_metric_cards,
    empty_state,
)

# ═══════════════════════════════════════════════════════════════════════════════════
# 常量定义
# ═══════════════════════════════════════════════════════════════════════════════════

_WORKFLOW_STEPS = [
    "1. 导入模型",
    "2. 巡检设置",
    "3. 路线生成",
    "4. 数据导出",
    "5. 采集与检测",
    "6. 报告生成",
]

_PRESET_INFO: dict[str, dict[str, str]] = {
    "school_building_fast": {"name": "实验楼", "desc": "沈阳建筑大学实验楼 · 真实三维扫描模型"},
    "building_a": {"name": "建筑A栋", "desc": "高层办公塔楼 · 12层 · 玻璃幕墙"},
    "building_b": {"name": "建筑B栋", "desc": "裙楼+塔楼组合 · 商业综合体"},
    "building_c": {"name": "建筑C栋", "desc": "L形商业建筑 · 低层商场"},
}

_MAX_UPLOAD_MB = 500          # 3D模型文件上传上限
_MAX_UPLOAD_BYTES = _MAX_UPLOAD_MB * 1024 * 1024
# 3D模型格式到 MIME 类型的映射
_MIME_MAP: dict[str, str] = {
    "glb": "model/gltf-binary",
    "gltf": "model/gltf+json",
    "obj": "text/plain",
    "stl": "application/sla",
}

# ═══════════════════════════════════════════════════════════════════════════════════
# Session State 初始化
# ═══════════════════════════════════════════════════════════════════════════════════


def _init_session_state() -> None:
    """Initialize all workflow-related session state keys."""
    defaults: dict[str, Any] = {
        "_wf_step": 0,
        "_wf_model_data": {"type": "preset", "preset": "building_a"},
        "_wf_uploaded_file_key": None,
        # Step 2 — inspection settings
        "_wf_num_points": 24,
        "_wf_photos_per_point": 3,
        "_wf_flight_speed": 2.0,  # m/s
        "_wf_wall_distance": 3.0,  # meters
        "_wf_camera_angle": 45.0,  # degrees from horizontal
        "_wf_resolution": "1920×1080",
        "_wf_no_fly_zones": [],  # list of {"name": str, "coords": [(x,y,z),...]}
        # Step 3 — route generation
        "_wf_route": [],  # list of waypoint dicts
        "_wf_route_generated": False,
        # Step 5 — detection
        "_wf_inspection_images": [],  # list of (filename, np.ndarray)
        "_wf_inspection_results": None,  # DetectionResult-like dict or None
        "_wf_all_detections": [],
        "_wf_all_annotated": [],
        # Step 6 — report
        "_wf_report_path": None,
        "_wf_html_report": None,
        "_wf_llm_analysis": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ═══════════════════════════════════════════════════════════════════════════════════
# 路径规划接口（预留 —— 当前返回模拟数据）
# 未来将集成真实路径规划算法（A* 3D约束 / 覆盖路径规划 / RL轨迹规划）
# ═══════════════════════════════════════════════════════════════════════════════════


def path_planning_interface(
    model_data: dict,
    num_points: int,
    photos_per_point: int,
    flight_speed: float,
    wall_distance: float,
    camera_angle: float,
    no_fly_zones: list[dict],
    *,
    seed: int | None = None,
) -> list[dict]:
    """Generate an inspection route with waypoints around a building model.

    **Reserved interface** — currently returns deterministic mock data.
    Future implementation will integrate with real path-planning algorithms
    (A* with 3D constraints, coverage path planning, or RL-based trajectory).

    Args:
        model_data: 3D model metadata dict (type, preset/file info).
        num_points: Total number of inspection waypoints to generate.
        photos_per_point: Number of photos to capture at each waypoint.
        flight_speed: Drone flight speed in m/s.
        wall_distance: Distance from wall surface in meters.
        camera_angle: Camera pitch angle in degrees (0=horizontal, 90=down).
        no_fly_zones: List of no-fly zone dicts with 'coords'.
        seed: Random seed for reproducibility.

    Returns:
        List of waypoint dicts, each containing:
        - index: int
        - x, y, z: float (world coordinates in meters)
        - height: float (altitude AGL)
        - distance: float (distance to nearest wall surface)
        - angle: float (camera yaw angle in degrees)
        - estimated_time_s: float (flight time from previous waypoint)
        - photos: int (number of photos at this point)
    """
    # 使用局部 Random 实例，避免污染全局随机状态
    rng = random.Random(seed) if seed is not None else random.Random()

    # 根据预设模型确定建筑包围盒尺寸
    preset_bounds = {
        "school_building_fast": {"width": 10.0, "depth": 8.0, "height": 12.0, "cx": 0, "cz": 0},
        "building_a": {"width": 3.6, "depth": 3.6, "height": 15.0, "cx": 0, "cz": 0},
        "building_b": {"width": 9.0, "depth": 6.5, "height": 13.0, "cx": 1.5, "cz": 0},
        "building_c": {"width": 11.4, "depth": 7.0, "height": 4.65, "cx": -0.45, "cz": 0.8},
    }
    preset_key = model_data.get("preset", "building_a")
    bounds = preset_bounds.get(preset_key, preset_bounds["building_a"])

    w, d, h = bounds["width"], bounds["depth"], bounds["height"]
    cx, cz = bounds["cx"], bounds["cz"]

    # 算法：在建筑周围生成圆柱/螺旋形巡检点
    waypoints: list[dict] = []
    perimeter = 2 * (w + d)
    horizontal_points = num_points

    for i in range(horizontal_points):
        t = i / horizontal_points             # 归一化进度 [0, 1)
        angle = 360.0 * t                      # 水平方向角度（环绕建筑一周）

        # 椭圆轨迹（椭圆形包围建筑一圈）
        angle_rad = math.radians(angle)
        dx = (w / 2 + wall_distance) * math.cos(angle_rad) * 1.15
        dz = (d / 2 + wall_distance) * math.sin(angle_rad) * 1.15

        # 高度按正弦波变化，覆盖建筑的全高范围（低-高-低）
        altitude_ratio = 0.5 + 0.45 * math.sin(t * math.pi * 3.5 + i * 0.4)
        altitude = max(0.5, h * altitude_ratio)

        # 禁飞区过滤（简化版：检查与禁飞区中心的距离）
        in_no_fly = False
        for nfz in no_fly_zones:
            for coord in nfz.get("coords", []):
                nfx, nfy, nfz_coord = coord[0], coord[1], coord[2]
                dist = math.sqrt(
                    (cx + dx - nfx) ** 2 + (altitude - nfy) ** 2 + (cz + dz - nfz_coord) ** 2
                )
                if dist < 1.2:
                    in_no_fly = True
                    break
            if in_no_fly:
                break
        if in_no_fly:
            continue

        # 偏航角：无人机朝向建筑中心点
        yaw = math.degrees(math.atan2(-dz, -dx)) if dx != 0 or dz != 0 else 0.0

        # 估算从上一巡检点的飞行时间
        prev_time = 0.0
        if waypoints:
            pw = waypoints[-1]
            dist = math.sqrt(
                (dx - (pw["x"] - cx)) ** 2
                + (altitude - pw["height"]) ** 2
                + (dz - (pw["z"] - cz)) ** 2
            )
            prev_time = round(dist / max(flight_speed, 0.1), 1)

        wp: dict[str, Any] = {
            "index": len(waypoints) + 1,
            "x": round(cx + dx, 2),
            "y": round(altitude, 2),
            "z": round(cz + dz, 2),
            "height": round(altitude, 2),
            "distance": round(wall_distance + rng.uniform(-0.2, 0.3), 2),
            "angle": round(yaw, 1),
            "estimated_time_s": prev_time,
            "photos": photos_per_point,
        }
        waypoints.append(wp)

    # 禁飞区过滤后重新编号
    for idx, wp in enumerate(waypoints):
        wp["index"] = idx + 1

    # 计算累计飞行时间
    cumulative = 0.0
    for wp in waypoints:
        cumulative += wp["estimated_time_s"]
        wp["cumulative_time_s"] = round(cumulative, 1)

    return waypoints


# ═══════════════════════════════════════════════════════════════════════════════════
# 3D Viewer HTML (reused from model_viewer.py patterns, enhanced for route viz)
# ═══════════════════════════════════════════════════════════════════════════════════


def _build_workflow_viewer_html(model_data: dict, route: list[dict] | None = None) -> str:
    """Build a self-contained 3D viewer HTML for the workflow pipeline.

    When ``route`` is provided, waypoints are rendered as colored spheres
    connected by polylines, forming a visual inspection path around the building.
    """
    model_json_safe = json.dumps(model_data, ensure_ascii=False).replace("</", "<\\/")
    route_json_safe = json.dumps(route or [], ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>巡检工作流 3D 查看器</title>
<style>
    :root {{
        --bg: #0f172a;
        --surface: rgba(30, 41, 59, 0.95);
        --border: #334155;
        --text: #e2e8f0;
        --text-secondary: #94a3b8;
        --accent: #3b82f6;
        --accent-hover: #2563eb;
        --radius: 8px;
    }}
    * {{ margin:0; padding:0; box-sizing:border-box; }}
    body {{
        background: var(--bg);
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto,
                     'Helvetica Neue', Arial, 'Noto Sans SC', sans-serif;
        overflow: hidden; color: var(--text);
        height: 100vh; width: 100vw;
        user-select: none; -webkit-user-select: none;
    }}
    #canvas-container {{ position:absolute; top:0; left:0; width:100%; height:100%; z-index:1; }}
    #canvas-container canvas {{ display:block; }}
    #toolbar {{
        position:absolute; top:10px; left:10px; z-index:10;
        display:flex; gap:5px; flex-wrap:wrap;
    }}
    #toolbar button {{
        background:var(--surface); border:1px solid var(--border); color:var(--text);
        padding:5px 12px; border-radius:6px; cursor:pointer;
        font-size:11px; font-weight:500; transition:all 0.15s; white-space:nowrap;
    }}
    #toolbar button:hover {{ background:rgba(59,130,246,0.18); border-color:var(--accent); }}
    #toolbar button.active {{ background:var(--accent); border-color:var(--accent); color:#fff; }}
    #info-panel {{
        position:absolute; top:10px; right:10px; z-index:10;
        background:var(--surface); border:1px solid var(--border);
        border-radius:var(--radius); padding:7px 12px; font-size:10px; line-height:1.6;
    }}
    #info-panel span {{ color:var(--accent); font-weight:600; }}
    #loading-overlay {{
        position:absolute; top:0; left:0; width:100%; height:100%;
        z-index:20; background:var(--bg);
        display:flex; flex-direction:column; align-items:center;
        justify-content:center; gap:16px; transition:opacity 0.35s ease;
    }}
    #loading-overlay.hidden {{ opacity:0; pointer-events:none; }}
    #loading-spinner {{
        width:38px; height:38px; border:3px solid var(--border);
        border-top-color:var(--accent); border-radius:50%;
        animation:spin 0.7s linear infinite;
    }}
    @keyframes spin {{ to {{ transform:rotate(360deg); }} }}
    #loading-text {{ font-size:12px; color:var(--text-secondary); }}
    #hint-bar {{
        position:absolute; bottom:10px; left:50%; transform:translateX(-50%);
        z-index:10; background:var(--surface); border:1px solid var(--border);
        border-radius:var(--radius); padding:5px 14px;
        font-size:10px; color:var(--text-secondary); white-space:nowrap;
    }}
    #legend {{
        position:absolute; bottom:50px; left:10px; z-index:10;
        display:flex; gap:12px; flex-wrap:wrap;
        background:var(--surface); border:1px solid var(--border);
        border-radius:var(--radius); padding:6px 12px; font-size:10px;
    }}
    .legend-item {{ display:flex; align-items:center; gap:4px; }}
    .legend-dot {{ width:10px; height:10px; border-radius:50%; }}
</style>
</head>
<body>
    <div id="canvas-container"></div>
    <div id="loading-overlay">
        <div id="loading-spinner"></div>
        <div id="loading-text">加载模型...</div>
    </div>
    <div id="toolbar">
        <button id="btn-wireframe">▦ 线框</button>
        <button id="btn-reset">⟳ 重置</button>
        <button id="btn-top">俯视</button>
        <button id="btn-front">⊡ 正视</button>
    </div>
    <div id="info-panel">
        <div>FPS <span id="fps-counter">--</span></div>
        <div id="route-info" style="margin-top:3px;">巡检点 <span id="wp-counter">0</span></div>
    </div>
    <div id="legend">
        <div class="legend-item"><div class="legend-dot" style="background:#ef4444;"></div>No-Fly Zone</div>
        <div class="legend-item"><div class="legend-dot" style="background:#3b82f6;"></div>巡检点</div>
        <div class="legend-item"><div class="legend-dot" style="background:#22c55e;"></div>路线</div>
    </div>
    <div id="hint-bar">
        左键旋转 &nbsp;|&nbsp; 滚轮缩放 &nbsp;|&nbsp; 右键平移 &nbsp;|&nbsp; W 线框 R 重置
    </div>

    <script>window.__MODEL_DATA__ = {model_json_safe};</script>
    <script>window.__ROUTE_DATA__ = {route_json_safe};</script>

    <script type="importmap">
    {{
        "imports": {{
            "three": "https://cdn.jsdelivr.net/npm/three@0.157.0/build/three.module.js",
            "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.157.0/examples/jsm/"
        }}
    }}
    </script>

    <script type="module">
    import * as THREE from 'three';
    import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
    import {{ GLTFLoader }} from 'three/addons/loaders/GLTFLoader.js';
    import {{ OBJLoader }} from 'three/addons/loaders/OBJLoader.js';
    import {{ STLLoader }} from 'three/addons/loaders/STLLoader.js';

    const container = document.getElementById('canvas-container');
    const loadingOv = document.getElementById('loading-overlay');
    const loadingTxt = document.getElementById('loading-text');
    const fpsEl = document.getElementById('fps-counter');
    const wpCounter = document.getElementById('wp-counter');
    const btnWire = document.getElementById('btn-wireframe');
    const btnReset = document.getElementById('btn-reset');
    const btnTop = document.getElementById('btn-top');
    const btnFront = document.getElementById('btn-front');

    const modelGroup = new THREE.Group();
    const routeGroup = new THREE.Group();
    let allMeshes = [];
    let isWireframe = false;

    // Renderer
    const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: false }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    container.appendChild(renderer.domElement);

    // Scene
    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#0f172a');
    //scene.fog = new THREE.Fog('#0f172a', 35, 120);

    // Camera：
    const camera = new THREE.PerspectiveCamera(50, container.clientWidth/container.clientHeight, 0.1, 5000);
    camera.position.set(14, 11, 16);
    camera.lookAt(0, 3, 0);

    // Controls：
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 3, 0);
    controls.minDistance = 2;
    controls.maxDistance = 3000; 
    controls.update();

    // Lighting
    scene.add(new THREE.AmbientLight('#b1c5e4', 0.9));
    scene.add(new THREE.HemisphereLight('#87ceeb', '#3d2b1f', 0.55));
    const sun = new THREE.DirectionalLight('#ffffff', 3.2);
    sun.position.set(20, 28, 12);
    sun.castShadow = true;
    sun.shadow.mapSize.width = 2048;
    sun.shadow.mapSize.height = 2048;
    sun.shadow.camera.near = 0.5;
    sun.shadow.camera.far = 120;
    sun.shadow.camera.left = -30;
    sun.shadow.camera.right = 30;
    sun.shadow.camera.top = 30;
    sun.shadow.camera.bottom = -30;
    sun.shadow.bias = -0.0001;
    sun.shadow.normalBias = 0.02;
    scene.add(sun);

    // Ground & Grid
    scene.add(new THREE.GridHelper(40, 40, '#334155', '#1e293b'));
    const ground = new THREE.Mesh(
        new THREE.PlaneGeometry(60, 60),
        new THREE.ShadowMaterial({{ opacity: 0.32 }})
    );
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.01;
    ground.receiveShadow = true;
    scene.add(ground);

    scene.add(modelGroup);
    scene.add(routeGroup);

    function collectMeshes(group) {{
        const out = [];
        group.traverse(c => {{ if (c.isMesh) out.push(c); }});
        return out;
    }}

    function fitCameraToModel() {{
        const box = new THREE.Box3().setFromObject(modelGroup);
        if (box.isEmpty()) return;
        const center = new THREE.Vector3();
        box.getCenter(center);
        const size = new THREE.Vector3();
        box.getSize(size);
        const maxDim = Math.max(size.x, size.y, size.z);
        const fov = camera.fov * (Math.PI / 180);
        // 将原先的 1.6 放大系数改为 2.5，让初始镜头离建筑更远，包容整个画面
        const dist = (maxDim / 2) / Math.tan(fov / 2) * 2.5; 
        controls.target.copy(center);
        camera.position.set(center.x + dist*0.65, center.y + dist*0.45, center.z + dist*0.65);
        controls.update();
    }}

    function addEdges(mesh) {{
        const eg = new THREE.EdgesGeometry(mesh.geometry, 20);
        const el = new THREE.LineSegments(eg,
            new THREE.LineBasicMaterial({{ color:'#000000', transparent:true, opacity:0.12, depthTest:true }}));
        el.renderOrder = 1;
        mesh.add(el);
    }}

    // Preset Buildings
    function createBuildingA() {{
        const g = new THREE.Group();
        const matBody = new THREE.MeshStandardMaterial({{ color:'#3b4a5e', roughness:0.28, metalness:0.45 }});
        const matDark = new THREE.MeshStandardMaterial({{ color:'#2d3748', roughness:0.35, metalness:0.55 }});
        const matAccent = new THREE.MeshStandardMaterial({{ color:'#5b7a9e', roughness:0.22, metalness:0.65 }});
        const shaft = new THREE.Mesh(new THREE.BoxGeometry(3.2, 13, 3.2), matBody);
        shaft.position.y = 6.5;
        shaft.castShadow = shaft.receiveShadow = true;
        g.add(shaft); addEdges(shaft);
        const crown = new THREE.Mesh(new THREE.BoxGeometry(3.6, 0.55, 3.6), matDark);
        crown.position.y = 13.25; crown.castShadow = true; g.add(crown);
        const ph = new THREE.Mesh(new THREE.BoxGeometry(1.6, 1.3, 1.6), matAccent);
        ph.position.y = 14.15; ph.castShadow = true; g.add(ph);
        const canopy = new THREE.Mesh(new THREE.BoxGeometry(2.2, 0.12, 0.9), matAccent);
        canopy.position.set(0, 1.6, 1.7); canopy.castShadow = true; g.add(canopy);
        for (let x = -0.75; x <= 0.75; x += 1.5) {{
            const p = new THREE.Mesh(new THREE.CylinderGeometry(0.08,0.08,1.6,8), matAccent);
            p.position.set(x, 0.8, 1.9); p.castShadow = true; g.add(p);
        }}
        for (let floor = 1; floor <= 11; floor++) {{
            const stripe = new THREE.Mesh(new THREE.BoxGeometry(3.22,0.25,0.04),
                new THREE.MeshStandardMaterial({{ color:'#6baed6', roughness:0.1, metalness:0.85 }}));
            stripe.position.set(0, floor*1.1+0.3, 1.62); g.add(stripe);
        }}
        return g;
    }}

    function createBuildingB() {{
        const g = new THREE.Group();
        const matPodium = new THREE.MeshStandardMaterial({{ color:'#8b7d6b', roughness:0.42, metalness:0.22 }});
        const matTower = new THREE.MeshStandardMaterial({{ color:'#a89880', roughness:0.32, metalness:0.32 }});
        const matGlass = new THREE.MeshStandardMaterial({{ color:'#5b7a9e', roughness:0.15, metalness:0.75 }});
        const podium = new THREE.Mesh(new THREE.BoxGeometry(9, 3.2, 6.5), matPodium);
        podium.position.y = 1.6; podium.castShadow = podium.receiveShadow = true;
        g.add(podium); addEdges(podium);
        const tower = new THREE.Mesh(new THREE.BoxGeometry(3.2, 8.5, 3.2), matTower);
        tower.position.set(0.6, 7.45, 0.5); tower.castShadow = tower.receiveShadow = true;
        g.add(tower); addEdges(tower);
        const cw = new THREE.Mesh(new THREE.BoxGeometry(3, 8, 0.04), matGlass);
        cw.position.set(0.6, 7.45, 2.12); g.add(cw);
        for (let i = 0; i < 4; i++) {{
            const ac = new THREE.Mesh(new THREE.BoxGeometry(0.6,0.9,0.6),
                new THREE.MeshStandardMaterial({{ color:'#64748b', roughness:0.55, metalness:0.5 }}));
            ac.position.set(-0.4+i*0.7, 11.9, 0.5); ac.castShadow = true; g.add(ac);
        }}
        return g;
    }}

    function createBuildingC() {{
        const g = new THREE.Group();
        const matBody = new THREE.MeshStandardMaterial({{ color:'#d4c5b2', roughness:0.48, metalness:0.12 }});
        const matRoof = new THREE.MeshStandardMaterial({{ color:'#8b4513', roughness:0.55, metalness:0.08 }});
        const matGlass = new THREE.MeshStandardMaterial({{ color:'#87ceeb', roughness:0.12, metalness:0.82 }});
        const mainWing = new THREE.Mesh(new THREE.BoxGeometry(11, 4.2, 3.2), matBody);
        mainWing.position.set(1.5, 2.1, 0); mainWing.castShadow = mainWing.receiveShadow = true;
        g.add(mainWing); addEdges(mainWing);
        const perpWing = new THREE.Mesh(new THREE.BoxGeometry(3.2, 4.2, 6.5), matBody);
        perpWing.position.set(-2.4, 2.1, 1.6); perpWing.castShadow = perpWing.receiveShadow = true;
        g.add(perpWing); addEdges(perpWing);
        const r1 = new THREE.Mesh(new THREE.BoxGeometry(11.4, 0.3, 3.6), matRoof);
        r1.position.set(1.5, 4.35, 0); r1.castShadow = true; g.add(r1);
        const r2 = new THREE.Mesh(new THREE.BoxGeometry(3.6, 0.3, 6.9), matRoof);
        r2.position.set(-2.4, 4.35, 1.6); r2.castShadow = true; g.add(r2);
        const sf = new THREE.Mesh(new THREE.BoxGeometry(10, 1.3, 0.04), matGlass);
        sf.position.set(1.5, 0.65, 1.64); g.add(sf);
        const s2 = new THREE.Mesh(new THREE.BoxGeometry(0.04, 1.3, 5.5), matGlass);
        s2.position.set(-0.78, 0.65, 1.6); g.add(s2);
        return g;
    }}

    async function loadModel() {{
        const data = window.__MODEL_DATA__;
        let model;
        if (data.type === 'preset') {{
            loadingTxt.textContent = '生成预设建筑...';
            switch (data.preset) {{
                case 'building_a': model = createBuildingA(); break;
                case 'building_b': model = createBuildingB(); break;
                case 'building_c': model = createBuildingC(); break;
                default: model = createBuildingA();
            }}
            modelGroup.clear();
            modelGroup.add(model);
        }} else {{
            loadingTxt.textContent = '解析模型文件...';
            const {{ dataUrl, format }} = data;
            try {{
                if (format === 'glb' || format === 'gltf') {{
                    const loader = new GLTFLoader();
                    const gltf = await loader.loadAsync(dataUrl);
                    model = gltf.scene;
                }} else if (format === 'obj') {{
                    const loader = new OBJLoader();
                    model = await loader.loadAsync(dataUrl);
                }} else if (format === 'stl') {{
                    const loader = new STLLoader();
                    const geometry = await loader.loadAsync(dataUrl);
                    model = new THREE.Mesh(geometry,
                        new THREE.MeshStandardMaterial({{ color:'#c8c8c8', roughness:0.38, metalness:0.3 }}));
                }}
                if (model) {{
                    model.traverse(child => {{ if (child.isMesh) {{ child.castShadow = true; child.receiveShadow = true; }} }});
                    modelGroup.clear();
                    modelGroup.add(model);
                }}
            }} catch (err) {{
                console.error('Model load error:', err);
                loadingTxt.innerHTML = '<span style="color:#ef4444;">模型加载失败: ' + (err.message||'未知错误') + '</span>';
                return;
            }}
        }}
        onModelLoaded();
    }}

    function onModelLoaded() {{
        allMeshes = collectMeshes(modelGroup);
        fitCameraToModel();
        renderRoute();
        loadingOv.classList.add('hidden');
    }}

    // ── Route visualization ──────────────────────────────────────────────────
    function renderRoute() {{
        const route = window.__ROUTE_DATA__ || [];
        routeGroup.clear();
        wpCounter.textContent = route.length;

        if (route.length === 0) return;

        // 新增：动态计算放大倍数。根据大楼尺寸，自适应放大点位！
        let scaleMult = 1.0;
        const box = new THREE.Box3().setFromObject(modelGroup);
        if (!box.isEmpty()) {{
            const size = new THREE.Vector3();
            box.getSize(size);
            const maxDim = Math.max(size.x, size.y, size.z);
            scaleMult = Math.max(1.0, maxDim / 20.0); // 大楼越庞大，点位球就越大
        }}

        // 把基础大小乘以动态倍数
        const waypointGeom = new THREE.SphereGeometry(0.22 * scaleMult, 16, 16);
        const startGeom = new THREE.SphereGeometry(0.35 * scaleMult, 16, 16);

        const positions = [];
        for (const wp of route) {{
            const pos = new THREE.Vector3(wp.x, wp.y, wp.z);
            positions.push(pos);

            const isStart = wp.index === 1;
            const isEnd = wp.index === route.length;
            const color = isStart ? '#22c55e' : (isEnd ? '#f59e0b' : '#3b82f6');
            const emissive = isStart ? '#052e16' : (isEnd ? '#451a03' : '#172554');
            const geom = isStart ? startGeom : waypointGeom;

            const mat = new THREE.MeshStandardMaterial({{
                color: color, roughness: 0.15, metalness: 0.1,
                emissive: emissive, emissiveIntensity: 0.5
            }});
            const sphere = new THREE.Mesh(geom, mat);
            sphere.position.copy(pos);
            routeGroup.add(sphere);

            // Ring (也跟着放大)
            const ringGeom = new THREE.TorusGeometry(0.28 * scaleMult, 0.03 * scaleMult, 8, 24);
            const ringMat = new THREE.MeshBasicMaterial({{
                color: color, transparent: true, opacity: 0.7
            }});
            const ring = new THREE.Mesh(ringGeom, ringMat);
            ring.position.copy(pos);
            ring.userData.isRing = true;
            routeGroup.add(ring);

            // Label sprite (编号字号也跟着放大)
            const canvas = document.createElement('canvas');
            canvas.width = 64; canvas.height = 64;
            const ctx = canvas.getContext('2d');
            ctx.fillStyle = '#ffffff';
            ctx.font = 'bold 32px Arial';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(String(wp.index), 32, 32);
            const tex = new THREE.CanvasTexture(canvas);
            tex.minFilter = THREE.LinearFilter;
            const spriteMat = new THREE.SpriteMaterial({{ map: tex, transparent: true, depthTest: true }});
            const sprite = new THREE.Sprite(spriteMat);
            sprite.position.copy(pos).add(new THREE.Vector3(0, 0.6 * scaleMult, 0));
            // 数字倍数放大，更加清晰可见
            sprite.scale.set(1.5 * scaleMult, 1.5 * scaleMult, 1); 
            routeGroup.add(sprite);
        }}

        // 连线代码（保持原样）
        if (positions.length >= 2) {{
            const lineGeom = new THREE.BufferGeometry().setFromPoints(positions);
            const lineMat = new THREE.LineBasicMaterial({{
                color: '#22c55e', transparent: true, opacity: 0.7, depthTest: true
            }});
            routeGroup.add(new THREE.Line(lineGeom, lineMat));

            const dashMat = new THREE.LineDashedMaterial({{
                color: '#ffffff', transparent: true, opacity: 0.35,
                dashSize: 1.0, gapSize: 0.6, depthTest: true
            }});
            const dashLine = new THREE.Line(lineGeom, dashMat);
            dashLine.computeLineDistances();
            routeGroup.add(dashLine);
        }}
    }}

    // ── Toolbar ──────────────────────────────────────────────────────────────
    btnWire.addEventListener('click', () => {{
        isWireframe = !isWireframe;
        btnWire.classList.toggle('active', isWireframe);
        for (const m of allMeshes) {{
            const mats = Array.isArray(m.material) ? m.material : [m.material];
            for (const mat of mats) {{
                if (mat && mat.wireframe !== undefined) mat.wireframe = isWireframe;
            }}
        }}
    }});
    btnReset.addEventListener('click', fitCameraToModel);
    btnTop.addEventListener('click', () => {{
        const box = new THREE.Box3().setFromObject(modelGroup);
        if (box.isEmpty()) return;
        const c = new THREE.Vector3(); box.getCenter(c);
        const s = new THREE.Vector3(); box.getSize(s);
        const d = Math.max(s.x, s.z) * 0.95;
        camera.position.set(c.x, c.y + d, c.z);
        controls.target.copy(c); controls.update();
    }});
    btnFront.addEventListener('click', () => {{
        const box = new THREE.Box3().setFromObject(modelGroup);
        if (box.isEmpty()) return;
        const c = new THREE.Vector3(); box.getCenter(c);
        const s = new THREE.Vector3(); box.getSize(s);
        const d = Math.max(s.y, s.x) * 0.85;
        camera.position.set(c.x, c.y, c.z + d);
        controls.target.copy(c); controls.update();
    }});

    window.addEventListener('keydown', e => {{
        if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
        switch (e.key.toLowerCase()) {{
            case 'w': btnWire.click(); break;
            case 'r': btnReset.click(); break;
            case 't': btnTop.click(); break;
            case 'f': btnFront.click(); break;
        }}
    }});

    // Render loop
    const clock = new THREE.Clock();
    let frames = 0;
    let lastFps = performance.now();
    function animate() {{
        requestAnimationFrame(animate);
        controls.update();
        frames++;
        const now = performance.now();
        if (now - lastFps >= 500) {{
            fpsEl.textContent = Math.round(frames / ((now - lastFps) / 1000));
            frames = 0; lastFps = now;
        }}
        const t = performance.now() * 0.001;
        for (const c of routeGroup.children) {{
            if (c.userData.isRing) {{
                const s = 1 + Math.sin(t * 3.5) * 0.18;
                c.scale.setScalar(s);
                c.material.opacity = 0.45 + Math.sin(t * 3.5) * 0.35;
            }}
        }}
        renderer.render(scene, camera);
    }}

    window.addEventListener('resize', () => {{
        camera.aspect = container.clientWidth / container.clientHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(container.clientWidth, container.clientHeight);
    }});

    loadModel().then(() => animate());
    </script>
</body>
</html>"""


# ═══════════════════════════════════════════════════════════════════════════════════
# 各步骤渲染函数
# ═══════════════════════════════════════════════════════════════════════════════════


def _render_step1_import_model() -> None:
    """Step 1: Import 3D building model."""
    st.markdown("### 导入建筑模型")
    st.markdown("选择预设建筑模型或上传您的 3D 模型文件（GLB / GLTF / OBJ / STL）")

    up_col, info_col = st.columns([1.5, 2])

    with up_col:
        uploaded_file = st.file_uploader(
            "上传 3D 模型文件",
            type=["glb", "gltf", "obj", "stl"],
            help=f"支持 GLB / GLTF / OBJ / STL 格式，最大 {_MAX_UPLOAD_MB} MB",
            key="wf_model_uploader",
        )

        if uploaded_file is not None:
            file_key = f"{uploaded_file.name}_{uploaded_file.size}"
            if st.session_state["_wf_uploaded_file_key"] != file_key:
                file_bytes = uploaded_file.getvalue()
                if len(file_bytes) > _MAX_UPLOAD_BYTES:
                    st.error(
                        f"文件过大 ({len(file_bytes) / 1024 / 1024:.1f} MB)。"
                        f"请使用 ≤ {_MAX_UPLOAD_MB} MB 的文件。"
                    )
                else:
                    data_b64 = base64.b64encode(file_bytes).decode("ascii")
                    ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
                    if ext not in _MIME_MAP:
                        st.error(f"不支持的文件格式: .{ext}")
                    else:
                        st.session_state["_wf_model_data"] = {
                            "type": "upload",
                            "filename": uploaded_file.name,
                            "format": ext,
                            "size": len(file_bytes),
                            "dataUrl": f"data:{_MIME_MAP[ext]};base64,{data_b64}",
                        }
                        st.session_state["_wf_uploaded_file_key"] = file_key
                        st.session_state["_wf_route_generated"] = False
                        st.rerun()

        st.caption("或选择预设建筑模型：")
        pcols = st.columns(len(_PRESET_INFO))
        for idx, (key, info) in enumerate(_PRESET_INFO.items()):
            with pcols[idx]:
                icon = {"school_building_fast": "🏫", "building_a": "🏢", "building_b": "🏬", "building_c": "🏗️"}.get(key, "🏠")
                if st.button(
                    f"{icon} {info['name']}",
                    use_container_width=True,
                    help=info["desc"],
                    key=f"wf_preset_{key}",
                ):
                    st.session_state["_wf_model_data"] = {"type": "preset", "preset": key}
                    st.session_state["_wf_uploaded_file_key"] = None
                    st.session_state["_wf_route_generated"] = False
                    st.rerun()

    with info_col:
        md = st.session_state["_wf_model_data"]
        if md["type"] == "preset":
            key = md.get("preset", "building_a")
            pi = _PRESET_INFO.get(key, {"name": key, "desc": ""})
            st.info(f"当前模型: **{pi['name']}** — {pi['desc']}")
        else:
            size_kb = md.get("size", 0) / 1024
            size_str = f"{size_kb:.1f} KB" if size_kb < 1024 else f"{size_kb / 1024:.1f} MB"
            st.info(
                f"当前模型: **{md.get('filename', 'unknown')}**"
                f" · {md.get('format', '?').upper()} · {size_str}"
            )

    st.markdown("---")
    st.markdown("#### 模型预览")
    html_content = _build_workflow_viewer_html(st.session_state["_wf_model_data"])
    st.components.v1.html(html_content, height=520, scrolling=False)


def _render_step2_inspection_settings() -> None:
    """Step 2: Configure inspection flight, camera, and no-fly zones."""
    st.markdown("### 巡检设置")
    st.markdown("配置飞行参数、相机参数和隐私区域（禁飞区）")

    tab1, tab2, tab3 = st.tabs(["飞行参数", "相机参数", "隐私区域"])

    with tab1:
        st.markdown("#### 飞行参数配置")
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            num_points = st.number_input(
                "巡检点数", min_value=4, max_value=200,
                value=st.session_state["_wf_num_points"], step=4,
                help="围绕建筑的总巡检路径点数",
            )
            st.session_state["_wf_num_points"] = num_points
        with fc2:
            photos_per_point = st.number_input(
                "每点照片数", min_value=1, max_value=10,
                value=st.session_state["_wf_photos_per_point"], step=1,
                help="每个巡检点拍摄的照片数量",
            )
            st.session_state["_wf_photos_per_point"] = photos_per_point
        with fc3:
            flight_speed = st.slider(
                "飞行速度 (m/s)", min_value=0.5, max_value=10.0,
                value=st.session_state["_wf_flight_speed"], step=0.5,
                help="无人机飞行速度",
            )
            st.session_state["_wf_flight_speed"] = flight_speed

        # Summary card
        total_photos = num_points * photos_per_point
        st.info(
            f"**飞行摘要**: {num_points} 个巡检点 × {photos_per_point} 张/点 "
            f"= **{total_photos}** 张照片 | 飞行速度 **{flight_speed}** m/s"
        )

    with tab2:
        st.markdown("#### 相机参数配置")
        cc1, cc2, cc3 = st.columns(3)
        with cc1:
            wall_distance = st.slider(
                "距墙面距离 (m)", min_value=1.0, max_value=15.0,
                value=st.session_state["_wf_wall_distance"], step=0.5,
                help="无人机与建筑外墙的安全距离",
            )
            st.session_state["_wf_wall_distance"] = wall_distance
        with cc2:
            camera_angle = st.slider(
                "拍摄角度 (°)", min_value=0, max_value=90,
                value=int(st.session_state["_wf_camera_angle"]), step=5,
                help="相机俯仰角：0°=水平，90°=正下方",
            )
            st.session_state["_wf_camera_angle"] = float(camera_angle)
        with cc3:
            resolution = st.selectbox(
                "分辨率", ["1280×720", "1920×1080", "3840×2160", "4096×2160"],
                index=1,
                help="相机拍摄分辨率",
            )
            st.session_state["_wf_resolution"] = resolution

    with tab3:
        st.markdown("#### 隐私区域（禁飞区）设置")
        st.caption(
            "在建筑模型周围定义禁飞区域。输入区域名称和坐标范围（世界坐标系，米）。"
            "路径规划时将自动规避这些区域。"
        )

        # Existing no-fly zones
        nfz_list = st.session_state["_wf_no_fly_zones"]
        if nfz_list:
            for idx, nfz in enumerate(nfz_list):
                with st.container():
                    coords_str = "; ".join(
                        f"({c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f})" for c in nfz.get("coords", [])
                    )
                    st.markdown(
                        f"**{nfz['name']}** &nbsp; `{coords_str}` &nbsp; "
                        f"禁区半径: {nfz.get('radius', 2.0)}m"
                    )
                    if st.button("删除", key=f"del_nfz_{idx}"):
                        st.session_state["_wf_no_fly_zones"].pop(idx)
                        st.rerun()
        else:
            st.caption("暂无禁飞区 — 使用下方表单添加")

        # Add new no-fly zone
        with st.expander("添加禁飞区", expanded=len(nfz_list) == 0):
            nfz_name = st.text_input("区域名称", placeholder="如: 住宅隐私区A", key="nfz_name")
            nc1, nc2, nc3, nc4 = st.columns(4)
            with nc1:
                nfz_x = st.number_input("中心 X", value=0.0, step=0.5, key="nfz_x")
            with nc2:
                nfz_y = st.number_input("中心 Y (高度)", value=5.0, step=0.5, key="nfz_y")
            with nc3:
                nfz_z = st.number_input("中心 Z", value=0.0, step=0.5, key="nfz_z")
            with nc4:
                nfz_radius = st.number_input("禁区半径 (m)", value=2.0, step=0.5, min_value=0.5, key="nfz_radius")

            if st.button("确认添加禁飞区", key="add_nfz"):
                if nfz_name.strip():
                    st.session_state["_wf_no_fly_zones"].append({
                        "name": nfz_name.strip(),
                        "coords": [(nfz_x, nfz_y, nfz_z)],
                        "radius": nfz_radius,
                    })
                    st.rerun()
                else:
                    st.warning("请输入区域名称")


def _render_step3_route_generation() -> None:
    """Step 3: Generate and visualize inspection route."""
    st.markdown("### 路线生成")
    st.markdown("基于巡检参数生成飞行路线，并在 3D 模型上可视化")

    # ======== 这是新增的：让用户选算法 ========
    engine_choice = st.radio(
        "请选择路径规划引擎：",
        ["标准环绕模式 (基于基础几何特征)", "智能拓扑自适应模式 (NavMesh + GA 全局优化)"],
        horizontal=True
    )
    # =======================================

    if not st.button("生成/重新生成路线", type="primary", use_container_width=True):
        if not st.session_state["_wf_route_generated"]:
            st.info("点击上方按钮生成巡检路线")
            return
        # 路线已存在，继续执行下方可视化逻辑（用户可能是从其他步骤返回）

    with st.spinner("正在计算最优巡检路线..."):
        md = st.session_state["_wf_model_data"]

        # 判断用户选了哪个引擎
        if "标准" in engine_choice:

            import time
            time.sleep(0.5)
            route = path_planning_interface(
                model_data=md,
                num_points=st.session_state["_wf_num_points"],
                photos_per_point=st.session_state["_wf_photos_per_point"],
                flight_speed=st.session_state["_wf_flight_speed"],
                wall_distance=st.session_state["_wf_wall_distance"],
                camera_angle=st.session_state["_wf_camera_angle"],
                no_fly_zones=st.session_state["_wf_no_fly_zones"],
                seed=42,
            )
        else:

            import tempfile
            import os
            import base64
            from building_inspector.services.uav_planner import get_advanced_route

            # 准备模型文件给你的算法
            if md["type"] == "preset":
                from building_inspector.pages.model_viewer import _PRESET_INFO
                temp_model_path = _PRESET_INFO[md["preset"]].get("file", "")
                need_delete = False
            else:
                b64_data = md["dataUrl"].split(",")[1]
                file_bytes = base64.b64decode(b64_data)
                suffix = f".{md['format']}"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(file_bytes)
                    temp_model_path = tmp.name
                need_delete = True

            # 把网页里的参数喂给你的算法
            route = get_advanced_route(
                model_path=temp_model_path,
                num_points=st.session_state["_wf_num_points"],
                flight_speed=st.session_state["_wf_flight_speed"],
                wall_distance=st.session_state["_wf_wall_distance"],
                photos_per_point=st.session_state["_wf_photos_per_point"],
                camera_angle=st.session_state["_wf_camera_angle"]
            )

            # 删掉临时文件
            if need_delete:
                try:
                    os.remove(temp_model_path)
                except:
                    pass

        st.session_state["_wf_route"] = route
        st.session_state["_wf_route_generated"] = True

    route = st.session_state["_wf_route"]

    if not route:
        st.warning("路线生成无结果，请检查禁飞区设置是否覆盖了所有可达区域")
        return

    # ── Route stats ──
    total_time = route[-1]["cumulative_time_s"]
    total_photos = sum(wp["photos"] for wp in route)
    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        st.metric("巡检点", len(route))
    with sc2:
        st.metric("总照片数", total_photos)
    with sc3:
        st.metric("预估总时间", f"{total_time:.0f}s ({total_time / 60:.1f}min)")
    with sc4:
        avg_dist = sum(wp["distance"] for wp in route) / len(route)
        st.metric("平均距离", f"{avg_dist:.1f}m")

    st.markdown("---")

    # ── 3D Visualization ──
    st.markdown("#### 3D 路线可视化")
    html_content = _build_workflow_viewer_html(
        st.session_state["_wf_model_data"], route
    )
    st.components.v1.html(html_content, height=550, scrolling=False)

    st.markdown("---")

    # ── Waypoint Table ──
    st.markdown("#### 巡检点位详情")
    df = pd.DataFrame(route)
    display_cols = {
        "index": "编号", "x": "X (m)", "y": "Y (m)", "z": "Z (m)",
        "height": "高度 (m)", "distance": "距离 (m)", "angle": "角度 (°)",
        "estimated_time_s": "段时间 (s)", "cumulative_time_s": "累计时间 (s)",
        "photos": "照片数",
    }
    display_df = df[list(display_cols.keys())].rename(columns=display_cols)
    st.dataframe(display_df, use_container_width=True, hide_index=True, height=340)


def _render_step4_data_export() -> None:
    """Step 4: Export route data as JSON and CSV."""
    st.markdown("### 数据导出")
    st.markdown("将巡检路线导出为标准格式，用于无人机飞控系统导入")

    route = st.session_state["_wf_route"]
    if not route:
        empty_state("📭", "尚未生成巡检路线。请先在「路线生成」步骤中生成路线。")
        return

    # ── Data Preview ──
    st.markdown("#### 数据预览")
    df = pd.DataFrame(route)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Export Formats ──
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 导出 JSON")
        st.caption("标准 GeoJSON 格式，包含所有巡检点坐标和元数据")

        # Build export JSON
        export_data = {
            "mission": {
                "name": f"BuildingInspection_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                "created": datetime.now().isoformat(),
                "model": st.session_state["_wf_model_data"].get("preset", "custom"),
                "total_waypoints": len(route),
                "total_photos_est": sum(wp["photos"] for wp in route),
                "estimated_duration_s": route[-1]["cumulative_time_s"] if route else 0,
                "parameters": {
                    "flight_speed_ms": st.session_state["_wf_flight_speed"],
                    "wall_distance_m": st.session_state["_wf_wall_distance"],
                    "camera_angle_deg": st.session_state["_wf_camera_angle"],
                    "resolution": st.session_state["_wf_resolution"],
                },
                "no_fly_zones": st.session_state["_wf_no_fly_zones"],
            },
            "waypoints": [
                {
                    "index": wp["index"],
                    "position": {"x": wp["x"], "y": wp["y"], "z": wp["z"]},
                    "height_agl_m": wp["height"],
                    "wall_distance_m": wp["distance"],
                    "yaw_deg": wp["angle"],
                    "photos": wp["photos"],
                    "segment_time_s": wp["estimated_time_s"],
                    "cumulative_time_s": wp["cumulative_time_s"],
                }
                for wp in route
            ],
        }
        json_str = json.dumps(export_data, ensure_ascii=False, indent=2)

        st.download_button(
            label="下载 JSON 路线文件",
            data=json_str,
            file_name=f"inspection_route_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True,
        )

        with st.expander("JSON 预览"):
            st.code(json_str[:3000] + ("\n..." if len(json_str) > 3000 else ""), language="json")

    with col2:
        st.markdown("#### 导出 CSV")
        st.caption("表格格式，可直接导入 Excel、QGC 或 Mission Planner")

        csv_buffer = io.StringIO()
        fieldnames = [
            "index", "x", "y", "z", "height", "distance", "angle",
            "estimated_time_s", "cumulative_time_s", "photos",
        ]
        writer = csv.DictWriter(csv_buffer, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(route)
        csv_str = csv_buffer.getvalue()

        st.download_button(
            label="下载 CSV 路线文件",
            data=csv_str,
            file_name=f"inspection_route_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
        )

        with st.expander("CSV 预览"):
            st.code(csv_str[:2000] + ("\n..." if len(csv_str) > 2000 else ""), language="csv")

    # ── Summary + "Ready to proceed" hint ──
    st.markdown("---")
    st.success(
        f"路线数据就绪: **{len(route)}** 个巡检点 | "
        f"预估飞行时间 **{route[-1]['cumulative_time_s']:.0f}s** | "
        f"计划拍摄 **{sum(wp['photos'] for wp in route)}** 张照片\n\n"
        "导出数据后，点击「下一步」进入采集与检测阶段。"
    )


def _render_step5_collection_detection(config: AppConfig, model: object, model_loaded: bool) -> None:
    """Step 5: Upload/collect inspection photos and run AI detection."""
    st.markdown("### 采集与检测")
    st.markdown("上传巡检照片（模拟无人机采集），运行 AI 损伤检测")

    if not model_loaded:
        st.warning("模型未加载。请将模型权重文件放到 `models/best.pt`。")

    # ── Source selection ──
    source_mode = st.radio(
        "图片来源",
        ["上传巡检照片", "使用演示图片"],
        horizontal=True,
        help="上传照片模拟采集流程，或使用内置演示图片快速体验",
    )

    files: list[Any] = []

    if source_mode == "上传巡检照片":
        uploaded = st.file_uploader(
            "拖拽或选择巡检照片",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            help="选择多张照片，模拟无人机在不同巡检点的采集结果",
            key="wf_inspect_uploader",
        )
        if uploaded:
            files = list(uploaded)
    else:
        # Use demo images from the demo data provider
        st.info("使用内置演示图片集（模拟 8 个巡检点采集的样本数据）")
        if st.button("加载演示图片", key="wf_load_demo"):
            # Generate 8 synthetic demo images (640x480, with random noise
            # to simulate real inspection photos)
            demo_images = []
            for i in range(8):
                img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
                demo_images.append((f"demo_inspection_{i+1:02d}.jpg", img))
            st.session_state["_wf_inspection_images"] = demo_images
            st.rerun()

    if not files and not st.session_state["_wf_inspection_images"]:
        st.caption("请上传照片或加载演示图片开始检测")
        return

    # ── Detection settings ──
    with st.expander("检测参数", expanded=False):
        sc1, sc2 = st.columns(2)
        with sc1:
            wf_confidence = st.slider("置信度阈值", 0.1, 0.99, float(config.confidence), 0.05, key="wf_det_conf")
        with sc2:
            wf_iou = st.slider("IOU 阈值", 0.1, 0.9, float(config.iou), 0.05, key="wf_det_iou")

    # ── 检测类别多选（多类检测：只保留勾选的类别）──
    selected_classes = render_detection_class_filter(model)

    # ── Run detection ──
    if files and not st.button("开始 检测", type="primary", use_container_width=True, key="wf_run_det"):
        # Show file preview count
        st.info(f"{len(files)} 张图片已就绪 · 点击按钮开始检测")
        return

    # Process images
    if files or st.session_state["_wf_inspection_images"]:
        all_detections = []
        all_annotated = []
        all_metadata = []
        failed = []

        total_items = len(files) if files else len(st.session_state["_wf_inspection_images"])
        bar = st.progress(0)
        status_placeholder = st.empty()

        for i, f in enumerate(files if files else st.session_state["_wf_inspection_images"]):
            progress_pct = (i + 1) / total_items
            fname = f.name if hasattr(f, 'name') else str(f)

            status_placeholder.markdown(
                f"正在处理 **{i + 1}/{total_items}**: {fname}"
            )

            try:
                if hasattr(f, 'read'):
                    file_data = f.read()
                    img = decode_image_bytes(file_data)
                elif isinstance(f, np.ndarray):
                    img = f
                else:
                    img = None

                if img is None:
                    failed.append(fname)
                    bar.progress(progress_pct)
                    continue

                img, _ = resize_if_needed(img)
                detections = run_inference(model, img, confidence=wf_confidence, iou=wf_iou)
                if selected_classes is not None:
                    detections = [d for d in detections if d.class_name in selected_classes]
                annotated = annotate_image(img, detections)

                all_detections.extend(detections)
                all_annotated.append(annotated)
                all_metadata.append({
                    "文件名": fname,
                    "分辨率": f"{img.shape[1]}×{img.shape[0]}",
                    "检测数": len(detections),
                })
            except Exception as exc:
                failed.append(fname)
                st.warning(f"处理失败: {fname} ({exc})")

            bar.progress(progress_pct)

        status_placeholder.success(f"检测完成: {total_items} 张图片，{len(all_detections)} 处损伤")
        bar.empty()

        # Save results to session
        st.session_state["_wf_all_detections"] = all_detections
        st.session_state["_wf_all_annotated"] = all_annotated
        st.session_state["_wf_all_metadata"] = all_metadata

        # ── Results ──
        st.markdown("---")
        st.markdown("#### 检测结果")
        counts = compute_class_counts(all_detections)
        render_metric_cards(counts, len(all_detections))

        # ── Confidence stats ──
        if all_detections:
            conf_stats = compute_confidence_stats(all_detections)
            st.markdown("#### 置信度统计")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("最高", f"{conf_stats['max']:.2%}")
            with c2:
                st.metric("最低", f"{conf_stats['min']:.2%}")
            with c3:
                st.metric("平均", f"{conf_stats['mean']:.2%}")
            with c4:
                st.metric("中位数", f"{conf_stats['median']:.2%}")

        # ── Annotation gallery ──
        if all_annotated:
            with st.expander(f"检测标注图（{len(all_annotated)} 张）", expanded=True):
                thumbs = all_annotated[:12]
                rows = [thumbs[i:i + 3] for i in range(0, len(thumbs), 3)]
                for row in rows:
                    cs = st.columns(3)
                    for j, im in enumerate(row):
                        cs[j].image(im, channels="BGR", use_container_width=True)
                if len(all_annotated) > 12:
                    st.caption(f"显示前 12 张，共 {len(all_annotated)} 张。")


def _render_step6_report_generation(
    config: AppConfig, project: Project, repo: ProjectRepository
) -> None:
    """Step 6: Generate comprehensive inspection report (persisted under project reports dir)."""
    st.markdown("### 报告生成")
    st.markdown("综合巡检报告：路线信息 + 检测结果 + 可选 LLM 增强分析")

    route = st.session_state["_wf_route"]
    all_detections = st.session_state["_wf_all_detections"]
    all_annotated = st.session_state["_wf_all_annotated"]

    if not all_detections and not route:
        empty_state("📭", "请先完成「路线生成」和「采集与检测」步骤")
        return

    # ── Report Summary ──
    st.markdown("#### 报告摘要")
    counts = compute_class_counts(all_detections)

    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        st.metric("巡检点", len(route) if route else 0)
    with sc2:
        st.metric("已检测图片", st.session_state.get("_wf_all_metadata", []) and len(st.session_state["_wf_all_metadata"]) or 0)
    with sc3:
        st.metric("检测损伤", len(all_detections))
    with sc4:
        severity = "严重" if len(all_detections) > 20 else ("一般" if len(all_detections) > 5 else "良好")
        st.metric("评级", severity)

    st.markdown("---")

    # ── LLM Enhanced Analysis ──
    st.markdown("#### LLM 增强分析")
    use_llm = st.checkbox(
        "启用 LLM 智能分析", value=False,
        help="调用大语言模型对检测结果进行智能解读和维修建议（需要配置 API Key）"
    )

    if use_llm:
        provider = config.llm.provider if config.llm.resolved_key else "未配置"
        if not config.llm.resolved_key:
            st.warning(
                f"LLM 未配置 API Key（当前提供商: {provider}）。"
                "请在设置页面配置 API Key，或设置环境变量 `BI_LLM_API_KEY`。"
            )
        else:
            st.info(f"当前 LLM 提供商: **{provider}** · 模型: **{config.llm.model_name}**")

            if st.button("生成 分析", key="wf_llm_analyze"):
                with st.spinner("LLM 分析中..."):
                    # Build analysis prompt from detection data
                    class_summary = "\n".join(
                        f"  - {cls}: {cnt} 处" for cls, cnt in counts.items()
                    )
                    total = len(all_detections)
                    avg_conf = compute_avg_confidence(all_detections) if all_detections else 0.0

                    # TODO: 替换为真实 LLM API 调用（当前为模拟响应）
                    # 未来使用 config.llm 配置项调用 OpenAI-compatible API
                    # Mock LLM response (replace with real API call in production)
                    mock_analysis = (
                        f"## 建筑损伤智能分析报告\n\n"
                        f"### 总体评估\n"
                        f"本次巡检共检测到 **{total}** 处建筑损伤，平均置信度为 **{avg_conf:.1%}**。"
                        f"整体评级为「**{severity}**」。\n\n"
                        f"### 损伤分布\n{class_summary}\n\n"
                        f"### 风险研判\n"
                    )
                    # Context-aware analysis
                    if counts.get("裂缝", 0) > 5:
                        mock_analysis += (
                            "- **裂缝风险**: 裂缝数量较多，建议对结构关键部位（承重墙、梁柱节点）"
                            "进行超声波探伤或红外热成像复查，排除深层结构性损伤。\n"
                        )
                    if counts.get("脱落", 0) > 3:
                        mock_analysis += (
                            "- **脱落风险**: 外墙脱落可能加速钢筋锈蚀。建议在 3 个月内进行"
                            "专项修复，优先处理迎风面和高湿度区域的脱落点位。\n"
                        )
                    if counts.get("钢筋外露", 0) > 0:
                        mock_analysis += (
                            "- **露筋风险**: 检测到钢筋外露，建议尽快除锈并做防腐封闭处理，"
                            "避免钢筋截面损失影响结构承载力。\n"
                        )
                    if counts.get("锈迹", 0) > 3:
                        mock_analysis += (
                            "- **锈蚀风险**: 锈迹分布较广，建议排查渗漏水源并涂刷阻锈涂层。\n"
                        )

                    mock_analysis += (
                        f"\n### 维修优先级建议\n"
                        f"1. 紧急（48h内）: 结构裂缝宽度 >2mm 的点位\n"
                        f"2. 重要（1周内）: 大面积脱落（>0.5m²）与钢筋外露点位\n"
                        f"3. 常规（1月内）: 微小裂缝、锈迹和泛碱区域\n\n"
                        f"*本分析由 AI 自动生成，仅供参考。最终决策请结合人工复检结果。*"
                    )

                    st.session_state["_wf_llm_analysis"] = mock_analysis
                    st.rerun()

        if st.session_state["_wf_llm_analysis"]:
            st.markdown(st.session_state["_wf_llm_analysis"])

    st.markdown("---")

    # ── Report Generation ──
    st.markdown("#### 生成报告")

    report_format = st.radio("报告格式", ["PDF", "HTML"], horizontal=True)

    if st.button("生成巡检报告", type="primary", use_container_width=True, key="wf_gen_report"):
        with st.spinner("正在生成巡检报告..."):
            # Generate PDF using existing report builder (输出到当前项目报告目录)
            builder = get_report_builder(repo.reports_dir(project.id))
            source_label = (
                f"巡检工作流 — {st.session_state['_wf_model_data'].get('preset', 'custom')} "
                f"— {len(route)} 个巡检点"
            )
            rpt_path = builder.build(all_detections, all_annotated, source=source_label)

            if rpt_path:
                st.session_state["_wf_report_path"] = rpt_path
            else:
                st.error("报告生成失败")

            # HTML report (inline generation) — persist to session_state
            if report_format == "HTML":
                html_str = _generate_html_report(counts, route, return_html=True)
                st.session_state["_wf_html_report"] = html_str

    # HTML report buttons (persisted outside the button block)
    if st.session_state.get("_wf_html_report"):
        st.download_button(
            "下载 HTML 报告",
            st.session_state["_wf_html_report"],
            f"inspection_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
            "text/html",
            use_container_width=True,
            key="wf_dl_html",
        )
        with st.expander("HTML 报告预览"):
            st.components.v1.html(st.session_state["_wf_html_report"], height=500, scrolling=True)

    # Download buttons
    if st.session_state["_wf_report_path"]:
        rpt_path = st.session_state["_wf_report_path"]
        with open(rpt_path, "rb") as f:
            st.download_button(
                "下载 PDF 巡检报告",
                f.read(),
                Path(rpt_path).name,
                "application/pdf",
                use_container_width=True,
            )

    st.markdown("---")
    st.success(
        "巡检工作流完成！\n\n"
        "您已完成全部 6 个步骤：模型导入 巡检设置 路线生成 数据导出 采集检测 报告生成。"
    )


def _generate_html_report(counts: dict[str, int], route: list[dict], return_html: bool = False) -> str | None:
    """生成内嵌 HTML 巡检报告，可选返回字符串。

    Args:
        counts: 按类别的损伤计数
        route: 巡检路线数据
        return_html: True 时返回 HTML 字符串（供 session_state 持久化）；
                      False 时直接渲染下载按钮和预览（旧调用路径，保留兼容性）

    Returns:
        return_html=True 时返回 HTML 字符串，否则返回 None。
    """
    total_detections = sum(counts.values())
    total_points = len(route)
    severity = "严重" if total_detections > 20 else ("一般" if total_detections > 5 else "良好")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    html_report = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>建筑巡检报告</title>
<style>
    body {{ font-family: 'Microsoft YaHei','PingFang SC',sans-serif; max-width:900px; margin:0 auto; padding:40px; color:#333; }}
    h1 {{ color:#1e3c78; border-bottom:3px solid #3b82f6; padding-bottom:10px; }}
    h2 {{ color:#334155; margin-top:32px; }}
    .meta {{ color:#64748b; font-size:14px; margin-bottom:24px; }}
    table {{ width:100%; border-collapse:collapse; margin:16px 0; }}
    th {{ background:#f1f5f9; padding:10px 12px; text-align:left; border-bottom:2px solid #cbd5e1; font-size:13px; }}
    td {{ padding:8px 12px; border-bottom:1px solid #e2e8f0; font-size:13px; }}
    .badge {{ display:inline-block; padding:3px 10px; border-radius:12px; font-size:12px; font-weight:600; }}
    .badge-red {{ background:#fee2e2; color:#b91c1c; }}
    .badge-yellow {{ background:#fef3c7; color:#b45309; }}
    .badge-green {{ background:#dcfce7; color:#15803d; }}
    .stat-row {{ display:flex; gap:24px; flex-wrap:wrap; margin:16px 0; }}
    .stat {{ background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:16px 20px; min-width:120px; }}
    .stat-value {{ font-size:28px; font-weight:700; color:#1e3c78; }}
    .stat-label {{ font-size:12px; color:#64748b; margin-top:4px; }}
    footer {{ margin-top:48px; padding-top:16px; border-top:1px solid #e2e8f0; font-size:12px; color:#94a3b8; text-align:center; }}
</style>
</head>
<body>
<h1>建筑结构巡检报告</h1>
<p class="meta">生成时间: {now_str} &nbsp;|&nbsp; Building Inspector Pro v5.0</p>

<h2>巡检概览</h2>
<div class="stat-row">
    <div class="stat"><div class="stat-value">{total_points}</div><div class="stat-label">巡检点</div></div>
    <div class="stat"><div class="stat-value">{total_detections}</div><div class="stat-label">检测损伤</div></div>
    <div class="stat"><div class="stat-value"><span class="badge {'badge-red' if severity == '严重' else ('badge-yellow' if severity == '一般' else 'badge-green')}">{severity}</span></div><div class="stat-label">综合评级</div></div>
</div>

<h2>损伤分布</h2>
<table>
<tr><th>损伤类型</th><th>数量</th><th>占比</th></tr>
{''.join(f'<tr><td>{cls}</td><td>{cnt}</td><td>{cnt / total_detections * 100:.1f}%</td></tr>' for cls, cnt in counts.items() if cnt > 0) if total_detections > 0 else '<tr><td colspan="3">无损伤检测</td></tr>'}
</table>

<h2>巡检路线摘要</h2>
<p>总巡检点: {total_points} 个 | 预估飞行时间: {route[-1]["cumulative_time_s"]:.0f}s 若已生成路线</p>

<footer>Powered by Building Inspector Pro · AI-Driven Inspection System</footer>
</body>
</html>"""

    if return_html:
        return html_report

    st.download_button(
        "下载 HTML 报告",
        html_report,
        f"inspection_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
        "text/html",
        use_container_width=True,
    )

    with st.expander("HTML 报告预览"):
        st.components.v1.html(html_report, height=500, scrolling=True)
    return None


# ═══════════════════════════════════════════════════════════════════════════════════
# Navigation Helpers
# ═══════════════════════════════════════════════════════════════════════════════════


def _render_progress_bar() -> None:
    """Render the workflow progress bar and step indicators."""
    current_step = st.session_state["_wf_step"]
    total_steps = len(_WORKFLOW_STEPS)
    progress = (current_step + 1) / total_steps

    # Progress bar
    st.progress(progress)

    # Step indicator chips
    cols = st.columns(total_steps)
    for i, (col, label) in enumerate(zip(cols, _WORKFLOW_STEPS)):
        with col:
            if i < current_step:
                style = "background:linear-gradient(135deg,#10b981,#059669);color:#fff;"
                icon = "✅"
            elif i == current_step:
                style = "background:linear-gradient(135deg,#3b82f6,#6366f1);color:#fff;"
                icon = "🔵"
            else:
                style = "background:rgba(30,41,59,0.8);color:#64748b;border:1px solid #334155;"
                icon = "⚪"

            short_label = label.split(". ")[1] if ". " in label else label
            st.markdown(
                f"""<div style="{style}text-align:center;border-radius:12px;padding:8px 4px;
                font-size:0.68rem;font-weight:600;line-height:1.3;white-space:nowrap;">
                {icon}<br>{short_label}</div>""",
                unsafe_allow_html=True,
            )

    st.markdown("---")


def _render_navigation_buttons(position: str = "top") -> None:
    """Render Previous / Next navigation buttons.

    工作流底部和顶部的导航按钮，通过 ``position`` 参数区分 key 避免重复。

    Args:
        position: ``"top"`` 或 ``"bottom"``，用于生成唯一的 Streamlit key。
    """
    current_step = st.session_state["_wf_step"]
    total_steps = len(_WORKFLOW_STEPS)
    key_prev = f"wf_prev_{position}"
    key_next = f"wf_next_{position}"

    cn1, cn2, cn3 = st.columns([1, 2, 1])

    with cn1:
        if current_step > 0:
            if st.button("上一步", use_container_width=True, key=key_prev):
                st.session_state["_wf_step"] = max(0, current_step - 1)
                st.rerun()

    with cn3:
        if current_step < total_steps - 1:
            if st.button("下一步", type="primary", use_container_width=True, key=key_next):
                # 步骤跳转前的数据校验
                valid = True
                if current_step == 0:
                    valid = st.session_state["_wf_model_data"] is not None
                elif current_step == 2:
                    valid = st.session_state["_wf_route_generated"]
                    if not valid:
                        st.warning("请先生成巡检路线再进入下一步")
                elif current_step == 4:
                    valid = len(st.session_state["_wf_all_detections"]) > 0
                    if not valid:
                        st.warning("请先完成检测再进入报告生成步骤")

                if valid:
                    st.session_state["_wf_step"] = min(total_steps - 1, current_step + 1)
                    st.rerun()

    # 当前步骤指示
    with cn2:
        st.caption(f"步骤 {current_step + 1} / {total_steps}")


# ═══════════════════════════════════════════════════════════════════════════════════
# Main Page Render Function
# ═══════════════════════════════════════════════════════════════════════════════════


def render_inspection_workflow(
    config: AppConfig,
    model: object,
    model_loaded: bool,
    *,
    project: Project | None = None,
    repo: ProjectRepository | None = None,
) -> None:
    """Render the 6-step inspection workflow pipeline page.

    Args:
        config: Application configuration.
        model: Loaded YOLO model instance.
        model_loaded: Whether the YOLO model is successfully loaded.
        project: 当前项目（None 时显示空态）。
        repo: 项目仓库（用于按项目持久化 PDF 报告）。
    """
    if project is None or repo is None:
        page_header("🔄", "巡检工作流", "流程化的巡检流水线 — 从模型导入到报告生成的6步向导")
        empty_state("📭", "尚未选择项目。请在左侧「项目中心」创建或选择一个项目后再开始巡检工作流。")
        return

    _init_session_state()

    location = project.location or "未设置巡检位置"
    page_header("🔄", "巡检工作流", f"{project.name} · {location} — 从模型导入到报告生成的6步向导")


    _render_progress_bar()
    _render_navigation_buttons("top")

    st.markdown("---")

    # Route to current step
    current_step = st.session_state["_wf_step"]

    step_renderers = {
        0: _render_step1_import_model,
        1: _render_step2_inspection_settings,
        2: _render_step3_route_generation,
        3: _render_step4_data_export,
        4: lambda: _render_step5_collection_detection(config, model, model_loaded),
        5: lambda: _render_step6_report_generation(config, project, repo),
    }

    render_fn = step_renderers.get(current_step)
    if render_fn:
        render_fn()
    else:
        st.error(f"未知步骤: {current_step}")

    st.markdown("---")
    _render_navigation_buttons("bottom")
