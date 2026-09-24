"""3D 建筑模型查看器 —— Three.js 驱动的交互式 3D 查看器。

核心功能:
  - 支持 GLB / GLTF / OBJ / STL 文件上传
  - 预设建筑几何体（建筑A栋 / B栋 / C栋 + 实验楼扫描模型）
  - OrbitControls 轨道控制：旋转 / 缩放 / 平移
  - Shift+点击 模型表面标记巡检点
  - 线框 / 实体 模式切换
  - 巡检点 JSON 导出

技术实现:
  - Three.js 0.157 通过 jsdelivr CDN 加载（中国大陆可访问）
  - 模型数据通过 window.__MODEL_DATA__ 注入到内嵌 HTML iframe
  - 预设建筑使用程序化几何体（BoxGeometry + CylinderGeometry）
  - 上传模型以 Base64 data URL 形式传递
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import streamlit as st

from building_inspector.core.types import Project
from building_inspector.services.project_repository import ProjectRepository
from building_inspector.ui.components import empty_state

# ═══════════════════════════════════════════════════════════════════════════════
# 常量定义
# ═══════════════════════════════════════════════════════════════════════════════

_MAX_UPLOAD_MB = 30           # 3D 模型文件上传上限
_MAX_UPLOAD_BYTES = _MAX_UPLOAD_MB * 1024 * 1024


def _find_project_root() -> Path:
    """Walk upward until ``config.yaml`` is found."""
    p = Path(__file__).resolve().parent
    for _ in range(6):
        if (p / "config.yaml").exists():
            return p
        p = p.parent
    raise FileNotFoundError("Cannot find project root (no config.yaml found)")


_PROJECT_ROOT = _find_project_root()
_STATIC_DIR = _PROJECT_ROOT / "static"

_PRESET_INFO: dict[str, dict[str, str]] = {
    "school_building_fast": {
        "name": "实验楼",
        "desc": "沈阳建筑大学实验楼 · 真实三维扫描模型",
        "file": str(_STATIC_DIR / "school_building_fast.glb"),
    },
    "building_a": {"name": "建筑A栋", "desc": "高层办公塔楼 · 12层 · 玻璃幕墙"},
    "building_b": {"name": "建筑B栋", "desc": "裙楼+塔楼组合 · 商业综合体"},
    "building_c": {"name": "建筑C栋", "desc": "L形商业建筑 · 低层商场"},
}

_MIME_MAP: dict[str, str] = {
    "glb": "model/gltf-binary",
    "gltf": "model/gltf+json",
    "obj": "text/plain",
    "stl": "application/sla",
}


# ═══════════════════════════════════════════════════════════════════════════════
# Three.js Viewer HTML Template
# ═══════════════════════════════════════════════════════════════════════════════

def _build_viewer_html(model_data: dict) -> str:
    """Build a self-contained HTML page with an embedded Three.js 3D viewer.

    The model data (preset selection or uploaded file as a base64 data URL)
    is injected as a JavaScript global ``window.__MODEL_DATA__``.

    Three.js and its addons are loaded via ES module imports from the
    jsdelivr CDN (accessible from mainland China).
    """
    model_json_safe = json.dumps(model_data, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>3D Building Viewer</title>
<style>
    :root {{
        --bg: #0f172a;
        --surface: rgba(30, 41, 59, 0.95);
        --border: #334155;
        --text: #e2e8f0;
        --text-secondary: #94a3b8;
        --accent: #3b82f6;
        --accent-hover: #2563eb;
        --danger: #ef4444;
        --radius: 8px;
    }}
    * {{ margin:0; padding:0; box-sizing:border-box; }}
    body {{
        background: var(--bg);
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto,
                     'Helvetica Neue', Arial, 'Noto Sans SC', sans-serif;
        overflow: hidden;
        color: var(--text);
        height: 100vh;
        width: 100vw;
        user-select: none;
        -webkit-user-select: none;
    }}
    #canvas-container {{
        position: absolute;
        top: 0; left: 0;
        width: 100%; height: 100%;
        z-index: 1;
    }}
    #canvas-container canvas {{ display: block; }}

    /* ── Top toolbar ── */
    #toolbar {{
        position: absolute;
        top: 10px; left: 10px;
        z-index: 10;
        display: flex;
        gap: 5px;
        flex-wrap: wrap;
    }}
    #toolbar button {{
        background: var(--surface);
        border: 1px solid var(--border);
        color: var(--text);
        padding: 5px 12px;
        border-radius: 6px;
        cursor: pointer;
        font-size: 11px;
        font-weight: 500;
        transition: all 0.15s ease;
        white-space: nowrap;
        letter-spacing: 0.01em;
    }}
    #toolbar button:hover {{
        background: rgba(59,130,246,0.18);
        border-color: var(--accent);
    }}
    #toolbar button.active {{
        background: var(--accent);
        border-color: var(--accent);
        color: #fff;
    }}

    /* ── Info overlay (top-right) ── */
    #info-panel {{
        position: absolute;
        top: 10px; right: 10px;
        z-index: 10;
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        padding: 7px 12px;
        font-size: 10px;
        line-height: 1.6;
        min-width: 110px;
    }}
    #info-panel span {{ color: var(--accent); font-weight: 600; }}

    /* ── Inspection point panel ── */
    #point-panel {{
        position: absolute;
        top: 90px; right: 10px;
        z-index: 10;
        width: 245px;
        max-height: calc(100vh - 180px);
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        display: flex;
        flex-direction: column;
        overflow: hidden;
        backdrop-filter: blur(12px);
    }}
    #point-panel-header {{
        padding: 9px 12px;
        border-bottom: 1px solid var(--border);
        font-weight: 600;
        font-size: 12px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-shrink: 0;
    }}
    #point-panel-header .count {{
        background: var(--accent);
        color: #fff;
        border-radius: 9999px;
        padding: 1px 7px;
        font-size: 10px;
        font-weight: 600;
    }}
    #point-list {{
        flex: 1;
        overflow-y: auto;
        padding: 5px 6px;
        font-size: 10px;
        min-height: 40px;
    }}
    #point-list::-webkit-scrollbar {{ width: 3px; }}
    #point-list::-webkit-scrollbar-track {{ background: transparent; }}
    #point-list::-webkit-scrollbar-thumb {{ background: var(--border); border-radius: 2px; }}
    .point-item {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 5px 7px;
        border-radius: 4px;
        margin-bottom: 1px;
        transition: background 0.1s;
    }}
    .point-item:hover {{ background: rgba(59,130,246,0.1); }}
    .point-index {{
        color: var(--accent);
        font-weight: 600;
        margin-right: 5px;
        font-size: 11px;
    }}
    .point-coords {{
        color: var(--text-secondary);
        font-family: 'SF Mono','Fira Code','Consolas',monospace;
        font-size: 9px;
    }}
    .point-delete {{
        background: none; border: none;
        color: var(--danger);
        cursor: pointer;
        font-size: 15px;
        padding: 1px 5px;
        border-radius: 3px;
        opacity: 0.5;
        transition: all 0.15s;
        line-height: 1;
    }}
    .point-delete:hover {{ opacity: 1; background: rgba(239,68,68,0.18); }}
    .empty-hint {{
        color: var(--text-secondary);
        text-align: center;
        padding: 16px 8px;
        font-size: 10px;
        line-height: 1.5;
    }}
    #point-panel-footer {{
        padding: 7px;
        border-top: 1px solid var(--border);
        flex-shrink: 0;
    }}
    #btn-export {{
        width: 100%;
        background: var(--accent);
        border: none;
        color: #fff;
        padding: 7px;
        border-radius: 6px;
        cursor: pointer;
        font-size: 11px;
        font-weight: 600;
        transition: background 0.15s;
        letter-spacing: 0.02em;
    }}
    #btn-export:hover {{ background: var(--accent-hover); }}
    #btn-export:disabled {{ background: rgba(0,0,0,0.45); cursor: not-allowed; opacity: 0.6; }}

    /* ── Loading overlay ── */
    #loading-overlay {{
        position: absolute;
        top: 0; left: 0;
        width: 100%; height: 100%;
        z-index: 20;
        background: var(--bg);
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 16px;
        transition: opacity 0.35s ease;
    }}
    #loading-overlay.hidden {{ opacity: 0; pointer-events: none; }}
    #loading-spinner {{
        width: 38px; height: 38px;
        border: 3px solid var(--border);
        border-top-color: var(--accent);
        border-radius: 50%;
        animation: spin 0.7s linear infinite;
    }}
    #loading-text {{ font-size: 12px; color: var(--text-secondary); }}
    @keyframes spin {{ to {{ transform: rotate(360deg); }} }}

    /* ── Bottom hint bar ── */
    #hint-bar {{
        position: absolute;
        bottom: 10px; left: 50%;
        transform: translateX(-50%);
        z-index: 10;
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        padding: 5px 14px;
        font-size: 10px;
        color: var(--text-secondary);
        white-space: nowrap;
    }}
</style>
</head>
<body>
    <div id="canvas-container"></div>

    <!-- Loading overlay -->
    <div id="loading-overlay">
        <div id="loading-spinner"></div>
        <div id="loading-text">加载模型...</div>
    </div>

    <!-- Top toolbar -->
    <div id="toolbar">
        <button id="btn-wireframe" title="切换线框模式 (W)">▦ 线框</button>
        <button id="btn-reset" title="重置视角 (R)">⟳ 重置</button>
        <button id="btn-top" title="俯视图 (T)">俯视</button>
        <button id="btn-front" title="正视图 (F)">⊡ 正视</button>
        <button id="btn-axes" title="显示/隐藏坐标轴">坐标轴</button>
    </div>

    <!-- Info panel -->
    <div id="info-panel">
        <div>FPS <span id="fps-counter">--</span></div>
        <div>顶点 <span id="vert-counter">--</span></div>
        <div>三角面 <span id="tri-counter">--</span></div>
    </div>

    <!-- Inspection point panel -->
    <div id="point-panel">
        <div id="point-panel-header">
            巡检点 <span class="count" id="point-count">0</span>
        </div>
        <div id="point-list">
            <div class="empty-hint">点击模型表面<br>添加巡检标记点</div>
        </div>
        <div id="point-panel-footer">
            <button id="btn-export" disabled>导出 JSON</button>
        </div>
    </div>

    <!-- Hint bar -->
    <div id="hint-bar">
        左键旋转 &nbsp;|&nbsp; 滚轮缩放 &nbsp;|&nbsp; 右键平移 &nbsp;|&nbsp; Shift+左键=标记点 &nbsp;|&nbsp; W 线框 R 重置
    </div>

    <!-- ── Model data injection ── -->
    <script>window.__MODEL_DATA__ = {model_json_safe};</script>

    <!-- ── Three.js import map ── -->
    <script type="importmap">
    {{
        "imports": {{
            "three": "https://cdn.jsdelivr.net/npm/three@0.157.0/build/three.module.js",
            "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.157.0/examples/jsm/"
        }}
    }}
    </script>

    <!-- ── Application ── -->
    <script type="module">
    import * as THREE from 'three';
    import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
    import {{ GLTFLoader }} from 'three/addons/loaders/GLTFLoader.js';
    import {{ OBJLoader }} from 'three/addons/loaders/OBJLoader.js';
    import {{ STLLoader }} from 'three/addons/loaders/STLLoader.js';

    // ── DOM references ────────────────────────────────────────────────────
    const container  = document.getElementById('canvas-container');
    const loadingOv  = document.getElementById('loading-overlay');
    const loadingTxt = document.getElementById('loading-text');
    const fpsEl      = document.getElementById('fps-counter');
    const vertEl     = document.getElementById('vert-counter');
    const triEl      = document.getElementById('tri-counter');
    const pointList  = document.getElementById('point-list');
    const pointCnt   = document.getElementById('point-count');
    const btnExport  = document.getElementById('btn-export');
    const btnWire    = document.getElementById('btn-wireframe');
    const btnReset   = document.getElementById('btn-reset');
    const btnTop     = document.getElementById('btn-top');
    const btnFront   = document.getElementById('btn-front');
    const btnAxes    = document.getElementById('btn-axes');

    // ── State ─────────────────────────────────────────────────────────────
    const inspectionPoints = [];
    const modelGroup = new THREE.Group();
    const pointGroup = new THREE.Group();
    const axesGroup  = new THREE.Group();
    let allMeshes    = [];
    let isWireframe  = false;

    // ── Renderer ──────────────────────────────────────────────────────────
    const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: false }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    container.appendChild(renderer.domElement);

    // ── Scene ─────────────────────────────────────────────────────────────
    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#0f172a');
    scene.fog = new THREE.Fog('#0f172a', 35, 120);

    // ── Camera ────────────────────────────────────────────────────────────
    const camera = new THREE.PerspectiveCamera(
        50, container.clientWidth / container.clientHeight, 0.1, 300
    );
    camera.position.set(14, 11, 16);
    camera.lookAt(0, 3, 0);

    // ── OrbitControls ─────────────────────────────────────────────────────
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 3, 0);
    controls.minDistance = 2;
    controls.maxDistance = 80;
    controls.maxPolarAngle = Math.PI * 0.85;
    controls.update();

    // ── Lighting ──────────────────────────────────────────────────────────
    scene.add(new THREE.AmbientLight('#b1c5e4', 0.9));
    scene.add(new THREE.HemisphereLight('#87ceeb', '#3d2b1f', 0.55));

    const sun = new THREE.DirectionalLight('#ffffff', 3.2);
    sun.position.set(20, 28, 12);
    sun.castShadow = true;
    sun.shadow.mapSize.width  = 2048;
    sun.shadow.mapSize.height = 2048;
    sun.shadow.camera.near   = 0.5;
    sun.shadow.camera.far    = 120;
    sun.shadow.camera.left   = -30;
    sun.shadow.camera.right  =  30;
    sun.shadow.camera.top    =  30;
    sun.shadow.camera.bottom = -30;
    sun.shadow.bias = -0.0001;
    sun.shadow.normalBias = 0.02;
    scene.add(sun);

    // ── Ground & Grid ─────────────────────────────────────────────────────
    scene.add(new THREE.GridHelper(40, 40, '#334155', '#1e293b'));

    const ground = new THREE.Mesh(
        new THREE.PlaneGeometry(60, 60),
        new THREE.ShadowMaterial({{ opacity: 0.32 }})
    );
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.01;
    ground.receiveShadow = true;
    scene.add(ground);

    // ── Axes helper ───────────────────────────────────────────────────────
    const axesHelper = new THREE.AxesHelper(6);
    axesGroup.add(axesHelper);
    axesGroup.visible = false;
    scene.add(axesGroup);

    // ── Model groups ──────────────────────────────────────────────────────
    scene.add(modelGroup);
    scene.add(pointGroup);

    // ══════════════════════════════════════════════════════════════════════
    // Helpers
    // ══════════════════════════════════════════════════════════════════════

    function collectMeshes(group) {{
        const out = [];
        group.traverse(c => {{ if (c.isMesh) out.push(c); }});
        return out;
    }}

    function updateStats() {{
        let verts = 0, tris = 0;
        for (const m of allMeshes) {{
            const g = m.geometry;
            if (g.index) {{
                verts += g.index.count;
                tris  += g.index.count / 3;
            }} else if (g.attributes.position) {{
                verts += g.attributes.position.count;
                tris  += g.attributes.position.count / 3;
            }}
        }}
        vertEl.textContent = verts.toLocaleString();
        triEl.textContent  = Math.floor(tris).toLocaleString();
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
        const dist = (maxDim / 2) / Math.tan(fov / 2) * 1.6;
        controls.target.copy(center);
        camera.position.set(
            center.x + dist * 0.65,
            center.y + dist * 0.45,
            center.z + dist * 0.65
        );
        controls.update();
    }}

    function addEdges(mesh) {{
        const eg = new THREE.EdgesGeometry(mesh.geometry, 20);
        const el = new THREE.LineSegments(
            eg,
            new THREE.LineBasicMaterial({{
                color: '#000000', transparent: true, opacity: 0.12, depthTest: true
            }})
        );
        el.renderOrder = 1;
        mesh.add(el);
    }}

    // ══════════════════════════════════════════════════════════════════════
    // Preset Buildings
    // ══════════════════════════════════════════════════════════════════════

    function createBuildingA() {{
        // High-rise office tower
        const g = new THREE.Group();
        const matBody = new THREE.MeshStandardMaterial({{
            color: '#3b4a5e', roughness: 0.28, metalness: 0.45
        }});
        const matDark = new THREE.MeshStandardMaterial({{
            color: '#2d3748', roughness: 0.35, metalness: 0.55
        }});
        const matAccent = new THREE.MeshStandardMaterial({{
            color: '#5b7a9e', roughness: 0.22, metalness: 0.65
        }});

        // Core shaft
        const shaft = new THREE.Mesh(new THREE.BoxGeometry(3.2, 13, 3.2), matBody);
        shaft.position.y = 6.5;
        shaft.castShadow = shaft.receiveShadow = true;
        g.add(shaft); addEdges(shaft);

        // Crown
        const crown = new THREE.Mesh(new THREE.BoxGeometry(3.6, 0.55, 3.6), matDark);
        crown.position.y = 13.25;
        crown.castShadow = true;
        g.add(crown);

        // Penthouse
        const ph = new THREE.Mesh(new THREE.BoxGeometry(1.6, 1.3, 1.6), matAccent);
        ph.position.y = 14.15;
        ph.castShadow = true;
        g.add(ph);

        // Canopy
        const canopy = new THREE.Mesh(new THREE.BoxGeometry(2.2, 0.12, 0.9), matAccent);
        canopy.position.set(0, 1.6, 1.7);
        canopy.castShadow = true;
        g.add(canopy);

        // Pillars
        for (let x = -0.75; x <= 0.75; x += 1.5) {{
            const p = new THREE.Mesh(
                new THREE.CylinderGeometry(0.08, 0.08, 1.6, 8), matAccent
            );
            p.position.set(x, 0.8, 1.9);
            p.castShadow = true;
            g.add(p);
        }}

        // Glass stripe accents (curtain-wall effect)
        for (let floor = 1; floor <= 11; floor++) {{
            const stripe = new THREE.Mesh(
                new THREE.BoxGeometry(3.22, 0.25, 0.04),
                new THREE.MeshStandardMaterial({{
                    color: '#6baed6', roughness: 0.1, metalness: 0.85
                }})
            );
            stripe.position.set(0, floor * 1.1 + 0.3, 1.62);
            g.add(stripe);
        }}

        return g;
    }}

    function createBuildingB() {{
        // Podium + tower complex
        const g = new THREE.Group();
        const matPodium = new THREE.MeshStandardMaterial({{
            color: '#8b7d6b', roughness: 0.42, metalness: 0.22
        }});
        const matTower = new THREE.MeshStandardMaterial({{
            color: '#a89880', roughness: 0.32, metalness: 0.32
        }});
        const matGlass = new THREE.MeshStandardMaterial({{
            color: '#5b7a9e', roughness: 0.15, metalness: 0.75
        }});

        // Podium
        const podium = new THREE.Mesh(new THREE.BoxGeometry(9, 3.2, 6.5), matPodium);
        podium.position.y = 1.6;
        podium.castShadow = podium.receiveShadow = true;
        g.add(podium); addEdges(podium);

        // Tower
        const tower = new THREE.Mesh(new THREE.BoxGeometry(3.2, 8.5, 3.2), matTower);
        tower.position.set(0.6, 7.45, 0.5);
        tower.castShadow = tower.receiveShadow = true;
        g.add(tower); addEdges(tower);

        // Curtain wall
        const cw = new THREE.Mesh(new THREE.BoxGeometry(3, 8, 0.04), matGlass);
        cw.position.set(0.6, 7.45, 2.12);
        g.add(cw);

        // AC units on roof
        for (let i = 0; i < 4; i++) {{
            const ac = new THREE.Mesh(
                new THREE.BoxGeometry(0.6, 0.9, 0.6),
                new THREE.MeshStandardMaterial({{ color: '#64748b', roughness: 0.55, metalness: 0.5 }})
            );
            ac.position.set(-0.4 + i * 0.7, 11.9, 0.5);
            ac.castShadow = true;
            g.add(ac);
        }}

        return g;
    }}

    function createBuildingC() {{
        // L-shaped commercial building
        const g = new THREE.Group();
        const matBody = new THREE.MeshStandardMaterial({{
            color: '#d4c5b2', roughness: 0.48, metalness: 0.12
        }});
        const matRoof = new THREE.MeshStandardMaterial({{
            color: '#8b4513', roughness: 0.55, metalness: 0.08
        }});
        const matGlass = new THREE.MeshStandardMaterial({{
            color: '#87ceeb', roughness: 0.12, metalness: 0.82
        }});

        // Main wing
        const mainWing = new THREE.Mesh(new THREE.BoxGeometry(11, 4.2, 3.2), matBody);
        mainWing.position.set(1.5, 2.1, 0);
        mainWing.castShadow = mainWing.receiveShadow = true;
        g.add(mainWing); addEdges(mainWing);

        // Perpendicular wing
        const perpWing = new THREE.Mesh(new THREE.BoxGeometry(3.2, 4.2, 6.5), matBody);
        perpWing.position.set(-2.4, 2.1, 1.6);
        perpWing.castShadow = perpWing.receiveShadow = true;
        g.add(perpWing); addEdges(perpWing);

        // Roof slabs
        const r1 = new THREE.Mesh(new THREE.BoxGeometry(11.4, 0.3, 3.6), matRoof);
        r1.position.set(1.5, 4.35, 0);
        r1.castShadow = true; g.add(r1);
        const r2 = new THREE.Mesh(new THREE.BoxGeometry(3.6, 0.3, 6.9), matRoof);
        r2.position.set(-2.4, 4.35, 1.6);
        r2.castShadow = true; g.add(r2);

        // Storefront
        const sf = new THREE.Mesh(new THREE.BoxGeometry(10, 1.3, 0.04), matGlass);
        sf.position.set(1.5, 0.65, 1.64);
        g.add(sf);

        // Secondary entrance
        const s2 = new THREE.Mesh(new THREE.BoxGeometry(0.04, 1.3, 5.5), matGlass);
        s2.position.set(-0.78, 0.65, 1.6);
        g.add(s2);

        return g;
    }}

    // ══════════════════════════════════════════════════════════════════════
    // Model Loading
    // ══════════════════════════════════════════════════════════════════════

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
            onModelLoaded();
            return;
        }}

        // Uploaded file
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
                model = new THREE.Mesh(
                    geometry,
                    new THREE.MeshStandardMaterial({{
                        color: '#c8c8c8', roughness: 0.38, metalness: 0.3
                    }})
                );
            }}

            if (model) {{
                model.traverse(child => {{
                    if (child.isMesh) {{
                        child.castShadow = true;
                        child.receiveShadow = true;
                    }}
                }});
                modelGroup.clear();
                modelGroup.add(model);
                onModelLoaded();
            }} else {{
                showError('模型数据为空');
            }}
        }} catch (err) {{
            console.error('Model load error:', err);
            showError(err.message || '未知加载错误');
        }}
    }}

    function showError(msg) {{
        loadingTxt.textContent = '';
        loadingOv.innerHTML = `<div style="color:#ef4444;text-align:center;padding:24px;">
            <p style="font-size:15px;font-weight:600;margin-bottom:8px;">模型加载失败</p>
            <p style="font-size:11px;color:rgba(0,0,0,0.45);">${{msg}}</p>
        </div>`;
    }}

    function onModelLoaded() {{
        allMeshes = collectMeshes(modelGroup);
        updateStats();
        fitCameraToModel();
        loadingOv.classList.add('hidden');
    }}

    // ══════════════════════════════════════════════════════════════════════
    // Inspection Points
    // ══════════════════════════════════════════════════════════════════════

    const raycaster = new THREE.Raycaster();
    raycaster.far = 200;
    const mouse = new THREE.Vector2();

    function addInspectionPoint(position) {{
        // Sphere marker
        const sGeo = new THREE.SphereGeometry(0.16, 20, 20);
        const sMat = new THREE.MeshStandardMaterial({{
            color: '#ef4444', roughness: 0.15, metalness: 0.05,
            emissive: '#3b0000', emissiveIntensity: 0.55
        }});
        const sphere = new THREE.Mesh(sGeo, sMat);
        sphere.position.copy(position);
        sphere.userData.isPoint = true;
        pointGroup.add(sphere);

        // Pulsing ring
        const rGeo = new THREE.TorusGeometry(0.24, 0.03, 8, 28);
        const rMat = new THREE.MeshBasicMaterial({{
            color: '#ef4444', transparent: true, opacity: 0.7, depthTest: true
        }});
        const ring = new THREE.Mesh(rGeo, rMat);
        ring.position.copy(position);
        ring.userData.isRing = true;
        pointGroup.add(ring);

        inspectionPoints.push({{
            x: +position.x.toFixed(3),
            y: +position.y.toFixed(3),
            z: +position.z.toFixed(3),
            sphere, ring,
        }});
        renderPointList();
    }}

    function removeInspectionPoint(index) {{
        const pt = inspectionPoints[index];
        if (!pt) return;
        pointGroup.remove(pt.sphere);
        pointGroup.remove(pt.ring);
        pt.sphere.geometry?.dispose();
        pt.sphere.material?.dispose();
        pt.ring.geometry?.dispose();
        pt.ring.material?.dispose();
        inspectionPoints.splice(index, 1);
        renderPointList();
    }}

    function renderPointList() {{
        pointCnt.textContent = inspectionPoints.length;
        btnExport.disabled = inspectionPoints.length === 0;

        if (inspectionPoints.length === 0) {{
            pointList.innerHTML = '<div class="empty-hint">点击模型表面<br>添加巡检标记点</div>';
            return;
        }}

        let html = '';
        inspectionPoints.forEach((pt, i) => {{
            html += `<div class="point-item">
                <div>
                    <span class="point-index">#${{i + 1}}</span>
                    <span class="point-coords">(${{pt.x}}, ${{pt.y}}, ${{pt.z}})</span>
                </div>
                <button class="point-delete" data-idx="${{i}}" title="删除此点">&times;</button>
            </div>`;
        }});
        pointList.innerHTML = html;

        pointList.querySelectorAll('.point-delete').forEach(btn => {{
            btn.addEventListener('click', e => {{
                e.stopPropagation();
                removeInspectionPoint(parseInt(btn.dataset.idx));
            }});
        }});
    }}

    function exportJSON() {{
        if (inspectionPoints.length === 0) return;
        const data = inspectionPoints.map((pt, i) => ({{
            index: i + 1,
            x: pt.x, y: pt.y, z: pt.z,
        }}));
        const blob = new Blob([JSON.stringify(data, null, 2)], {{ type: 'application/json' }});
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `inspection_points_${{new Date().toISOString().slice(0,10)}}.json`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    }}

    // ══════════════════════════════════════════════════════════════════════
    // Event Handling
    // ══════════════════════════════════════════════════════════════════════

    // Distinguish drag from click — only mark points on click (not drag)
    let ptrDown = new THREE.Vector2();
    let ptrUp   = new THREE.Vector2();
    const DRAG_THRESH = 4; // px

    renderer.domElement.addEventListener('pointerdown', e => {{
        ptrDown.set(e.clientX, e.clientY);
    }});

    renderer.domElement.addEventListener('pointerup', e => {{
        ptrUp.set(e.clientX, e.clientY);
        const dx = ptrUp.x - ptrDown.x;
        const dy = ptrUp.y - ptrDown.y;
        if (Math.sqrt(dx * dx + dy * dy) < DRAG_THRESH) {{
            handleClick(e);
        }}
    }});

    function handleClick(event) {{
        // Require Shift key for placing points (avoid accidental clicks)
        if (!event.shiftKey) return;
        if (event.button !== 0) return;

        const rect = renderer.domElement.getBoundingClientRect();
        mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
        mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

        raycaster.setFromCamera(mouse, camera);
        const hits = raycaster.intersectObjects(allMeshes, false);
        if (hits.length === 0) return;

        const pt = hits[0].point.clone();

        // Prevent points too close together
        const tooClose = inspectionPoints.some(p => {{
            const d = Math.hypot(p.x - pt.x, p.y - pt.y, p.z - pt.z);
            return d < 0.35;
        }});
        if (tooClose) return;

        addInspectionPoint(pt);
    }}

    // ── Toolbar buttons ───────────────────────────────────────────────────

    btnWire.addEventListener('click', () => {{
        isWireframe = !isWireframe;
        btnWire.classList.toggle('active', isWireframe);
        for (const m of allMeshes) {{
            if (m.userData.isPoint || m.userData.isRing) continue;
            const mats = Array.isArray(m.material) ? m.material : [m.material];
            for (const mat of mats) {{
                if (mat && mat.wireframe !== undefined) mat.wireframe = isWireframe;
            }}
        }}
    }});

    btnReset.addEventListener('click', () => fitCameraToModel());

    btnTop.addEventListener('click', () => {{
        const box = new THREE.Box3().setFromObject(modelGroup);
        if (box.isEmpty()) return;
        const c = new THREE.Vector3(); box.getCenter(c);
        const s = new THREE.Vector3(); box.getSize(s);
        const d = Math.max(s.x, s.z) * 0.95;
        camera.position.set(c.x, c.y + d, c.z);
        controls.target.copy(c);
        controls.update();
    }});

    btnFront.addEventListener('click', () => {{
        const box = new THREE.Box3().setFromObject(modelGroup);
        if (box.isEmpty()) return;
        const c = new THREE.Vector3(); box.getCenter(c);
        const s = new THREE.Vector3(); box.getSize(s);
        const d = Math.max(s.y, s.x) * 0.85;
        camera.position.set(c.x, c.y, c.z + d);
        controls.target.copy(c);
        controls.update();
    }});

    btnAxes.addEventListener('click', () => {{
        axesGroup.visible = !axesGroup.visible;
        btnAxes.classList.toggle('active', axesGroup.visible);
    }});

    btnExport.addEventListener('click', exportJSON);

    // ── Keyboard shortcuts ────────────────────────────────────────────────
    window.addEventListener('keydown', e => {{
        // Ignore when typing in an input
        if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
        switch (e.key.toLowerCase()) {{
            case 'w': btnWire.click(); break;
            case 'r': btnReset.click(); break;
            case 't': btnTop.click(); break;
            case 'f': btnFront.click(); break;
            case 'a': btnAxes.click(); break;
        }}
    }});

    // ══════════════════════════════════════════════════════════════════════
    // Render Loop
    // ══════════════════════════════════════════════════════════════════════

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
            frames = 0;
            lastFps = now;
        }}

        // Pulsing rings
        const t = performance.now() * 0.001;
        for (const c of pointGroup.children) {{
            if (c.userData.isRing) {{
                const s = 1 + Math.sin(t * 3.5) * 0.18;
                c.scale.setScalar(s);
                c.material.opacity = 0.45 + Math.sin(t * 3.5) * 0.35;
            }}
        }}

        renderer.render(scene, camera);
    }}

    // ── Resize ────────────────────────────────────────────────────────────
    window.addEventListener('resize', () => {{
        camera.aspect = container.clientWidth / container.clientHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(container.clientWidth, container.clientHeight);
    }});

    // ── Start ─────────────────────────────────────────────────────────────
    loadModel().then(() => animate());
    </script>
</body>
</html>"""


# ═══════════════════════════════════════════════════════════════════════════════
# Page Render Function
# ═══════════════════════════════════════════════════════════════════════════════

def _render_project_context(project: Project | None) -> None:
    """在页面头部渲染当前项目上下文横幅（无项目时显示系统级提示）。"""
    if project is None:
        st.markdown(
            '<div style="background:rgba(100,116,139,0.12);border:1px solid rgba(100,116,139,0.3);'
            'border-radius:10px;padding:8px 14px;margin:4px 0 14px 0;">'
            '<span style="color:rgba(0,0,0,0.45);font-weight:600;font-size:0.82rem;">当前项目：未选择</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    name = html.escape(project.name)
    location_html = ""
    if project.location:
        location_html = (
            f'<span style="color:rgba(0,0,0,0.45);font-size:0.75rem;margin-left:8px;">'
            f'{html.escape(project.location)}</span>'
        )
    st.markdown(
        f'<div style="background:rgba(59,130,246,0.08);border:1px solid rgba(59,130,246,0.25);'
        f'border-radius:10px;padding:8px 14px;margin:4px 0 14px 0;">'
        f'<span style="color:#1677ff;font-weight:600;font-size:0.82rem;">当前项目：{name}</span>'
        f'{location_html}</div>',
        unsafe_allow_html=True,
    )


def render_model_viewer(
    config: "AppConfig",
    model_loaded: bool,
    demo: "DemoDataProvider",
    *,
    project: Project | None = None,
    repo: ProjectRepository | None = None,
) -> None:
    """Render the 3D building model viewer page.

    This page embeds a full Three.js application inside a Streamlit
    ``st.components.v1.html`` iframe.  All 3D interaction (orbit, zoom,
    inspection-point marking) happens client-side in the browser.

    Parameters
    ----------
    config : AppConfig
        Application configuration (unused by this page but required by
        the page-registry contract).
    model_loaded : bool
        Whether the YOLO model is loaded (unused here).
    demo : DemoDataProvider
        Demo data provider (unused here).
    project : Project | None
        当前巡检项目；为 None 时显示空态提示并返回。
    repo : ProjectRepository | None
        项目仓库实例（本页未使用，仅为保持页面注册表签名一致）。
    """
    _ = config, model_loaded, demo  # accept dependency-injection contract

    st.title("3D 建筑模型查看器")
    st.markdown(
        "交互式三维建筑模型查看器 &nbsp;·&nbsp; "
        "支持 GLB / GLTF / OBJ / STL 格式上传 &nbsp;·&nbsp; "
        "**Shift + 点击** 模型表面标记巡检点"
    )

    if project is None:
        empty_state("📁", "尚未选择项目。请先在左侧边栏「项目中心」创建或选择一个巡检项目。")
        return

    _render_project_context(project)

    # ── Session state initialisation ──────────────────────────────────────
    if "_model_data" not in st.session_state:
        st.session_state["_model_data"] = {
            "type": "preset",
            "preset": "building_a",
        }
    if "_uploaded_file_key" not in st.session_state:
        st.session_state["_uploaded_file_key"]: str | None = None

    # ── Upper: Model loading area ────────────────────────────────────────
    st.markdown("### 模型加载")

    up_col, info_col = st.columns([1.5, 2])

    with up_col:
        uploaded_file = st.file_uploader(
            "上传 3D 模型文件",
            type=["glb", "gltf", "obj", "stl"],
            help=f"支持 GLB / GLTF / OBJ / STL 格式，最大 {_MAX_UPLOAD_MB} MB",
            label_visibility="visible",
        )

    # Process uploaded file
    if uploaded_file is not None:
        file_key = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state["_uploaded_file_key"] != file_key:
            file_bytes = uploaded_file.getvalue()

            if len(file_bytes) > _MAX_UPLOAD_BYTES:
                st.error(
                    f"文件过大 ({len(file_bytes) / 1024 / 1024:.1f} MB)。"
                    f"请使用 ≤ {_MAX_UPLOAD_MB} MB 的文件，或选择预设模型。"
                )
            else:
                data_b64 = base64.b64encode(file_bytes).decode("ascii")
                ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
                if ext not in _MIME_MAP:
                    st.error(f"不支持的文件格式: .{ext}")
                else:
                    st.session_state["_model_data"] = {
                        "type": "upload",
                        "filename": uploaded_file.name,
                        "format": ext,
                        "size": len(file_bytes),
                        "dataUrl": (
                            f"data:{_MIME_MAP[ext]};base64,{data_b64}"
                        ),
                    }
                    st.session_state["_uploaded_file_key"] = file_key
                    st.rerun()

    # Preset buttons
    st.caption("或选择预设建筑模型：")
    preset_keys = list(_PRESET_INFO.keys())
    # Use dynamic columns: 3 per row, but last row uses only needed columns
    n_cols = min(len(preset_keys), 3)
    for row_start in range(0, len(preset_keys), n_cols):
        row_items = preset_keys[row_start : row_start + n_cols]
        pcols = st.columns(len(row_items))
        for col_idx, key in enumerate(row_items):
            info = _PRESET_INFO[key]
            with pcols[col_idx]:
                is_file_preset = "file" in info
                icon = (
                    "🏫" if "school" in key
                    else {"building_a": "🏢", "building_b": "🏬", "building_c": "🏗️"}.get(key, "🏠")
                )
                label = f"{icon} {info['name']}"
                if st.button(
                    label,
                    use_container_width=True,
                    help=info["desc"],
                    key=f"preset_{key}",
                ):
                    if is_file_preset:
                        # Load actual .glb file as base64
                        file_path = info["file"]
                        try:
                            with open(file_path, "rb") as f:
                                file_bytes = f.read()
                            data_b64 = base64.b64encode(file_bytes).decode("ascii")
                            ext = file_path.rsplit(".", 1)[-1].lower()
                            st.session_state["_model_data"] = {
                                "type": "upload",
                                "filename": Path(file_path).name,
                                "format": ext,
                                "size": len(file_bytes),
                                "dataUrl": f"data:{_MIME_MAP.get(ext, 'application/octet-stream')};base64,{data_b64}",
                            }
                            st.session_state["_uploaded_file_key"] = None
                        except FileNotFoundError:
                            st.error(f"模型文件未找到: {file_path}")
                            # Do not call st.stop() — let the page continue
                            # rendering so the user can pick a different preset.
                    else:
                        st.session_state["_model_data"] = {
                            "type": "preset",
                            "preset": key,
                        }
                        st.session_state["_uploaded_file_key"] = None
                    st.rerun()

    # ── Model info bar ────────────────────────────────────────────────────
    with info_col:
        md = st.session_state["_model_data"]
        if md["type"] == "preset":
            key = md.get("preset", "building_a")
            pi = _PRESET_INFO.get(key, {"name": key, "desc": ""})
            st.info(
                f"当前模型: **{pi['name']}** &nbsp;—&nbsp; {pi['desc']} &nbsp;"
                f"*(预设几何体)*"
            )
        else:
            size_kb = md.get("size", 0) / 1024
            size_str = (
                f"{size_kb:.1f} KB" if size_kb < 1024
                else f"{size_kb / 1024:.1f} MB"
            )
            st.info(
                f"当前模型: **{md.get('filename', 'unknown')}** &nbsp;"
                f"· 格式: {md.get('format', '?').upper()} &nbsp;"
                f"· 大小: {size_str}"
            )

    st.markdown("---")

    # ── Middle: 3D viewer iframe ──────────────────────────────────────────
    st.markdown("### 3D 查看器")

    html_content = _build_viewer_html(st.session_state["_model_data"])
    st.components.v1.html(html_content, height=650, scrolling=False)

    # ── Lower: inspection point instructions ──────────────────────────────
    st.markdown("### 巡检点管理")
    cols = st.columns([2, 1])
    with cols[0]:
        st.caption(
            "**操作提示** &nbsp;|&nbsp; "
            "左键拖拽旋转 &nbsp;|&nbsp; 滚轮缩放 &nbsp;|&nbsp; 右键平移 &nbsp;|&nbsp; "
            "**Shift + 点击** 模型表面标记巡检点 &nbsp;|&nbsp; "
            "**W** 线框 &nbsp;|&nbsp; **R** 重置视角 &nbsp;|&nbsp; **T** 俯视 &nbsp;|&nbsp; **F** 正视"
        )
    with cols[1]:
        st.caption(
            "巡检点列表、删除和 JSON 导出功能在 3D 查看器右侧面板中操作。"
        )
