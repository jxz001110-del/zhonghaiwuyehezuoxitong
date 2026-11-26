# 缺陷标注服务

独立的缺陷标注后端，供中海物业巡检系统的「标注工作台」页面通过 iframe 调用。
不依赖 Docker、CVAT 或 PostgreSQL，数据保存在本地 SQLite。

## 功能

1. 批量导入待标注图片（JPG / PNG / BMP / WEBP / TIFF）
2. 选择 AI 模型：本仓库 7 类缺陷模型、YOLO-World、YOLOE、Grounding DINO、OWLv2
3. 配置缺陷类型与颜色
4. AI 只框出候选区域，人工逐框确认类型，可标记「不是缺陷」
5. 人工可拖动/缩放候选框，也可新增框
6. 记录标注员与操作时间，按标注员统计
7. 导出 ZIP：画框图、YOLO 标签、`annotations.json`、`classes.txt`、统计 CSV/JSON

## 环境要求

- Python 3.10+
- 可选 NVIDIA GPU（CUDA 版 PyTorch）；CPU 也能跑，但大模型较慢
- 磁盘：仅 7 类模型约 50 MB；Grounding DINO / OWLv2 各约 600 MB

## 安装

```powershell
cd annotation_service
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

如果使用 GPU，先按显卡 CUDA 版本安装 PyTorch，例如：

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

也可以直接复用系统里已有的虚拟环境，只要装齐 `requirements.txt`。

## 模型放置

服务启动时会自动登记以下权重，文件不存在则跳过：

| 模型 | 放置位置 |
|---|---|
| 可见光缺陷分割（7 类） | 仓库根目录 `models/visible_light.pt` |
| 中文缺陷检测（7 类） | 仓库根目录 `models/Object Detection.pt` |
| 裂缝检测（单类） | 仓库根目录 `models/best.pt` |
| YOLO-World 开放词汇 | `annotation_service/models/yolov8s-worldv2.pt` |
| YOLOE-26S / 26M / 26L | `annotation_service/models/yoloe-26{s,m,l}-seg.pt` |
| Grounding DINO Tiny | `annotation_service/models/grounding-dino-tiny/`（Hugging Face 快照目录） |
| OWLv2 Base Ensemble | `annotation_service/models/owlv2-base-patch16-ensemble/`（Hugging Face 快照目录） |

- 开放词汇模型还需要在服务根目录准备 `mobileclip2_b.ts`（YOLOE 文本编码器，约 242 MB）。
- 权重体积大，默认不纳入 Git；换机器时需要重新下载或从旧机器拷贝。

### 新机器：一键下载模型

在仓库根目录执行：

```powershell
python annotation_service/scripts/download_models.py
```

脚本会：

- 从 Ultralytics 官方资源下载 YOLO-World、YOLOE-26S/M/L 和 `mobileclip2_b.ts`；
- 从 Hugging Face 下载 Grounding DINO Tiny、OWLv2 Base Ensemble；
- 已存在的文件自动跳过，不会重复下载。

国内网络建议先设置镜像：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
python annotation_service/scripts/download_models.py
```

### 手动下载与放置

| 文件 | 来源 | 放到 |
|---|---|---|
| `yolov8s-worldv2.pt` | Ultralytics 官方资源 | `annotation_service/models/` |
| `yoloe-26s-seg.pt` / `26m` / `26l` | Ultralytics 官方资源 | `annotation_service/models/` |
| `mobileclip2_b.ts` | Ultralytics 官方资源 | `annotation_service/` 根目录 |
| Grounding DINO Tiny | `IDEA-Research/grounding-dino-tiny` | `annotation_service/models/grounding-dino-tiny/` |
| OWLv2 Base Ensemble | `google/owlv2-base-patch16-ensemble` | `annotation_service/models/owlv2-base-patch16-ensemble/` |

Hugging Face 目录可直接用命令下载：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
python -c "from huggingface_hub import snapshot_download; snapshot_download('IDEA-Research/grounding-dino-tiny', local_dir='annotation_service/models/grounding-dino-tiny')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('google/owlv2-base-patch16-ensemble', local_dir='annotation_service/models/owlv2-base-patch16-ensemble')"
```

### 通过页面“上传”模型

- 普通 `.pt` 权重（YOLO、YOLOE、YOLO-World、自训练模型）可以在
  「模型库 → 上传 .pt 权重」中直接上传，保存到 `annotation_service/models/`。
- Grounding DINO / OWLv2 是**目录形式**，页面不支持上传目录，需要按上表放到
  `annotation_service/models/` 下。
- 上传或拷贝完成后，重新打开「缺陷标注」页面；服务会自动重启并重新登记模型，
  模型下拉应出现 9 个模型。

### 离线机器

如果目标机器不能上网：在旧机器完整拷贝 `annotation_service/models/` 目录和
`annotation_service/mobileclip2_b.ts` 到新机器相同位置，再启动系统即可。
总占用约 1.7GB。

## 启动（推荐：只启动巡检系统）

标注服务已作为巡检系统的内置模块，**不需要单独打开或启动**。

```powershell
cd ..
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

打开巡检系统 → 左侧「缺陷标注」。第一次进入时，系统会自动在后台启动标注
服务（默认 127.0.0.1:8020），页面显示“标注服务已就绪”后即可使用。
退出巡检系统时，自动启动的服务会一并关闭。

> 依赖要求：巡检系统所在 Python 环境需要安装 `annotation_service/requirements.txt`，
> 这样自动启动才能成功。如果缺少依赖，页面会给出安装命令。

如果端口 8020 已被其他程序占用，可以改用 8021 等端口：

```powershell
$env:BI_ANNOTATION_URL = "http://127.0.0.1:8021"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

如果标注服务在另一台机器，设置 `BI_ANNOTATION_URL` 指向它即可，此时不会自动启动本地服务。

## 手动启动（仅调试用）

```powershell
cd annotation_service
python -m uvicorn app:app --host 127.0.0.1 --port 8020
```

- 独立访问：http://127.0.0.1:8020
- 浅色嵌入模式：http://127.0.0.1:8020/?embed=1&theme=zhonghai
- 健康检查：http://127.0.0.1:8020/api/health
- 服务日志：`annotation_service/data/annotation-service.log`

## 数据与导出

| 路径 | 内容 |
|---|---|
| `data/labeler.db` | SQLite：批次、图片、框、缺陷类型、标注员 |
| `data/uploads/` | 原始上传图片 |
| `exports/` | 导出的 ZIP 包 |

导出 ZIP 包含：

- `annotated/`：画好框的图片
- `labels/`：YOLO 格式 txt
- `annotations.json`：逐框类型、决策、标注员、来源（AI/人工）
- `classes.txt`
- `stats.csv` / `stats.json`

只有人工接受了类型的框会进入 YOLO 标签；标记为「不是缺陷」的框保留在
`annotations.json` 中，不进入训练标签。

## 注意事项

- 本服务默认没有登录鉴权，只监听 `127.0.0.1`。不要直接暴露到公网；如需外网访问，请加反向代理和访问控制。
- 首次加载 Grounding DINO / OWLv2 需要几秒，之后单图约 0.2 秒（RTX 5060 实测）。
- 开放词汇模型分数偏低，OWLv2 建议置信度 0.04–0.08；Grounding DINO 建议 0.10–0.20。
- 本服务不依赖 Docker 和 CVAT。
