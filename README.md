# 中海物业智能巡检系统 

沈阳建筑大学 × 中海物业产学研合作项目  


---

## 项目简介

面向物业园区高层建筑外墙的**无人机智能巡检系统**，覆盖从 3D 建模、路径规划、AI 缺陷检测到智能报告生成的完整巡检管线。

### 核心能力

- 🏗️ **3D 建筑模型交互查看** — 支持 .glb/.obj/.stl 格式，Three.js 浏览器内旋转/缩放/标记巡检点
- 🛤️ **巡检路径规划** — 建筑建模驱动的自动视点生成与飞行路线优化（预留隐私禁飞区）
- 🤖 **YOLO AI 智能检测** — 裂缝、脱皮、人员入侵等多类缺陷实时识别，中文字体标注
- 📊 **数据分析仪表盘** — 检测趋势、类别分布、置信度分布等可视化图表
- 📄 **智能报告生成** — PDF 报告 + HTML 交互报告，支持 LLM 大模型增强分析
- 🔄 **6 步巡检工作流** — 模型导入 → 参数设置 → 路线生成 → 数据导出 → 采集检测 → 报告生成
- 🎥 **实时监控** — 摄像头接入，AI 实时检测与入侵告警

---

## 技术栈

| 层 | 技术 |
|---|------|
| 前端框架 | Streamlit 1.35+ |
| AI 推理 | Ultralytics YOLO (v8.3) |
| 3D 可视化 | Three.js 0.157 (内嵌 WebGL) |
| 数据处理 | OpenCV, NumPy, Pandas |
| 图表 | Plotly (暗色主题) |
| 报告生成 | fpdf2 / HTML + LLM API |
| LLM 接口 | OpenAI 兼容 (支持 DeepSeek 等) |

---

## 快速开始

### 环境要求

- Python 3.10+
- pip
- （可选）NVIDIA GPU + CUDA 用于 YOLO 推理加速

### 安装与启动

```bash
# 1. 克隆仓库
git clone https://gitee.com/lee-qi/zhonghaiwuyehezuoxitong.git
cd zhonghaiwuyehezuoxitong

# 2. 安装依赖
pip install -r requirements.txt

# 3. 启动系统
python -m streamlit run app.py
```

浏览器打开 `http://localhost:8501`

### YOLO 模型权重

仓库不包含模型权重文件（`models/*.pt`，被 .gitignore 排除）。  
将你的 YOLO .pt 文件放入 `models/` 目录，然后在 `config.yaml` 中指定路径，或通过侧边栏模型选择器切换。

**没有模型文件也可以运行**——系统会自动切换到演示模式，使用模拟数据展示全部功能。

---

## 页面导航

| 页面 | 功能 |
|------|------|
| 🏠 仪表盘 | 系统总览、检测统计、快捷操作 |
| 📷 单张检测 | 上传单张图片，AI 即时分析损伤 |
| 📚 批量巡检 | 批量上传图片，统一检测并生成报告 |
| 🔄 巡检工作流 | **6步向导式巡检管线**：模型导入→设置→规划→导出→检测→报告 |
| 🎥 实时监控 | 摄像头实时 AI 检测与入侵告警 |
| 📊 数据分析 | 检测趋势图、类别分布、位置排行 |
| 📁 报告存档 | 历史巡检报告的搜索、筛选、预览、下载 |
| 🏢 3D 模型 | Three.js 交互式 3D 建筑查看器，支持表面标记巡检点 |
| ⚙️ 设置 | LLM API 配置、系统参数、模型文件管理 |

---

## 项目结构

```
BuildingInspector2/
├── app.py                              # 应用入口 + 侧边栏导航 + 页面路由
├── config.yaml                         # 系统配置文件
├── requirements.txt                    # Python 依赖
├── models/                             # YOLO 模型权重 (.pt 文件，需自行放置)
├── static/                             # 静态资源 (3D 模型、字体)
│   └── school_building_fast.glb        # 沈阳建筑大学实验楼 3D 扫描模型 (8.2 MB)
├── reports/                            # 生成的巡检报告
├── building_inspector/                 # 核心代码
│   ├── config/settings.py              # 配置类 (AppConfig, LLMConfig) + YAML 读写
│   ├── core/                           # 领域层
│   │   ├── types.py                    # 数据类型 (Detection, DetectionClass...)
│   │   ├── constants.py                # 类别定义、图表/PDF 常量
│   │   ├── model.py                    # YOLO 模型加载、扫描、元数据
│   │   ├── detection.py                # YOLO 推理 + CJK 中文标注
│   │   └── image_utils.py              # 图片解码、校验、缩放
│   ├── services/                       # 服务层
│   │   ├── analytics.py                # 分析计算（纯函数）
│   │   ├── report_generator.py         # PDF 报告生成
│   │   ├── demo_data.py                # 演示数据提供器
│   │   └── repository.py               # 数据仓储协议接口
│   ├── ui/                             # 表现层
│   │   ├── components.py               # 可复用 UI 组件
│   │   ├── charts.py                   # Plotly 图表工厂 (6 种类型)
│   │   └── theme.py                    # CSS 主题注入
│   └── pages/                          # 页面层 (9 个功能页面)
│       ├── dashboard.py                # 仪表盘
│       ├── single_image.py             # 单张检测
│       ├── batch_patrol.py             # 批量巡检
│       ├── inspection_workflow.py      # 6步巡检工作流
│       ├── live_monitor.py             # 实时监控
│       ├── analytics.py                # 数据分析
│       ├── report_archive.py           # 报告存档
│       ├── model_viewer.py             # 3D 建筑模型查看器
│       └── settings.py                 # 系统设置
└── tests/                              # 单元测试
```

## 配置文件

编辑项目根目录下的 `config.yaml`：

```yaml
model_path: "models/best.pt"    # YOLO 模型路径
device: "cuda"                   # cuda / cpu
confidence: 0.5                  # 检测置信度阈值
classes:                         # 检测类别（需与模型匹配）
  0: "裂缝"
  1: "脱皮"
  # ...

llm:                             # LLM 大模型配置（用于报告增强）
  provider: "openai"
  api_key: ""                    # 留空则从环境变量 BI_LLM_API_KEY 读取
  api_base: "https://api.openai.com/v1"
  model_name: "gpt-4o"

report:
  output_dir: "reports"
  inspector: "物业巡检员"
```

---

## 团队成员


---

## 开发协作

```bash
# 拉取最新代码
git pull

# 修改后提交
git add -A
git commit -m "描述你的修改"
git push
```

代码全部带中文注释，有助于快速理解。遇到问题在课题组群里沟通。

---

**技术栈**: Python · Streamlit · Ultralytics YOLO · Three.js · Plotly · OpenCV · fpdf2  
**版本**: v6.0 · 2026年8月  
**仓库**: https://gitee.com/lee-qi/zhonghaiwuyehezuoxitong
