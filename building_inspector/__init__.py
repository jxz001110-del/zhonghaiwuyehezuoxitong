"""
Building Inspector Pro —— 建筑智能巡检系统
AI 驱动的建筑结构损伤检测平台，生产级模块化架构。

项目结构概览:
  building_inspector/
    config/      —— 配置管理（settings.py: YAML 加载与校验）
    core/        —— 核心域逻辑（类型定义、YOLO模型、检测推理、图像工具）
    services/    —— 服务层（数据分析、PDF报告、数据仓库、演示数据）
    ui/          —— UI 层（主题、可复用组件、图表工厂）
    pages/       —— 9个功能页面模块（仪表盘、单张检测、批量巡检等）
"""

__version__ = "5.0.0"
