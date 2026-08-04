"""配置管理模块 —— YAML 加载、校验、类型化配置对象。

核心类:
  AppConfig    —— 应用配置（模型路径、设备、置信度阈值、类别映射等）
  CameraConfig —— 摄像头配置（RTSP/本地）
  ReportConfig —— 报告输出配置（输出目录、巡检员、保留策略）
  LLMConfig    —— 大语言模型配置（Provider、API Key、模型名）
"""
