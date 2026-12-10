"""页面模块 —— 每个页面一个渲染函数，以依赖注入方式接收参数。

设计原则:
  - 每个页面模块导出一个 render_xxx() 函数
  - 函数通过参数接收 config、model、model_loaded、demo 等依赖
  - 页面间通过 st.session_state["_page"] 切换路由
  - 页面渲染逻辑不直接修改全局状态（除了 session_state）

页面清单:
  dashboard.py           —— 仪表盘（系统健康总览）
  single_image.py        —— 单张检测（上传+AI分析）
  batch_patrol.py        —— 批量巡检（多图片批量处理）
  inspection_workflow.py —— 巡检工作流（6步向导式流水线）
  video_detection.py     —— 视频检测（视频抽帧检测+摄像头实时）
  analytics.py           —— 数据分析（趋势+分布+健康度）
  report_archive.py      —— 报告存档（搜索+筛选+管理）
  model_viewer.py        —— 3D模型查看器（Three.js+交互标记）
  settings.py            —— 系统设置（LLM配置+模型管理）
"""
