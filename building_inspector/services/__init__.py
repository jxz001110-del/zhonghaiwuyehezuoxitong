"""服务层 —— 数据分析、报告生成、数据仓库接口、演示数据。

模块职责:
  analytics.py        —— 纯函数分析计算（类别计数、置信度统计、趋势线）
  report_generator.py —— PDF 巡检报告生成（含中文字体支持）
  repository.py       —— 数据仓库抽象接口（Protocol 类，支持依赖注入）
  demo_data.py        —— 演示数据生成器（固定种子，确定性输出）

设计原则:
  - analytics.py 中所有函数均为纯函数（无副作用），便于单元测试
  - repository.py 使用 Protocol 定义接口，未来可替换为 SQLite/PostgreSQL
  - demo_data.py 仅在模型文件缺失时使用，种子固定以保证输出一致性
"""
