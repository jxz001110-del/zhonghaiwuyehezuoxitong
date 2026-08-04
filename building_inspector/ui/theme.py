"""UI 主题加载器 —— 从 static/theme.css 读取 CSS 并注入 Streamlit 页面。

核心函数:
  load_theme()    —— 加载主题 CSS（首次读取后缓存在全局变量）
  inject_theme()  —— 将 CSS 注入当前页面（在 st.set_page_config 之后调用）

设计说明:
  - CSS 文件独立于代码，方便设计师调整样式无需修改 Python
  - 全局缓存避免每次 rerun 都读取文件
"""

from pathlib import Path

import streamlit as st

_THEME_CSS: str | None = None


def load_theme() -> str:
    """Load the theme CSS from the static file.

    Returns:
        Raw CSS string. Cached after first load.
    """
    global _THEME_CSS
    if _THEME_CSS is not None:
        return _THEME_CSS

    css_path = Path(__file__).parent / "static" / "theme.css"
    if css_path.exists():
        _THEME_CSS = css_path.read_text(encoding="utf-8")
    else:
        _THEME_CSS = "/* Theme file not found */"
    return _THEME_CSS


def inject_theme() -> None:
    """Inject the application CSS into the Streamlit page.

    Call once at app startup, after ``st.set_page_config()``.
    """
    css = load_theme()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
