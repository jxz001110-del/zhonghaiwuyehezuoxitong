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
import streamlit.components.v1 as components

_THEME_CSS: str | None = None

# 点击图片直接查看大图的注入脚本：
# 在父页面为所有 st.image 图片绑定点击事件，弹出全屏遮罩查看原图，
# 避免每次都要去点图片右上角那个很小的全屏图标。
_IMAGE_LIGHTBOX_HTML = """
<script>
(function () {
  const doc = window.parent.document;
  if (doc.__imageLightboxReady) { return; }
  doc.__imageLightboxReady = true;

  function show(src) {
    let overlay = doc.getElementById("__image_lightbox");
    if (!overlay) {
      overlay = doc.createElement("div");
      overlay.id = "__image_lightbox";
      overlay.style.cssText =
        "position:fixed;inset:0;z-index:999999;background:rgba(15,15,15,0.9);" +
        "display:flex;align-items:center;justify-content:center;padding:24px;cursor:zoom-out;";
      const big = doc.createElement("img");
      big.style.cssText =
        "max-width:100%;max-height:100%;border-radius:4px;" +
        "box-shadow:0 12px 48px rgba(0,0,0,0.55);";
      overlay.appendChild(big);
      overlay.addEventListener("click", function () { overlay.style.display = "none"; });
      doc.addEventListener("keydown", function (e) {
        if (e.key === "Escape") { overlay.style.display = "none"; }
      });
      doc.body.appendChild(overlay);
    }
    overlay.querySelector("img").src = src;
    overlay.style.display = "flex";
  }

  function bind() {
    doc.querySelectorAll("img").forEach(function (img) {
      if (img.dataset.lightbox === "1") { return; }
      img.dataset.lightbox = "1";
      img.style.cursor = "zoom-in";
      img.addEventListener("click", function (event) {
        event.preventDefault();
        event.stopPropagation();
        show(img.src);
      }, true);
    });
  }

  bind();
  new MutationObserver(bind).observe(doc.body, { childList: true, subtree: true });
})();
</script>
"""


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


def inject_image_lightbox() -> None:
    """让页面内所有图片支持「点击图片直接查看大图」。

    通过注入脚本为 st.image 渲染的图片绑定点击事件，
    替代图片右上角那个需要精确点击的全屏小图标。
    """
    components.html(_IMAGE_LIGHTBOX_HTML, height=0)
