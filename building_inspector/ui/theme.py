"""UI theme loader — reads CSS from file and injects into Streamlit."""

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
