"""Streamlit Community Cloud entrypoint (repo root).

Keep Main file path as: streamlit_app.py
Models and UI live in demo/.
"""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "demo" / "streamlit_app.py"), run_name="__main__")
