@echo off
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -m streamlit run "%~dp0streamlit_app.py" --server.address 127.0.0.1 --server.port 8501 --server.fileWatcherType none
if errorlevel 1 pause
