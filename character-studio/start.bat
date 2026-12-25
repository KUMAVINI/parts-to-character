@echo off
rem Character Studio - http://127.0.0.1:8770/
cd /d "%~dp0"
start "" http://127.0.0.1:8770/
.venv\Scripts\python.exe server.py
