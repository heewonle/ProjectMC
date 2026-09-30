@echo off
rem Autotrade wrapper for Windows Task Scheduler. ASCII only (non-ASCII comments break later lines).
rem usage: run_autotrade.bat premarket|openfill|select|preclose|close|reconcile|report|status
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
"C:\Python313\python.exe" "src\autotrade\main.py" %1 >> "results\autotrade\scheduler.log" 2>&1
