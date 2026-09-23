@echo off
rem ProjectMC 전진검증 무인 실행 래퍼 (Windows 작업 스케줄러가 호출)
rem   run_auto.bat pick | refresh | settle | status
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
"C:\Python313\python.exe" "src\live\auto.py" %1
