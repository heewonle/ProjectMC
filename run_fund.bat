@echo off
rem Fundamental model autotrade wrapper for Windows Task Scheduler. ASCII only (non-ASCII comments break later lines).
rem usage: run_fund.bat refresh|pick|rebalance|reconcile|status
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
if not exist "results\autotrade" mkdir "results\autotrade"
if "%1"=="refresh" (
  "C:\Python313\python.exe" "src\fundamental\refresh.py" >> "results\autotrade\fund_scheduler.log" 2>&1
) else (
  "C:\Python313\python.exe" "src\fundamental\trade.py" %1 >> "results\autotrade\fund_scheduler.log" 2>&1
)
