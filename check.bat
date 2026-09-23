@echo off
rem ProjectMC - double-click this to see the forward-test results.
rem
rem ASCII ONLY. cmd.exe reads .bat in the system ANSI codepage (cp949 here);
rem UTF-8 Korean comments shift byte alignment and corrupt later lines.
rem Korean docs live in README.md and the .py docstrings.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
chcp 65001 >nul
rem 1) state, health, what the human must do
"C:\Python313\python.exe" "src\live\auto.py" status
echo.
echo ============================================================
echo.
rem 2) T1-T3 forward-test report (closure premium execution checks)
"C:\Python313\python.exe" "src\live\report.py"
echo.
echo ============================================================
echo.
rem 3) strategy tracking: closure premium / KOSPI baseline / intraday
"C:\Python313\python.exe" "src\live\track.py" evaluate
echo.
pause
