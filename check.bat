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
"C:\Python313\python.exe" "src\live\auto.py" status
echo.
echo ============================================================
echo.
"C:\Python313\python.exe" "src\live\report.py"
echo.
pause
