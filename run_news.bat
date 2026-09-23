@echo off
rem ProjectMC news forward-collection wrapper (called by Windows Task Scheduler)
rem   run_news.bat [N]    N = number of stocks, default 800
rem
rem ASCII ONLY. cmd.exe reads .bat in the system ANSI codepage (cp949 here);
rem UTF-8 Korean comments shift the byte alignment and corrupt later lines
rem (observed: "set PYTHONIOENCODING" was parsed as "THONIOENCODING").
rem Korean documentation lives in src/fetch_news_naver.py instead.
rem
rem Runs twice a day: 10:00 and 15:40. See the .py docstring for why.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
if "%~1"=="" (set N=800) else (set N=%~1)
echo [%date% %time%] === news %N% start === >> "results\live\news.log"
"C:\Python313\python.exe" "src\fetch_news_naver.py" %N% >> "results\live\news.log" 2>&1
echo [%date% %time%] === news end (exit %ERRORLEVEL%) === >> "results\live\news.log"
