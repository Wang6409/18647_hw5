@echo off
REM Double-click or run from cmd.  Usage: run_all.bat [quick]
set PATH=C:\msys64\ucrt64\bin;%PATH%
python "%~dp0run_all.py" %*
