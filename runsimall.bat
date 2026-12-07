@echo off
REM ==============================================================================
REM F1TENTH Autonomous Racing Launcher - Windows CMD Shortcut (all cars + obstacles)
REM Group 4 | Track: Circuit Zandvoort | Driver: Alamgir Abu Hanif
REM ==============================================================================
setlocal EnableDelayedExpansion

REM Try running runsimall from current folder via WSL wslpath, fallback to known paths
wsl.exe -- bash -ic "if [ -f \"$(wslpath '%~dp0')/runsimall\" ]; then cd \"$(wslpath '%~dp0')\" && ./runsimall; elif [ -d '/home/hanif/Assaignment' ]; then cd /home/hanif/Assaignment && ./runsimall; elif [ -d '/mnt/d/assaignment' ]; then cd /mnt/d/assaignment && ./runsimall; else echo 'runsimall script not found!'; exit 1; fi"

if %ERRORLEVEL% neq 0 (
    echo.
    echo Simulation exited with code %ERRORLEVEL%.
    pause
)

