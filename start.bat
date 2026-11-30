@echo off
if defined OPE_START_BAT_ACTIVE (
    echo [ERROR] Recursive start.bat invocation blocked. Check cmd AutoRun and launcher settings.
    pause
    exit /b 1
)
setlocal DisableDelayedExpansion
set "OPE_START_BAT_ACTIVE=1"
set "PYTHONUTF8=1"

REM Keep this entire file ASCII-only. Changing code pages while cmd reads
REM non-ASCII batch text can split comments into unintended commands.
REM Read chcp from a file, without spawning cmd and rerunning AutoRun.
set "CP_FILE=%TEMP%\openeval-cp-%RANDOM%-%RANDOM%.tmp"
chcp >"%CP_FILE%"
for /f "usebackq tokens=2 delims=:" %%a in ("%CP_FILE%") do set "OLD_CP=%%a"
del /q "%CP_FILE%" >nul 2>nul
chcp 65001 >nul 2>nul

REM start.bat: all services; --webui (20080), --llm (20001),
REM --eval (20002), --dl (20003). Forward all arguments to openeval.
cd /d "%~dp0"
if errorlevel 1 goto failed_directory

where uv >nul 2>nul
if errorlevel 1 (
    echo [ERROR] uv was not found. Install it from https://docs.astral.sh/uv/
    set "EXITCODE=1"
    goto finish
)

echo [INFO] Starting OpenEval ...
echo [INFO] Arguments: %*
echo.
uv run --frozen --all-packages python scripts/ensure_frontend.py %*
if errorlevel 1 (
    set "EXITCODE=1"
    goto finish
)
uv run --frozen --all-packages openeval %*
set "EXITCODE=%ERRORLEVEL%"
if not "%EXITCODE%"=="0" (
    echo.
    echo [ERROR] Startup failed with exit code %EXITCODE%.
    echo [HINT] For missing dependencies, run: uv sync --all-packages
)
goto finish

:failed_directory
echo [ERROR] Cannot enter the project directory.
set "EXITCODE=1"

:finish
REM Keep failures and unexpected exits visible when double-clicked.
if not "%EXITCODE%"=="0" pause
if "%~1"=="" if "%EXITCODE%"=="0" pause
if defined OLD_CP chcp %OLD_CP% >nul 2>nul
exit /b %EXITCODE%
