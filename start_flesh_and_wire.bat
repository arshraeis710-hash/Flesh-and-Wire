
@echo off
setlocal

title Flesh and Wire Launcher

REM Find the project directory automatically.
set "ROOT=%~dp0"
set "PYTHON=%ROOT%.venv\Scripts\python.exe"

REM Verify the virtual environment.
if not exist "%PYTHON%" (
    echo ERROR: Project virtual environment not found.
    echo Expected: %PYTHON%
    pause
    exit /b 1
)

REM Verify the main application files.
if not exist "%ROOT%api\main.py" (
    echo ERROR: api\main.py not found.
    pause
    exit /b 1
)

if not exist "%ROOT%ui\index.html" (
    echo ERROR: ui\index.html not found.
    pause
    exit /b 1
)

echo.
echo ==========================================
echo       F L E S H   A N D   W I R E
echo ==========================================
echo.
echo Starting local analysis services...
echo.

REM Start FastAPI in a separate terminal.
start "Flesh and Wire - Backend" cmd.exe /k "cd /d ""%ROOT%"" && ""%PYTHON%"" -m uvicorn api.main:app --host 127.0.0.1 --port 8000"

REM Start the frontend server in another terminal.
start "Flesh and Wire - Frontend" cmd.exe /k "cd /d ""%ROOT%"" && ""%PYTHON%"" -m http.server 5500 --directory ui --bind 127.0.0.1"

REM Give the servers time to start.
timeout /t 3 /nobreak >nul

REM Open the application in the default browser.
start "" "http://127.0.0.1:5500"

echo.
echo Flesh and Wire startup commands launched.
echo Keep both service windows open while using the application.
echo.

endlocal
