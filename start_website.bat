@echo off
rem One-click start for the climate-stance demo website.
rem Double-click this file. The browser opens by itself; close this window to stop the website.
rem Optional: start_website.bat 8080   (use another port)

cd /d "%~dp0"
set "PORT=%~1"
if "%PORT%"=="" set "PORT=8000"
set "URL=http://127.0.0.1:%PORT%"
set "PY=%~dp0.venv\Scripts\python.exe"

if not exist "%PY%" (
    echo Python environment not found: %PY%
    echo Create it first: py -3.11 -m venv .venv
    pause
    exit /b 1
)

rem Already running? Then just open the browser.
curl.exe -s -o nul -m 2 "%URL%/api/info" && (
    echo Website already running at %URL%
    start "" "%URL%"
    exit /b 0
)

echo Starting the website at %URL% ... (model loads in about 10-20 seconds)
rem Open the browser as soon as the server answers (waits up to ~2 minutes).
start "" /b cmd /c "for /l %%i in (1,1,60) do (curl.exe -s -o nul -m 2 %URL%/api/info && (start "" %URL% & exit) & timeout /t 2 /nobreak >nul)"

"%PY%" -X utf8 app\server.py --port %PORT%
echo.
echo The website stopped.
pause
