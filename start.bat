@echo off
cd /d "%~dp0"

if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    > "%USERPROFILE%\.streamlit\credentials.toml" (
        echo [general]
        echo email = ""
    )
)

echo ========================================================
echo   A-Share Radar V4.5 - Starting Local Server...
echo ========================================================
echo   PC Browser : http://localhost:8501
echo   Phone Wi-Fi: http://192.168.2.177:8501
echo   Tip: Keep this window open while using the app.
echo ========================================================

start "" http://localhost:8501
.venv\Scripts\streamlit.exe run app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
pause
