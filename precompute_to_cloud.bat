@echo off
cd /d "%~dp0"
echo ============================================================
echo   Local PC Accelerator -> Precomputing 5,500-Stock Funnel
echo   (Pure public market scan; zero private holdings included)
echo ============================================================
.venv\Scripts\python.exe scripts\precompute_cloud.py
if %errorlevel% neq 0 (
    echo [FAILED] Precompute script encountered an error.
    pause
    exit /b 1
)
echo.
echo Pushing precomputed snapshot to GitHub (Streamlit Cloud auto-updates in ~30s)...
git add data/cloud_recommend_snapshot.json
git commit -m "Update daily precomputed full-market funnel snapshot"
git push origin main
echo.
echo [SUCCESS] Mobile Page 6 will now load in 0 seconds!
pause
