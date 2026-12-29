@echo off
echo ============================================================
echo   Opening Windows Firewall TCP Port 8501 for LAN Phone Access
echo   Tip: Right-click this file -> Run as administrator
echo ============================================================
netsh advfirewall firewall delete rule name="A_Share_Radar_8501" >nul 2>&1
netsh advfirewall firewall add rule name="A_Share_Radar_8501" dir=in action=allow protocol=TCP localport=8501 profile=any
if %errorlevel% neq 0 (
    echo.
    echo [FAILED] Administrator privilege required!
    echo Please right-click this file and select "Run as administrator".
    pause
    exit /b 1
)
echo.
echo [OK] Firewall rule added for TCP port 8501!
echo Open on your phone (same Wi-Fi): http://192.168.2.177:8501
echo.
pause
