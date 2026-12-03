@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo  Uruchamianie aplikacji Dash: Sterowanie wysokoscia drona
echo  Regulator rozmyty Mamdaniego (Raharja et al., 2017)
echo ============================================================
echo.
echo Otworz w przegladarce adres: http://127.0.0.1:8050
echo (Aby zatrzymac serwer, nacisnij Ctrl+C w tym oknie)
echo.
"%~dp0.venv\Scripts\python.exe" "%~dp0app.py"
pause
