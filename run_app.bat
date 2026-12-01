@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ======================================================
echo   SEOUL BIKE AI 웹 서비스를 시작합니다...
echo   잠시 후 브라우저(http://localhost:8501)가 열립니다.
echo   종료하려면 이 창을 닫거나 Ctrl+C를 누르세요.
echo ======================================================
".venv\Scripts\python.exe" -m streamlit run app.py
pause
