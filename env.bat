@echo off
rem Активируйте здесь своё окружение Python, например:
rem call "C:\Users\USER\miniconda3\Scripts\activate.bat" "C:\path\to\nn38"
rem cd /d "%~dp0"

python --version >nul 2>&1
if errorlevel 1 (
  echo Python not found in PATH. Activate your Python environment in env.bat.
  exit /b 1
)
