@echo off
call "%~dp0..\..\env.bat"
set "PYTHONPATH=%~dp0..\..\code\NeuralNetworks"
cd /d "%~dp0"
python "%~dp0..\..\code\NeuralNetworks\pytorch\VEmotionNet\main.py" --config="%~dp0demo_config.yml" --host=local
pause
