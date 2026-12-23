@echo off
call "%~dp0..\..\env.bat"
set "PYTHONPATH=%~dp0..\..\code\NeuralNetworks"
cd /d "%~dp0"
python "%~dp0..\..\code\NeuralNetworks\data_visualization\dataviz.py"
