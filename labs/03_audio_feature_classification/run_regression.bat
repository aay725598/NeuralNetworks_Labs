@echo off
call "%~dp0run.bat" --dataset omg --config config/gemaps/eGeMAPSv01a.conf --use-dump --task regression --regressor svr --experiment-name task3_omg_eGeMAPS_reg_svr
