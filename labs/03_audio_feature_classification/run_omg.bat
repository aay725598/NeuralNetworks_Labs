@echo off
call "%~dp0run.bat" --dataset omg --config config/gemaps/eGeMAPSv01a.conf --use-dump --classifier svc --C 1 --class-weight balanced --experiment-name task3_omg_eGeMAPS_svc_c1_bal
