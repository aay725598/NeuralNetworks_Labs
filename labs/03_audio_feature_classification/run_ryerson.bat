@echo off
call "%~dp0run.bat" --dataset ryerson --config config/ComParE_2016.conf --use-dump --classifier svc --C 3 --experiment-name task3_ryerson_ComParE_svc_c3
