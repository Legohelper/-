@echo off
setlocal

set input_dir=.
set output_dir=%USERPROFILE%\Desktop
set api_key=

set /p input_dir=输入目录（直接回车使用当前目录）:
if "%input_dir%"=="" set input_dir=.

set /p output_dir=输出目录（直接回车使用桌面）:
if "%output_dir%"=="" set output_dir=%USERPROFILE%\Desktop

set /p api_key=API密钥（可选，直接回车跳过）:

python blueprint_recognizer.py "%input_dir%" "%output_dir%" "%api_key%"

pause