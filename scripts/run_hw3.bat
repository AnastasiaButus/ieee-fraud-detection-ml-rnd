
@echo off
REM Запуск ДЗ3 из корня проекта.
cd /d "%~dp0.." || exit /b 1

python -m src.hw3_diagnostics --config configs/hw3_diagnostics.json || exit /b 1

