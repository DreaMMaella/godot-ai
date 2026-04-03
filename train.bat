@echo off
echo ========================================
echo   БЫСТРОЕ ОБУЧЕНИЕ НЕЙРОСЕТИ
echo ========================================
echo.

REM Проверка Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ОШИБКА: Python не найден!
    echo Установите Python с https://www.python.org/downloads/
    pause
    exit /b 1
)

echo Python найден!
echo.

REM Проверка NumPy
python -c "import numpy" >nul 2>&1
if errorlevel 1 (
    echo NumPy не установлен. Устанавливаю...
    pip install numpy
    echo.
)

echo Запуск обучения...
echo.
python train_fast.py

echo.
echo ========================================
echo   ГОТОВО!
echo ========================================
echo.
echo Веса сохранены в pretrained_weights.json
echo Запустите Godot проект для использования
echo.
pause
