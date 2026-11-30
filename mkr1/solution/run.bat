@echo off
chcp 65001 >nul
cd /d "%~dp0"

rem --- який Python використовувати: py (Windows launcher) або python ---
set "PY=python"
where py >nul 2>nul && set "PY=py"

rem --- ключ Gemini: питаємо один раз і зберігаємо в .gemini_key (не потрапляє на GitHub) ---
if not defined GEMINI_API_KEY if not exist ".gemini_key" (
    echo Потрібен безкоштовний ключ Gemini: https://aistudio.google.com/apikey
    set /p "KEY=Встав ключ і натисни Enter: "
    call :savekey
)

echo Встановлюю залежності (перший раз може зайняти хвилину)...
%PY% -m pip install -q -r requirements.txt
if errorlevel 1 (
    echo Не вдалося встановити залежності. Перевір, що встановлено Python 3.10+.
    pause
    exit /b 1
)

echo Запускаю інтерфейс... Браузер відкриється сам. Щоб зупинити - закрий це вікно.
%PY% app.py
pause
exit /b 0

:savekey
>".gemini_key" echo %KEY%
exit /b 0
