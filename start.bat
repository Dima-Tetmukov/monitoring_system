@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

where docker >nul 2>nul
if errorlevel 1 (
  echo Docker не найден. Установите Docker Desktop и повторите запуск.
  pause
  exit /b 1
)

docker info >nul 2>nul
if errorlevel 1 (
  echo Docker Desktop не запущен. Запустите Docker Desktop и повторите попытку.
  pause
  exit /b 1
)

where py >nul 2>nul && (set PY=py) || (set PY=python)
%PY% --version >nul 2>nul
if errorlevel 1 (
  echo Python не найден. Установите Python 3.11 или новее.
  pause
  exit /b 1
)

if not exist .venv (
  %PY% -m venv .venv
  if errorlevel 1 goto :error
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 goto :error
pip install -r requirements.txt
if errorlevel 1 goto :error

set DATABASE_URL=postgresql+psycopg://monitoring:monitoring@127.0.0.1:5432/monitoring

echo Запуск PostgreSQL...
docker compose up -d postgres
if errorlevel 1 goto :error

python -m app.init_db
if errorlevel 1 goto :error

start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 2; Start-Process 'http://127.0.0.1:8000'"
echo.
echo Система мониторинга запущена.
echo Адрес: http://127.0.0.1:8000
echo Для остановки веб-сервера нажмите Ctrl+C.
echo.
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
if errorlevel 1 goto :error
goto :eof

:error
echo.
echo ОШИБКА ЗАПУСКА. Проверьте сообщение выше.
pause
exit /b 1
