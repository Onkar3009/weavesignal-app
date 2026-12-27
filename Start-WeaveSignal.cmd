@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-backend\Scripts\python.exe" (
  py -3.12 -m venv .venv-backend || goto fail
)
".venv-backend\Scripts\python.exe" -c "import uvicorn, onnxruntime, pandas, lightgbm, psycopg" 2>nul || ".venv-backend\Scripts\python.exe" -m pip install -r backend\requirements.txt || goto fail
if not exist "frontend\dist\index.html" (
  pushd frontend
  call npm ci || goto fail
  call npm run build || goto fail
  popd
)
echo Open http://127.0.0.1:8765 in your browser.
".venv-backend\Scripts\python.exe" -m uvicorn backend.app.local:app --host 127.0.0.1 --port 8765
exit /b %errorlevel%
:fail
echo Setup failed. See the error above.
pause
exit /b 1
