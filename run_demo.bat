@echo off
setlocal
cd /d "%~dp0" || exit /b 1

if not exist "venv\Scripts\python.exe" (
    echo Python environment missing. Follow the Windows setup in README.md. 1>&2
    pause
    exit /b 1
)

set "TF_ENABLE_ONEDNN_OPTS=0"
set "TF_NUM_INTRAOP_THREADS=3"
set "TF_NUM_INTEROP_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"

"venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false %*
set "launch_exit=%ERRORLEVEL%"
if not "%launch_exit%"=="0" (
    echo Streamlit exited with code %launch_exit%. Check the setup steps in README.md. 1>&2
    pause
)
exit /b %launch_exit%
