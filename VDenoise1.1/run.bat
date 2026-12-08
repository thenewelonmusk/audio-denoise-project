@echo off
chcp 65001 >nul 2>&1
title Acoustic Studio - AI Audio Denoiser Workstation
cd /d "%~dp0"

echo ==============================================================================
echo       ACOUSTIC STUDIO // AI AUDIO DENOISER WORKSTATION
echo ==============================================================================
echo.

REM -----------------------------------------------------------------------------
REM 1. TIM KIEM TRINH THONG DICH PYTHON (GIOI HAN 3.10 - 3.11 TUONG THICH DFNET)
REM -----------------------------------------------------------------------------
set "SYS_PYTHON="

REM Uu tien 1: Dung Python Launcher cua Windows de goi dung ban 3.11 hoac 3.10
for %%v in (3.11 3.10) do (
    if not defined SYS_PYTHON (
        py -%%v -c "import sys; sys.exit(0)" >nul 2>&1
        if not errorlevel 1 for /f "delims=" %%i in ('py -%%v -c "import sys; print(sys.executable)" 2^>nul') do set "SYS_PYTHON=%%i"
    )
)

REM Uu tien 2: Tim o cac thu muc cai dat chuan tren Windows (bo qua 3.12+)
if not defined SYS_PYTHON (
    for %%p in (
        "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
        "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
        "C:\Python311\python.exe"
        "C:\Python310\python.exe"
        "C:\Program Files\Python311\python.exe"
        "C:\Program Files\Python310\python.exe"
    ) do (
        if not defined SYS_PYTHON if exist %%p (
            %%p -c "import sys; sys.exit(0)" >nul 2>&1
            if not errorlevel 1 set "SYS_PYTHON=%%~p"
        )
    )
)

REM Uu tien 3: Kiem tra lenh python tren PATH (chi chap nhan 3.9 - 3.11, loai bo MinGW)
if not defined SYS_PYTHON (
    python -c "import sys; sys.exit(0 if sys.version_info.major == 3 and 9 <= sys.version_info.minor <= 11 and 'MSC' in sys.version else 1)" >nul 2>&1
    if not errorlevel 1 for /f "delims=" %%i in ('python -c "import sys; print(sys.executable)" 2^>nul') do set "SYS_PYTHON=%%i"
)

if defined SYS_PYTHON goto :python_found

echo [LOI] Khong tim thay Python 3.10 hoac 3.11 chuan Windows tren may tinh!
echo DeepFilterNet khong ho tro Python 3.12/3.13+.
echo Vui long tai Python 3.11.9 (Windows 64-bit) tai: https://www.python.org/downloads/release/python-3119/
echo.
pause
exit /b 1

:python_found
echo [1/3] Da tim thay Python tuong thich: %SYS_PYTHON%

REM -----------------------------------------------------------------------------
REM 2. XAC DINH MOI TRUONG THUC THI PHU HOP (.venv)
REM -----------------------------------------------------------------------------
set "PY_EXEC="

if not exist ".venv\Scripts\python.exe" goto :make_new_venv
".venv\Scripts\python.exe" -c "import gradio, soundfile, scipy, matplotlib, imageio_ffmpeg, torch, torchaudio, df" >nul 2>&1
if not errorlevel 1 goto :venv_fully_ready

".venv\Scripts\python.exe" -c "import sys, pip, ssl" >nul 2>&1
if not errorlevel 1 (
    set "PY_EXEC=.venv\Scripts\python.exe"
    goto :venv_ready
)

:make_new_venv
echo [INFO] Dang khoi tao moi truong ao .venv bang Python 3.11...
if exist ".venv" rmdir /s /q .venv >nul 2>&1
"%SYS_PYTHON%" -m venv .venv >nul 2>&1

if not exist ".venv\Scripts\python.exe" (
    echo [LOI] Khong the tao moi truong ao .venv!
    pause
    exit /b 1
)
set "PY_EXEC=.venv\Scripts\python.exe"
goto :venv_ready

:venv_fully_ready
set "PY_EXEC=.venv\Scripts\python.exe"
echo [2/3] Moi truong ao .venv da san sang: %PY_EXEC%
echo [3/3] Cac thu vien da duoc cai dat day du va san sang!
goto :launch_app

:venv_ready
echo [2/3] Moi truong ao .venv da san sang: %PY_EXEC%

REM -----------------------------------------------------------------------------
REM 3. KIEM TRA VA CAI DAT THU VIEN
REM -----------------------------------------------------------------------------
echo [INFO] Dang kiem tra cac thu vien can thiet...
"%PY_EXEC%" -c "import gradio, soundfile, scipy, matplotlib, imageio_ffmpeg, torch, torchaudio, df" >nul 2>&1
if not errorlevel 1 (
    echo [3/3] Cac thu vien da duoc cai dat day du va san sang!
    goto :launch_app
)

echo.
echo ==============================================================================
echo [CAI DAT] Phat hien thieu thu vien, dang tien hanh cai dat tu dong...
echo ==============================================================================
echo.
echo [1/3] Dang cap nhat cong cu pip...
"%PY_EXEC%" -m pip install --upgrade pip --disable-pip-version-check --timeout 30

echo [2/3] Dang cai dat cac goi tu requirements.txt...
"%PY_EXEC%" -m pip install "numpy<2.0" "packaging<24.0"
"%PY_EXEC%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [LOI] Khong the cai dat cac goi tu requirements.txt!
    pause
    exit /b 1
)

echo [3/3] Dang cai dat goi deepfilternet 0.5.6 va deepfilterlib 0.5.6...
"%PY_EXEC%" -m pip install deepfilterlib==0.5.6
"%PY_EXEC%" -m pip install --no-deps deepfilternet==0.5.6
if errorlevel 1 (
    echo.
    echo [LOI] Khong the cai dat deepfilternet!
    pause
    exit /b 1
)
echo.
echo [THANH CONG] Da hoan tat cai dat cac thu vien can thiet!
echo.

:launch_app
if "%1"=="--check" (
    echo.
    echo [KIEM TRA THANH CONG] Moi truong va cac thu vien deu hoat dong tot!
    exit /b 0
)

echo.
echo ==============================================================================
echo [KHOI DONG] Dang khoi chay Acoustic Studio...
echo Truy cap giao dien tai trinh duyet web (hoac nhap vao duong link ben duoi)
echo Nhan Ctrl + C trong cua so nay neu muon tat ung dung.
echo ==============================================================================
echo.

if not defined DENOISE_ENGINE set "DENOISE_ENGINE=dfnet2"

"%PY_EXEC%" app.py %*

if errorlevel 1 (
    echo.
    echo [LOI] Ung dung da dung lai voi ma loi: %errorlevel%
    echo.
    pause
)