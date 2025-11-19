@echo off
echo Installing OpenCV for video processing...
echo.
echo This will install opencv-python-headless which is required for video analysis.
echo.
pip install opencv-python-headless
echo.
if %errorlevel% equ 0 (
    echo ✅ OpenCV installed successfully!
    echo You can now use video analysis features.
) else (
    echo ❌ Installation failed. Please try:
    echo pip install opencv-python-headless
)
echo.
pause
