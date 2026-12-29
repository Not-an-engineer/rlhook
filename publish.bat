@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
set TWINE_USERNAME=__token__
set TWINE_PASSWORD=pypi-AgEIcHlwaS5vcmcCJGE2MjQwMTkwLTNlZjktNDQ0Mi1iMTlkLWRiMWQ0NDQ0ZmVmNAACDlsxLFsicmxob29rIl1dAAIsWzIsWyI1YWJjMGYxNC01YjE4LTQ2MDAtODBlZi1jODczMDg1YmViMDkiXV0AAAYgTnTWx8E5k7FExjw91bM1hSrHUlVkeSnzFdoSsIa3F_A

echo.
set /p DO_PYPI="Upload to PyPI? (Y/N): "
if /i "!DO_PYPI!"=="Y" goto :pypi_flow
goto :git_step

:pypi_flow
rem Asks for any version number, checks it against PyPI, and saves it in pyproject.toml
python tools\set_version.py %*
if errorlevel 1 (
    echo PyPI upload skipped.
    goto :git_step
)

echo.
echo Cleaning old builds...
if exist dist rmdir /s /q dist
if exist build rmdir /s /q build
if exist rlhook.egg-info rmdir /s /q rlhook.egg-info

echo Building rlhook...
python -m build
if errorlevel 1 (
    echo BUILD FAILED. Nothing was uploaded.
    goto :git_step
)

echo Uploading to PyPI...
python -m twine upload dist/*
if errorlevel 1 echo UPLOAD FAILED. See the message above.

:git_step
echo.
set /p DO_GIT="Push to GitHub? (Y/N): "
if /i "!DO_GIT!"=="Y" (
    set /p COMMIT_MSG="Enter commit message (press Enter for 'Update rlhook'): "
    if "!COMMIT_MSG!"=="" set COMMIT_MSG=Update rlhook
    git add .
    git commit -m "!COMMIT_MSG!"
    git push
    echo Pushed to GitHub!
)

echo.
echo All done!
pause
