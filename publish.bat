@echo off
setlocal enabledelayedexpansion
set TWINE_USERNAME=__token__
set TWINE_PASSWORD=pypi-AgEIcHlwaS5vcmcCJGE2MjQwMTkwLTNlZjktNDQ0Mi1iMTlkLWRiMWQ0NDQ0ZmVmNAACDlsxLFsicmxob29rIl1dAAIsWzIsWyI1YWJjMGYxNC01YjE4LTQ2MDAtODBlZi1jODczMDg1YmViMDkiXV0AAAYgTnTWx8E5k7FExjw91bM1hSrHUlVkeSnzFdoSsIa3F_A

echo.
set /p DO_PYPI="Upload to PyPI? (Y/N): "
if /i "!DO_PYPI!"=="Y" goto :pypi_flow
goto :git_step

:pypi_flow
python -c "import tomllib, urllib.request, json; local=tomllib.load(open('pyproject.toml','rb'))['project']['version']; u='https://'+'pypi.org/pypi/rlhook/json'; live=json.loads(urllib.request.urlopen(u).read())['info']['version']; print(f'\n[Version Check] Local: {local} | Live on PyPI: {live}'); exit(1 if local==live else 0)"
if errorlevel 1 (
    echo WARNING: Local version matches live PyPI version!
    set /p BUMP="Auto-increment version number in pyproject.toml? (Y/N): "
    if /i "!BUMP!"=="Y" (
        python -c "import tomllib; old_v=tomllib.load(open('pyproject.toml','rb'))['project']['version']; v=old_v.split('.'); v[-1]=str(int(v[-1])+1); nv='.'.join(v); t=open('pyproject.toml').read(); open('pyproject.toml','w').write(t.replace(old_v, nv, 1)); print('Updated pyproject.toml to', nv)"
    )
)

echo.
echo Cleaning old builds...
if exist dist rmdir /s /q dist
if exist build rmdir /s /q build
if exist rlhook.egg-info rmdir /s /q rlhook.egg-info

echo Building rlhook...
python -m build

echo Uploading to PyPI...
python -m twine upload dist/*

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
