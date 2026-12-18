@echo off
set TWINE_USERNAME=__token__
set TWINE_PASSWORD=pypi-AgEIcHlwaS5vcmcCJGE2MjQwMTkwLTNlZjktNDQ0Mi1iMTlkLWRiMWQ0NDQ0ZmVmNAACDlsxLFsicmxob29rIl1dAAIsWzIsWyI1YWJjMGYxNC01YjE4LTQ2MDAtODBlZi1jODczMDg1YmViMDkiXV0AAAYgTnTWx8E5k7FExjw91bM1hSrHUlVkeSnzFdoSsIa3F_A

echo Cleaning old builds...
if exist dist rmdir /s /q dist
if exist build rmdir /s /q build
if exist rlhook.egg-info rmdir /s /q rlhook.egg-info

echo Building rlhook...
python -m build

echo Uploading to PyPI...
python -m twine upload dist/*

pause
