@echo off
python -B -X utf8 "%~dp0..\scripts\run_review_questionnaire.py" %*
if errorlevel 1 pause
