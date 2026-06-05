@echo off
title Video Uniquifier - Web UI
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
    echo ERREUR: Python introuvable dans le PATH.
    echo Installe Python depuis https://www.python.org/downloads/
    echo.
    pause
    exit /b 1
)

if not exist "api_server.py" (
    echo ERREUR: api_server.py introuvable dans ce dossier.
    echo.
    pause
    exit /b 1
)

echo ====================================================
echo      Video Uniquifier - Interface Web Premium
echo ====================================================
echo.
echo Lancement du serveur local sur http://127.0.0.1:7861
echo.
echo Ouverture automatique du navigateur dans 2 secondes...
start /b cmd /c "timeout /t 2 >nul && start http://127.0.0.1:7861"
echo.
echo Appuyez sur Ctrl+C dans cette console pour arreter le serveur.
echo.
echo ----------------------------------------------------
python api_server.py
echo.
echo === Serveur Web arrete ===
pause
