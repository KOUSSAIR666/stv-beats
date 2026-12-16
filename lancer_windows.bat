@echo off
REM STV-BEATS - installation (1re fois) puis lancement de l'interface. Double-clic sur ce fichier.
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
if exist .venv\.installe goto run
echo [1/3] Creation de l'environnement virtuel .venv
if not exist .venv\Scripts\activate.bat (py -3 -m venv .venv 2>nul || python -m venv .venv)
if not exist .venv\Scripts\activate.bat (
  echo Python 3.10+ requis : https://www.python.org/downloads/  ^(cocher "Add python.exe to PATH"^)
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
echo [2/3] Installation des dependances (quelques minutes, une seule fois)
python -m pip install --upgrade pip
pip install -r requirements.txt || (pause & exit /b 1)
echo [3/3] Modele spaCy anglais
python -m spacy download en_core_web_sm
type nul > .venv\.installe
goto start
:run
call .venv\Scripts\activate.bat
:start
start "" cmd /c "timeout /t 6 >nul & start http://localhost:8501"
streamlit run app.py
pause
