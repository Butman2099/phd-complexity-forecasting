@echo off
rem Розділ 3: навчання моделей на ПК (Windows, NVIDIA GPU). Запускати з папки chapter3:  run_pc.bat setup | vol_setup | vol | vol_status | u3 | u3_status
chcp 65001 >nul
cd /d "%~dp0"
set "R3_ROOT=%~dp0"
set "VENV=%LOCALAPPDATA%\r3_venv"
set "PY=%VENV%\Scripts\python.exe"
set PYTHONIOENCODING=utf-8
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set OPENBLAS_NUM_THREADS=2
if not exist results\logs mkdir results\logs

if /I "%1"=="setup" goto setup
if not exist "%PY%" goto setup_first
if /I "%1"=="vol_setup" goto vol_setup
if /I "%1"=="vol" goto vol
if /I "%1"=="vol_status" goto vol_status
if /I "%1"=="u3" goto u3
if /I "%1"=="u3_status" goto u3_status
echo Використання: run_pc.bat setup ^| vol_setup ^| vol ^| vol_status ^| u3 ^| u3_status
goto :eof

:setup_first
echo Середовище ще не створено — спершу виконується setup.
:setup
where py >nul 2>nul && (py -3.12 -m venv "%VENV%" 2>nul || py -3.13 -m venv "%VENV%" 2>nul)
if not exist "%PY%" python -m venv "%VENV%"
if not exist "%PY%" (echo Не знайдено Python 3.12/3.13. Установіть з https://www.python.org/downloads/ і повторіть. & goto :eof)
echo Встановлення пакетів (PyTorch для CUDA ≈ 2,5 ГБ, 5–20 хв). Журнал: results\logs\setup.txt
"%PY%" -m pip install --upgrade pip > results\logs\setup.txt 2>&1
"%PY%" -m pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126 >> results\logs\setup.txt 2>&1
"%PY%" -m pip install -r requirements_pc.txt >> results\logs\setup.txt 2>&1
"%PY%" -c "import torch, sktime, sklearn; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" >> results\logs\setup.txt 2>&1
"%PY%" -m pip freeze > results\logs\pip_freeze_pc.txt
powershell -NoProfile -Command "Get-Content -Tail 3 -Encoding UTF8 'results\logs\setup.txt'"
"%PY%" -c "import torch" 2>nul || (echo PyTorch не встановився. Перевірте вільне місце на диску C: ^(потрібно ^>= 6 ГБ^) і надішліть останні рядки results\logs\setup.txt.)
goto :eof

:vol_setup
rem Прогноз волатильності (протокол v2.0): пакети arch 8.0.0 і statsmodels 0.15.0 (як у хмарі); numpy, scipy, pandas, scikit-learn не змінюються (-c requirements_pc.txt)
echo Встановлення arch і statsmodels, 1-3 хв. Журнал: results\logs\vol_setup.txt
"%PY%" -m pip install arch==8.0.0 statsmodels==0.15.0 -c requirements_pc.txt > results\logs\vol_setup.txt 2>&1
"%PY%" -c "import arch, statsmodels, numpy, scipy, pandas, sklearn, torch; print('arch', arch.__version__, 'statsmodels', statsmodels.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'pandas', pandas.__version__, 'sklearn', sklearn.__version__, 'torch', torch.__version__, 'CUDA', torch.cuda.is_available())" >> results\logs\vol_setup.txt 2>&1
set "RC=%errorlevel%"
"%PY%" -m pip freeze > results\logs\pip_freeze_pc_vol.txt
powershell -NoProfile -Command "Get-Content -Tail 1 -Encoding UTF8 'results\logs\vol_setup.txt'"
if not "%RC%"=="0" (echo Пакети не встановилися — надішліть results\logs\vol_setup.txt & goto :eof)
echo Готово. Далі: run_pc.bat vol
goto :eof
:vol
rem Прогноз реалізованої волатильності за протоколом v2.0 (зафіксовано 24.10.2026): перевірка середовища ПК → бази → 3 вікна класичних (основний розрахунок → абляція H8; BTC-USD → Паркінсон) і вікно GPU (гібридні → еталонні → абляція гібридних)
"%PY%" -c "import arch" 2>nul || (echo Немає пакета arch — спершу run_pc.bat vol_setup & goto :eof)
echo Перевірка середовища ПК (фіксація і хеші, пробне навчання на GPU), орієнтовно 1-3 хв...
"%PY%" -u scripts\check\check_vol_pc.py > results\logs\vol_check.txt 2>&1
set "RC=%errorlevel%"
powershell -NoProfile -Command "Get-Content -Tail 4 -Encoding UTF8 'results\logs\vol_check.txt'"
if not "%RC%"=="0" (echo Перевірку не пройдено — розрахунок не запущено. Надішліть results\logs\vol_check.txt & goto :eof)
echo Бази (HAR, HAR + VIX, GARCH, наївні), орієнтовно 1-5 хв...
"%PY%" -u scripts\vol\run_base_vol.py >> results\logs\vol_base.txt 2>&1
set "RC=%errorlevel%"
powershell -NoProfile -Command "Get-Content -Tail 2 -Encoding UTF8 'results\logs\vol_base.txt'"
if not "%RC%"=="0" (echo Помилка в базах — розрахунок не запущено. Надішліть results\logs\vol_base.txt і results\vol_base\errors.txt & goto :eof)
start "VOL SPX" cmd /c ""%PY%" -u scripts\vol\run_vol_ml.py --assets SPX >> results\logs\vol_ml_SPX.txt 2>&1 & "%PY%" -u scripts\vol\run_vol_ml.py --assets SPX --fs TE+ENT,TE+MF,TE+RQA,TE+NVG,TEC-ENT,TEC-MF,TEC-RQA,TEC-NVG,TE --fixed_cfg_from TEC >> results\logs\vol_ml_SPX.txt 2>&1"
start "VOL BTC" cmd /c ""%PY%" -u scripts\vol\run_vol_ml.py --assets BTC >> results\logs\vol_ml_BTC.txt 2>&1 & "%PY%" -u scripts\vol\run_vol_ml.py --assets BTC --fs TE+ENT,TE+MF,TE+RQA,TE+NVG,TEC-ENT,TEC-MF,TEC-RQA,TEC-NVG,TE --fixed_cfg_from TEC >> results\logs\vol_ml_BTC.txt 2>&1 & "%PY%" -u scripts\vol\pk_select.py >> results\logs\vol_pk.txt 2>&1"
start "VOL BRENT" cmd /c ""%PY%" -u scripts\vol\run_vol_ml.py --assets BRENT >> results\logs\vol_ml_BRENT.txt 2>&1 & "%PY%" -u scripts\vol\run_vol_ml.py --assets BRENT --fs TE+ENT,TE+MF,TE+RQA,TE+NVG,TEC-ENT,TEC-MF,TEC-RQA,TEC-NVG,TE --fixed_cfg_from TEC >> results\logs\vol_ml_BRENT.txt 2>&1"
start "VOL DL" cmd /c ""%PY%" -u scripts\vol\run_vol_dl.py >> results\logs\vol_dl.txt 2>&1 & "%PY%" -u scripts\vol\run_vol_dl.py --archs FCN,ResNet,InceptionTime,RNN,GRU --fs TEC >> results\logs\vol_dl_ref.txt 2>&1 & "%PY%" -u scripts\vol\run_vol_dl.py --phases ablation --hs 14 >> results\logs\vol_dl_abl.txt 2>&1"
echo Запущено 4 вікна. Класичні (VOL SPX, VOL BTC, VOL BRENT): основний розрахунок 2-2,5 год, далі абляція 2-2,5 год; у VOL BTC наприкінці — Паркінсон (хвилини).
echo GPU (VOL DL): гібридні 9-10 год, далі еталонні 4-5 год, абляція гібридних близько 2 год. Журнали — results\logs\vol_*.txt; стан — run_pc.bat vol_status.
echo Закриття вікна зупиняє розрахунок у ньому; повторний run_pc.bat vol продовжує з місця зупинки (завершені одиниці не перераховуються; вікна, що ще працюють, не дублюються).
goto :eof
:vol_status
for %%f in (results\logs\vol_*.txt) do (echo ==== %%f & powershell -NoProfile -Command "Get-Content -Tail 2 -Encoding UTF8 '%%f'")
"%PY%" scripts\vol\vol_status.py
goto :eof
:u3
rem Протокол v3.0 (зафіксовано 25.10.2026; єдина схема для напряму і волатильності, h = 5, 14, 21, 42, 63): перевірка середовища ПК → бази волатильності h = 42, 63 → 3 вікна процесора (напрям: класичні → абляція; волатильність h = 42, 63: класичні → абляція) і вікно GPU (напрям h = 14 → волатильність h = 42, 63 → напрям h = 5, 21 → напрям h = 42, 63)
if not exist protocol\protocol_lock_v3.json (echo Протокол v3.0 не зафіксовано — розрахунок не запускається. & goto :eof)
"%PY%" -c "import arch" 2>nul || (echo Немає пакета arch — спершу run_pc.bat vol_setup & goto :eof)
echo Перевірка середовища ПК (фіксація і хеші, відтворення результатів v2.0 новим кодом, пробне навчання на GPU), орієнтовно 3-6 хв...
"%PY%" -u scripts\check\check_u_pc.py > results\logs\u3_check.txt 2>&1
set "RC=%errorlevel%"
powershell -NoProfile -Command "Get-Content -Tail 4 -Encoding UTF8 'results\logs\u3_check.txt'"
if not "%RC%"=="0" (echo Перевірку не пройдено — розрахунок не запущено. Надішліть results\logs\u3_check.txt & goto :eof)
echo Бази волатильності h = 42, 63, орієнтовно 1-3 хв...
"%PY%" -u scripts\uni\run_u_base.py >> results\logs\u3_base.txt 2>&1
set "RC=%errorlevel%"
powershell -NoProfile -Command "Get-Content -Tail 2 -Encoding UTF8 'results\logs\u3_base.txt'"
if not "%RC%"=="0" (echo Помилка в базах — розрахунок не запущено. Надішліть results\logs\u3_base.txt і results\u3\base\errors.txt & goto :eof)
start "U3 SPX" cmd /c ""%PY%" -u scripts\uni\run_u_window.py --window cpu --asset SPX >> results\logs\u3_ml_SPX.txt 2>&1"
start "U3 BTC" cmd /c ""%PY%" -u scripts\uni\run_u_window.py --window cpu --asset BTC >> results\logs\u3_ml_BTC.txt 2>&1"
start "U3 BRENT" cmd /c ""%PY%" -u scripts\uni\run_u_window.py --window cpu --asset BRENT >> results\logs\u3_ml_BRENT.txt 2>&1"
start "U3 DL" cmd /c ""%PY%" -u scripts\uni\run_u_window.py --window gpu >> results\logs\u3_dl.txt 2>&1"
echo Запущено 4 вікна. Процесор (U3 SPX, U3 BTC, U3 BRENT): класичні моделі напряму і волатильності разом з абляцією, орієнтовно 20-25 год (SPX — найдовше).
echo GPU (U3 DL): близько 89 год — напрям h = 14 (близько 21 год), волатильність h = 42, 63 (10 год), напрям h = 5, 21 (30 год), напрям h = 42, 63 (30 год).
echo Журнали — results\logs\u3_*.txt; стан — run_pc.bat u3_status. Закриття вікна зупиняє розрахунок у ньому; повторний run_pc.bat u3 продовжує з місця зупинки (вікно, що ще працює, другий раз не запускається).
goto :eof
:u3_status
for %%f in (results\logs\u3_*.txt) do (echo ==== %%f & powershell -NoProfile -Command "Get-Content -Tail 2 -Encoding UTF8 '%%f'")
"%PY%" scripts\uni\u_status.py
goto :eof
