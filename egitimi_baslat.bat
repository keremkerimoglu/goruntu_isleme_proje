@echo off
REM Egitimi sanal ortamla baslatir; cikti ciktilar\egitim_log.txt dosyasinin SONUNA eklenir
REM (onceki egitimlerin kaydi silinmez).
cd /d "%~dp0"
set PYTHONUTF8=1
REM Cikti anlik yazilsin: bilgisayar kapanirsa son satira kadar kayit kalir
set PYTHONUNBUFFERED=1
call .venv\Scripts\activate.bat
echo Egitim basladi: %DATE% %TIME% >> ciktilar\egitim_durum.txt
echo. >> ciktilar\egitim_log.txt
echo ===== Egitim basladi: %DATE% %TIME% ===== >> ciktilar\egitim_log.txt
echo Egitim calisiyor. Bu pencereyi KAPATMAYIN. Ilerleme: ciktilar\egitim_log.txt
python tools\yolo_egit.py %* >> ciktilar\egitim_log.txt 2>&1
echo Egitim bitti: %DATE% %TIME% cikis kodu %ERRORLEVEL% >> ciktilar\egitim_durum.txt
echo Egitim bitti. Sonuc: ciktilar\egitim_raporu\rapor.md
pause
