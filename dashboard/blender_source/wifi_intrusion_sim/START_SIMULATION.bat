@echo off
rem Opens the WiFi intrusion simulation in Blender with its script allowed to run.
setlocal
set "BLEND=%~dp0WiFi_Intrusion_Sim.blend"
set "EXE="
for /d %%D in ("%ProgramFiles%\Blender Foundation\Blender *") do (
  if exist "%%D\blender.exe" set "EXE=%%D\blender.exe"
)
if not defined EXE (
  for /f "delims=" %%B in ('where blender 2^>nul') do if not defined EXE set "EXE=%%B"
)
if defined EXE (
  echo Starting "%EXE%"
  start "" "%EXE%" --enable-autoexec "%BLEND%"
) else (
  echo Blender was not found in Program Files. Opening the file with the default program.
  echo If you see "Automatic execution of Python scripts is disabled", click "Allow Execution".
  start "" "%BLEND%"
  pause
)
