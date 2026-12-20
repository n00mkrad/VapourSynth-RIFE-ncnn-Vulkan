@echo off
setlocal EnableDelayedExpansion

if not defined VSCMD_VER (
    echo Initializing MS Build Tools...
    call :find_vcvars
    if errorlevel 1 goto failed
    call "!vcvars_path!" x64
    if errorlevel 1 goto failed
) else (
    echo MS Build Tools environment already initialized.
)

call :build_variant current "%~dp0build" rifemv.dll
if errorlevel 1 goto failed

call :build_variant stable "%~dp0build_stable" rifemv_stable.dll
if errorlevel 1 goto failed

echo Done.
endlocal
exit /b 0

:find_vcvars
if exist "%ProgramFiles%\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvarsall.bat" (
    set "vcvars_path=%ProgramFiles%\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvarsall.bat"
    exit /b 0
)

set "vswhere_path=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "!vswhere_path!" (
    for /f "usebackq tokens=*" %%I in (`"!vswhere_path!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "vs_install_path=%%I"
    if defined vs_install_path (
        set "vcvars_path=!vs_install_path!\VC\Auxiliary\Build\vcvarsall.bat"
        if exist "!vcvars_path!" exit /b 0
    )
)

if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" (
    set "vcvars_path=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat"
    exit /b 0
)

echo Error: A Visual Studio C++ build environment was not found.
exit /b 1

:build_variant
set "variant_name=%~1"
set "build_dir=%~2"
set "dll_name=%~3"

echo Configuring %variant_name% NCNN variant: %build_dir%
if exist "%build_dir%\build.ninja" (
    call :run_meson setup "%build_dir%" --reconfigure "-Dncnn_variant=%variant_name%"
) else (
    call :run_meson setup "%build_dir%" "-Dncnn_variant=%variant_name%"
)
if errorlevel 1 exit /b %errorlevel%

echo Compiling %variant_name% NCNN variant...
ninja -C "%build_dir%"
if errorlevel 1 exit /b %errorlevel%

if not exist "%build_dir%\%dll_name%" (
    echo Error: %dll_name% was not produced in %build_dir%.
    exit /b 1
)

for %%F in ("%build_dir%\%dll_name%") do (
    echo File: %%~fF
    echo Size: %%~zF bytes
)
exit /b 0

:run_meson
where meson >nul 2>nul
if errorlevel 1 goto python_meson

meson %*
exit /b %errorlevel%

:python_meson
python -m mesonbuild.mesonmain %*
exit /b %errorlevel%

:failed
set "build_result=%errorlevel%"
echo Build failed with ERRORLEVEL %build_result%.
endlocal
exit /b %build_result%
