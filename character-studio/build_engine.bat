@echo off
rem Builds the Rust engine (crates\sculta-image) and copies it to character-studio\bin.
rem Needs Rust: https://rustup.rs  (close Character Studio first, it holds the DLL open)
setlocal
set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
cargo build --release -p sculta-image --manifest-path "%~dp0..\Cargo.toml" || exit /b 1
if not exist "%~dp0bin" mkdir "%~dp0bin"
copy /y "%~dp0..\target\release\sculta_image.dll" "%~dp0bin\" >nul || exit /b 1
echo Engine ready: %~dp0bin\sculta_image.dll
