@echo off
REM One-time:  C:\msys64\usr\bin\bash.exe -lc "pacman -S --needed --noconfirm mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-opencl-headers mingw-w64-ucrt-x86_64-opencl-icd"
set PATH=C:\msys64\ucrt64\bin;%PATH%
g++ -O2 transpose_opencl.cpp -o transpose_opencl.exe -lOpenCL || exit /b 1
transpose_opencl.exe > results_bonus.csv
python plot_bonus.py
