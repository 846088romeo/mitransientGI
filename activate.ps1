# Script de activación rápida para Mitransient
# Uso: .\activate.ps1

Write-Host "Activando entorno de Python..." -ForegroundColor Cyan
.\.venv\Scripts\Activate.ps1

# Configuración de LLVM para Dr.Jit / Mitsuba 3
$llvmDir = "C:\Program Files\LLVM\bin"
$llvmDll = Join-Path $llvmDir "LLVM-C.dll"

if (-not (Test-Path $llvmDll)) {
    Write-Error "No se encontró LLVM-C.dll en: $llvmDll"
    exit 1
}

# Asignar la ruta explícita a la DLL para DrJit
$env:DRJIT_LIBLLVM_PATH = $llvmDll

# Añadir la carpeta bin al PATH de la sesión para resolver dependencias DLL
if ($env:PATH -notlike "*$llvmDir*") {
    $env:PATH = "$llvmDir;$env:PATH"
}

Write-Host "LLVM y Mitsuba 3 configurados correctamente." -ForegroundColor Yellow
Write-Host "Entorno completamente activado" -ForegroundColor Green
