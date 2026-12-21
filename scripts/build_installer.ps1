#!/usr/bin/env pwsh
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "[1/5] Running repository lint (no middle dot / em-dash)..." -ForegroundColor Cyan
& "$Root\scripts\lint.ps1"

Write-Host "[2/5] Building release binaries (dmit-core, dmit-tsf, dmit-workbench)..." -ForegroundColor Cyan
cargo build --release --workspace

Write-Host "[3/5] Running full production test suite (lint + unit + everyday/extreme + COM DLL)..." -ForegroundColor Cyan
cargo test --release --workspace
.\target\release\dmit-workbench.exe --verify-production

Write-Host "[4/5] Compiling Inno Setup 6 x64 installer..." -ForegroundColor Cyan
$iscc = (Get-Command iscc -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source)
if (-not $iscc) {
    foreach ($cand in @(
        "D:\tools\InnoSetup\ISCC.exe",
        "D:\program\Inno Setup 6\ISCC.exe",
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe",
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
    )) {
        if (Test-Path $cand) { $iscc = $cand; break }
    }
}
if (-not $iscc) { throw "ISCC.exe (Inno Setup 6) not found" }

& $iscc "$Root\installer\dmit.iss"

Write-Host "[5/5] Generating SHA-256 checksum..." -ForegroundColor Cyan
$setupExe = Get-ChildItem "$Root\dist\dmit_*_x64-setup.exe" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$hash = (Get-FileHash $setupExe.FullName -Algorithm SHA256).Hash.ToLower()
"$hash  $($setupExe.Name)" | Set-Content -Path "$($setupExe.FullName).sha256" -Encoding ascii
Write-Host "Built: $($setupExe.FullName) ($([math]::Round($setupExe.Length/1MB, 2)) MB)" -ForegroundColor Green
Write-Host "SHA256: $hash" -ForegroundColor Green
