#!/usr/bin/env pwsh
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "[1/6] Running repository lint (no middle dot / em-dash)..." -ForegroundColor Cyan
$LASTEXITCODE = 0
& "$Root\scripts\lint.ps1"
if ($LASTEXITCODE -ne 0) { throw "lint.ps1 failed with exit code $LASTEXITCODE" }

Write-Host "[2/6] Building 64-bit release workspace (dmit-core, dmit-tsf, dmit-workbench)..." -ForegroundColor Cyan
cargo build --release --workspace
if ($LASTEXITCODE -ne 0) { throw "cargo build x64 failed with exit code $LASTEXITCODE" }

Write-Host "[3/6] Building 32-bit WOW64 TSF DLL (dmit_tsf_x86.dll for 32-bit apps like WXWork)..." -ForegroundColor Cyan
$installedTargets = rustup target list --installed
if (-not ($installedTargets | Where-Object { $_.Trim() -eq "i686-pc-windows-gnullvm" })) {
    rustup target add i686-pc-windows-gnullvm
    if ($LASTEXITCODE -ne 0) { throw "rustup target add i686-pc-windows-gnullvm failed" }
}

$llvmMingwBin = $null
if ($env:DMIT_LLVM_MINGW_BIN -and (Test-Path (Join-Path $env:DMIT_LLVM_MINGW_BIN "i686-w64-mingw32-clang.exe"))) {
    $llvmMingwBin = $env:DMIT_LLVM_MINGW_BIN
} elseif (Get-Command "i686-w64-mingw32-clang.exe" -ErrorAction SilentlyContinue) {
    $llvmMingwBin = Split-Path -Parent (Get-Command "i686-w64-mingw32-clang.exe").Source
} else {
    $toolchainsDir = Join-Path $Root "target\toolchains"
    $llvmDir = Join-Path $toolchainsDir "llvm-mingw-20261117-ucrt-x86_64"
    $llvmBinCand = Join-Path $llvmDir "bin"
    if (-not (Test-Path (Join-Path $llvmBinCand "i686-w64-mingw32-clang.exe"))) {
        New-Item -ItemType Directory -Force -Path $toolchainsDir | Out-Null
        $zipName = "llvm-mingw-20261117-ucrt-x86_64.zip"
        $zipPath = Join-Path $toolchainsDir $zipName
        $zipUrl = "https://github.com/mstorsjo/llvm-mingw/releases/download/20261117/$zipName"
        $expectedSha = "4d002e330a0f703625aa5ccbc37e96f8f824413e163bfc7336774aabd2c3a412"

        $needDownload = $true
        if (Test-Path $zipPath) {
            $curSha = (Get-FileHash $zipPath -Algorithm SHA256).Hash.ToLower()
            if ($curSha -eq $expectedSha) { $needDownload = $false }
        }
        if ($needDownload) {
            Write-Host "Downloading cached llvm-mingw-20261117-ucrt-x86_64 toolchain into target/toolchains..." -ForegroundColor Yellow
            if (Get-Command aria2c -ErrorAction SilentlyContinue) {
                aria2c -x 8 -s 8 --allow-overwrite=true -d $toolchainsDir -o $zipName $zipUrl
                if ($LASTEXITCODE -ne 0) { throw "aria2c download of llvm-mingw failed" }
            } else {
                Invoke-WebRequest -Uri $zipUrl -OutFile $zipPath -UseBasicParsing
            }
        }
        $actualSha = (Get-FileHash $zipPath -Algorithm SHA256).Hash.ToLower()
        if ($actualSha -ne $expectedSha) {
            throw "SHA-256 mismatch for $zipName (got $actualSha, expected $expectedSha)"
        }
        Write-Host "Extracting llvm-mingw-20261117-ucrt-x86_64..." -ForegroundColor Yellow
        if (Get-Command 7z -ErrorAction SilentlyContinue) {
            7z x -y "-o$toolchainsDir" $zipPath | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "7z extraction of llvm-mingw failed" }
        } else {
            Expand-Archive -Path $zipPath -DestinationPath $toolchainsDir -Force
        }
        if (-not (Test-Path (Join-Path $llvmBinCand "i686-w64-mingw32-clang.exe"))) {
            throw "i686-w64-mingw32-clang.exe missing after extraction"
        }
        Remove-Item $zipPath -Force -ErrorAction SilentlyContinue
    }
    $llvmMingwBin = $llvmBinCand
}

$x86TestExes = @()
$origPath = $env:PATH
$origCInc = $env:C_INCLUDE_PATH
$origCppInc = $env:CPLUS_INCLUDE_PATH
try {
    $env:PATH = "$llvmMingwBin;$origPath"
    $env:C_INCLUDE_PATH = $null
    $env:CPLUS_INCLUDE_PATH = $null

    cargo build --release --target i686-pc-windows-gnullvm -p dmit-tsf
    if ($LASTEXITCODE -ne 0) { throw "cargo build i686-pc-windows-gnullvm dmit-tsf failed with exit code $LASTEXITCODE" }
    Copy-Item "$Root\target\i686-pc-windows-gnullvm\release\dmit_tsf.dll" "$Root\target\release\dmit_tsf_x86.dll" -Force

    $x86TestJson = cargo test --release --target i686-pc-windows-gnullvm -p dmit-tsf --no-run --message-format=json
    if ($LASTEXITCODE -ne 0) { throw "cargo test --no-run i686-pc-windows-gnullvm failed with exit code $LASTEXITCODE" }
    foreach ($line in $x86TestJson) {
        if ($line -and $line.StartsWith("{")) {
            $msg = $line | ConvertFrom-Json
            if ($msg.reason -eq "compiler-artifact" -and $msg.executable -and $msg.profile.test -eq $true) {
                $x86TestExes += $msg.executable
            }
        }
    }
    if ($x86TestExes.Count -eq 0) { throw "No 32-bit dmit-tsf test executables were produced" }
} finally {
    $env:PATH = $origPath
    $env:C_INCLUDE_PATH = $origCInc
    $env:CPLUS_INCLUDE_PATH = $origCppInc
}

Write-Host "[4/6] Running full production test suite (x64 workspace + clean-PATH 32-bit WOW64 + verify-production)..." -ForegroundColor Cyan
cargo test --release --workspace
if ($LASTEXITCODE -ne 0) { throw "cargo test x64 failed with exit code $LASTEXITCODE" }
foreach ($exe in $x86TestExes) {
    Write-Host "Running 32-bit WOW64 test binary (clean system PATH): $(Split-Path -Leaf $exe)" -ForegroundColor Cyan
    & $exe
    if ($LASTEXITCODE -ne 0) { throw "32-bit WOW64 test binary $exe failed with exit code $LASTEXITCODE" }
}
.\target\release\dmit-workbench.exe --verify-production
if ($LASTEXITCODE -ne 0) { throw "dmit-workbench --verify-production failed with exit code $LASTEXITCODE" }

Write-Host "[5/6] Compiling Inno Setup 6 x64+WOW64 installer..." -ForegroundColor Cyan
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
if ($LASTEXITCODE -ne 0) { throw "ISCC failed with exit code $LASTEXITCODE" }

Write-Host "[6/6] Generating SHA-256 checksum..." -ForegroundColor Cyan
$setupExe = Get-ChildItem "$Root\dist\dmit_*_x64-setup.exe" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$hash = (Get-FileHash $setupExe.FullName -Algorithm SHA256).Hash.ToLower()
"$hash  $($setupExe.Name)" | Set-Content -Path "$($setupExe.FullName).sha256" -Encoding ascii
Write-Host "Built: $($setupExe.FullName) ($([math]::Round($setupExe.Length/1MB, 2)) MB)" -ForegroundColor Green
Write-Host "SHA256: $hash" -ForegroundColor Green
