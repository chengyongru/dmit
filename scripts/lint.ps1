#!/usr/bin/env pwsh
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Forbidden = @(
    @{ Char = [char]0x00B7; Name = "U+00B7 middle dot" },
    @{ Char = [char]0x2014; Name = "U+2014 em-dash" }
)
$SkipDirs = @(".git", "target", "dist", "__pycache__", ".venv")
$SkipFiles = @("LICENSE")
$SkipExts = @(".bin", ".exe", ".dll", ".pdb", ".png", ".bmp", ".ico", ".zip")

$violations = New-Object System.Collections.Generic.List[string]
Get-ChildItem -Path $Root -Recurse -File | ForEach-Object {
    $full = $_.FullName
    $rel = $full.Substring($Root.Length).TrimStart('\', '/')
    if ($SkipFiles -contains $rel) { return }
    $parts = $rel -split '[\\/]'
    foreach ($p in $parts) {
        if ($SkipDirs -contains $p) { return }
    }
    if ($SkipExts -contains $_.Extension.ToLowerInvariant()) { return }

    $lines = Get-Content -Path $full -Encoding UTF8 -ErrorAction SilentlyContinue
    if (-not $lines) { return }
    for ($i = 0; $i -lt $lines.Count; $i++) {
        $line = $lines[$i]
        foreach ($f in $Forbidden) {
            $col = $line.IndexOf($f.Char)
            if ($col -ge 0) {
                $violations.Add("${rel}:$($i + 1):$($col + 1): forbidden $($f.Name)")
            }
        }
    }
}

if ($violations.Count -gt 0) {
    Write-Error ("Lint failed: forbidden characters found:`n" + ($violations -join "`n"))
    exit 1
}

Write-Host "[DMIT Lint] PASS: zero forbidden U+00B7 / U+2014 characters across repository." -ForegroundColor Green
