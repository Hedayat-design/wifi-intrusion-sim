<#
.SYNOPSIS
Packs what the public server needs into one file and (optionally) uploads it over SSH. Run from the repo root:

    .\deploy\make_package.ps1                                   # only make deploy\out\wifi-intrusion-sim.tar.gz
    .\deploy\make_package.ps1 -SshTarget deploy@203.0.113.10    # make it, upload it, unpack it into ~/wifi-intrusion-sim

What goes in: code (simulation, inference, training, dashboard, docker), the trained models, the measured result
tables (reports), and the TEST-split replay folders (data\replay). What stays out: data\raw (the full datasets),
data\processed, uploads, .venv, logs, caches, and dashboard\blender_source (the team's original Blender files and
scripts: not needed to serve the page).

-SshTarget uses this PC's SSH key (ssh / scp from Windows OpenSSH). The script never asks for or stores a password.
After uploading, the server's data/uploads folder and any .env file are left as they are.
#>
param(
    [string]$SshTarget = "",
    [string]$RemoteDir = "wifi-intrusion-sim",
    [int]$Port = 22,
    [string]$IdentityFile = ""     # e.g. -IdentityFile $HOME\Downloads\server.key (default: this PC's normal SSH key)
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

foreach ($need in "models\rf_baseline.joblib", "models\cnn_bilstm.pt", "data\replay\manifest.json") {
    if (-not (Test-Path $need)) { throw "Missing $need - build the models / replay folders first (see README)." }
}
$out = Join-Path $Root "deploy\out"
New-Item -ItemType Directory -Force $out | Out-Null
$pkg = Join-Path $out "wifi-intrusion-sim.tar.gz"

$items = @("simulation", "inference", "training", "dashboard", "docker", "deploy\README.md", "deploy\litespeed",
           "deploy\caddy", "deploy\setup_vm.sh", "models", "reports", "data\replay", "docker-compose.server.yml",
           "docker-compose.caddy.yml", "docker-compose.yml",
           "requirements-local.txt", ".dockerignore", "README.md")
$items = $items | Where-Object { Test-Path $_ }
$excl = @("--exclude=__pycache__", "--exclude=*.pyc", "--exclude=dashboard/blender_source", "--exclude=simulation/data",
          "--exclude=deploy/out", "--exclude=.env", "--exclude=*.log")
Write-Host "Packing $($items.Count) items -> $pkg"
& tar.exe -czf $pkg @excl @($items | ForEach-Object { $_ -replace '\\', '/' })
if ($LASTEXITCODE -ne 0) { throw "tar failed ($LASTEXITCODE)" }
Write-Host ("Package: {0:N1} MB" -f ((Get-Item $pkg).Length / 1MB))

if (-not $SshTarget) {
    Write-Host "Not uploaded. Copy it to the server yourself, or run again with -SshTarget user@server."
    return
}
Write-Host "Uploading to ${SshTarget}:$RemoteDir ..."
$opt = @("-o", "BatchMode=yes") + $(if ($IdentityFile) { @("-i", $IdentityFile) } else { @() })
& ssh -p $Port @opt $SshTarget "mkdir -p '$RemoteDir'"
if ($LASTEXITCODE -ne 0) { throw "SSH login failed. Check that this PC's key is in the server's ~/.ssh/authorized_keys (deploy\README.md, step 2)." }
& scp -P $Port @opt $pkg "${SshTarget}:$RemoteDir/package.tar.gz"
if ($LASTEXITCODE -ne 0) { throw "Upload failed ($LASTEXITCODE)" }
& ssh -p $Port @opt $SshTarget "cd '$RemoteDir' && tar -xzf package.tar.gz && rm package.tar.gz && mkdir -p data/uploads && echo unpacked in `$(pwd)"
if ($LASTEXITCODE -ne 0) { throw "Unpacking on the server failed ($LASTEXITCODE)" }
Write-Host "Done. On the server: cd $RemoteDir && docker compose -f docker-compose.server.yml up -d --build"
