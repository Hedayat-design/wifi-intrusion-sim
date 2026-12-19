<#
  One-time setup on a new Windows PC, without Docker.
  Creates .venv in the project folder and installs everything (about 1 GB download, mostly PyTorch).

  Run from the project folder:   .\setup.cmd        (or: powershell -ExecutionPolicy Bypass -File scripts\setup.ps1)
  Needs Python 3.11 or 3.12 from python.org (tick "Add python.exe to PATH"; the "py" launcher is enough).
#>
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if ($Root.Length -gt 60) {
    Write-Warning "The project path is long ($($Root.Length) characters). PyTorch can fail to load from deep folders on Windows. A short path such as C:\Users\<you>\wifi-intrusion-sim is safer."
}

# ---- find Python 3.11 / 3.12
$py = $null
foreach ($v in "3.12", "3.11") {
    try { & py "-$v" -c "import sys" 2>$null; if ($LASTEXITCODE -eq 0) { $py = @("py", "-$v"); break } } catch {}
}
if (-not $py) {
    try {
        $ver = & python -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($ver -in "3.11", "3.12") { $py = @("python") }
    } catch {}
}
if (-not $py) { throw "Python 3.11 or 3.12 not found. Install it from https://www.python.org/downloads/ and run setup again." }
Write-Host "Using Python: $($py -join ' ')"

# ---- virtual environment
$venvPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Host "Creating .venv ..."
    $pyArgs = @($py | Select-Object -Skip 1)
    & $py[0] @pyArgs -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "could not create .venv" }
}
& $venvPy -m pip install --upgrade pip --quiet
Write-Host "Installing packages (requirements-local.txt) ..."
& $venvPy -m pip install -r requirements-local.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
$hasTorch = & $venvPy -c "import importlib.util; print(importlib.util.find_spec('torch') is not None)"
if ($hasTorch -ne "True") {
    Write-Host "Installing PyTorch (CPU build, large download) ..."
    & $venvPy -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw "PyTorch install failed" }
}

# ---- check what the system needs to run
$missing = @()
foreach ($f in "models\rf_baseline.joblib", "models\cnn_bilstm.pt", "data\replay\manifest.json") {
    if (-not (Test-Path (Join-Path $Root $f))) { $missing += $f }
}
& $venvPy -c "import torch, sklearn, paho.mqtt, fastapi, amqtt; print('packages OK: torch', torch.__version__, '| scikit-learn', sklearn.__version__)"
if ($missing) {
    Write-Warning ("Missing: " + ($missing -join ", ") + ". Copy the models\ and data\replay\ folders from the PC that trained the models (or rebuild them: see training\README.md).")
} else {
    Write-Host "`nSetup complete. Start the system with:  .\start.cmd" -ForegroundColor Green
}
