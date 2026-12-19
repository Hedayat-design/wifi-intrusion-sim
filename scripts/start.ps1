<#
  Start the whole system WITHOUT Docker: MQTT broker (pure Python, amqtt), scenario engine,
  inference service and dashboard. Each runs as a hidden background process; logs go to logs\.

    .\start.cmd                            # everything on this PC, opens http://localhost:8000
    .\start.cmd -Lan                       # dashboard and broker reachable from other PCs on the network
    .\start.cmd -BrokerHost 192.168.1.20   # use a broker on another PC (MQTT_HOST); no local broker
    .\stop.cmd                             # stop everything this script started

  If a broker (e.g. mosquitto) is already listening on port 1883, it is used instead of starting amqtt.
#>
param([string]$BrokerHost = "", [switch]$Lan, [switch]$NoBrowser)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "No .venv found. Run .\setup.cmd first." }
$logs = Join-Path $Root "logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$pidFile = Join-Path $logs "pids.json"

if (Test-Path $pidFile) {
    $old = Get-Content $pidFile -Raw | ConvertFrom-Json
    $alive = @($old.PSObject.Properties | Where-Object { Get-Process -Id $_.Value -ErrorAction SilentlyContinue })
    if ($alive) { Write-Host ("The system is already running (" + (($alive | ForEach-Object Name) -join ", ") + "). Run .\stop.cmd first."); exit 1 }
}
foreach ($f in "models\rf_baseline.joblib", "models\cnn_bilstm.pt", "data\replay\manifest.json") {
    if (-not (Test-Path $f)) { Write-Warning "Missing $f : copy it from the training PC (see README)." }
}

function Start-Part($name, $exe, $argList) {
    $opt = @{ FilePath = $exe; WorkingDirectory = $Root; WindowStyle = "Hidden"; PassThru = $true
              RedirectStandardOutput = (Join-Path $logs "$name.log"); RedirectStandardError = (Join-Path $logs "$name.err.log") }
    if ($argList.Count -gt 0) { $opt.ArgumentList = $argList }
    $p = Start-Process @opt
    Write-Host ("  {0,-10} started (process {1})" -f $name, $p.Id)
    return $p.Id
}
function Test-Port($port) {
    return [bool](Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)
}

$pids = [ordered]@{}
Write-Host "Starting the intrusion detection system ..."
if ($BrokerHost) {
    $env:MQTT_HOST = $BrokerHost
    Write-Host "  broker     using $($BrokerHost):1883"
} else {
    $env:MQTT_HOST = "localhost"
    if (Test-Port 1883) {
        Write-Host "  broker     port 1883 already in use: using the broker that is running"
    } else {
        $amqtt = Join-Path $Root ".venv\Scripts\amqtt.exe"
        if (-not (Test-Path $amqtt)) { throw "The MQTT broker (amqtt) is not installed. Run .\setup.cmd again." }
        $pids.broker = Start-Part "broker" $amqtt @()
        for ($i = 0; $i -lt 30 -and -not (Test-Port 1883); $i++) { Start-Sleep -Milliseconds 300 }
    }
}
$pids.engine = Start-Part "engine" $py @("-u", "simulation\scenario_engine.py")
$pids.inference = Start-Part "inference" $py @("-u", "inference\service.py")
$bind = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }
$pids.dashboard = Start-Part "dashboard" $py @("-m", "uvicorn", "--app-dir", "dashboard", "server:app", "--host", $bind, "--port", "8000")
$pids | ConvertTo-Json | Set-Content $pidFile -Encoding utf8

$ok = $false
for ($i = 0; $i -lt 40; $i++) {
    try { Invoke-RestMethod http://127.0.0.1:8000/api/config -TimeoutSec 2 | Out-Null; $ok = $true; break } catch { Start-Sleep -Milliseconds 500 }
}
if (-not $ok) { Write-Warning "Dashboard did not answer yet. Check logs\dashboard.err.log"; exit 1 }
Write-Host "`nDashboard: http://localhost:8000" -ForegroundColor Green
if ($Lan) {
    $ip = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } | Select-Object -First 1).IPAddress
    Write-Host "From another PC: http://$($ip):8000   (broker for a real ESP32 / other PCs: $($ip):1883). Windows may ask to allow Python through the firewall."
}
Write-Host "The inference service needs about 20 s to load the models before the first decision appears."
Write-Host "Logs: logs\   Stop: .\stop.cmd"
if (-not $NoBrowser) { Start-Process "http://localhost:8000" }
