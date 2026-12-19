<#
  Stop everything scripts\start.ps1 started (process ids saved in logs\pids.json).
  Run from the project folder:   .\stop.cmd
#>
$Root = Split-Path -Parent $PSScriptRoot
$pidFile = Join-Path $Root "logs\pids.json"
if (-not (Test-Path $pidFile)) { Write-Host "Nothing to stop (no logs\pids.json)."; exit 0 }
$pids = Get-Content $pidFile -Raw | ConvertFrom-Json
foreach ($p in $pids.PSObject.Properties) {
    if (Get-Process -Id $p.Value -ErrorAction SilentlyContinue) {
        taskkill /PID $p.Value /T /F 2>$null | Out-Null
        Write-Host ("  {0,-10} stopped" -f $p.Name)
    } else {
        Write-Host ("  {0,-10} was not running" -f $p.Name)
    }
}
Remove-Item $pidFile -Force
Write-Host "System stopped."
