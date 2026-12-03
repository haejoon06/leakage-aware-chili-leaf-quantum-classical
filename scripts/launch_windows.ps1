param([string]$Stage = 'all')
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = if ($env:CONDA_PREFIX) { Join-Path $env:CONDA_PREFIX 'python.exe' } else { 'python' }
$LogDir = Join-Path $ProjectRoot 'artifacts\reproduction'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Args = @('-u', (Join-Path $PSScriptRoot 'run_pipeline.py'), '--stage', $Stage, '--resume')
$Process = Start-Process -FilePath $Python -ArgumentList $Args -WorkingDirectory $ProjectRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $LogDir 'stdout.log') -RedirectStandardError (Join-Path $LogDir 'stderr.log') -PassThru
Write-Output "Pipeline started with PID $($Process.Id). It runs independently; no monitoring is required."
