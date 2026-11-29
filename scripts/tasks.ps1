# RingGuard tasks for Windows PowerShell (same targets as the Makefile).
# Usage:  .\scripts\tasks.ps1 demo
param([Parameter(Position = 0)][string]$Target = "help")

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }

function Invoke-Py([string[]]$PyArgs) {
    & $Py @PyArgs
    if ($LASTEXITCODE -ne 0) { throw "failed: python $($PyArgs -join ' ')" }
}

switch ($Target) {
    "setup" {
        if (-not (Test-Path ".venv")) { python -m venv .venv }
        $script:Py = ".venv\Scripts\python.exe"
        Invoke-Py @("-m", "pip", "install", "--upgrade", "pip")
        Invoke-Py @("-m", "pip", "install", "-r", "requirements-dev.txt")
    }
    "lint" { Invoke-Py @("-m", "ruff", "check", ".") }
    "test" { Invoke-Py @("-m", "pytest", "-q") }
    "pipeline" { Invoke-Py @("-m", "src.pipeline") }
    "eval" {
        Invoke-Py @("-m", "src.report_model_risk")
        Invoke-Py @("-m", "src.adversarial")
        Invoke-Py @("-m", "src.report_readme")
    }
    "readme" { Invoke-Py @("-m", "src.report_readme") }
    "readme-check" { Invoke-Py @("-m", "src.report_readme", "--check") }
    "demo" {
        & $PSCommandPath pipeline
        & $PSCommandPath eval
        Write-Host "Demo data ready. Start the API with '.\scripts\tasks.ps1 api' and the dashboard with '.\scripts\tasks.ps1 dashboard'."
    }
    "api" { Invoke-Py @("-m", "uvicorn", "app.api:app", "--port", "8000") }
    "dashboard" { Invoke-Py @("-m", "streamlit", "run", "app/dashboard.py") }
    "clean" {
        Remove-Item -Force -ErrorAction SilentlyContinue data\*.parquet, data\*.json, data\*.txt, data\*.db
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue models
    }
    default { Write-Host "Targets: setup lint test pipeline eval readme readme-check demo api dashboard clean" }
}
