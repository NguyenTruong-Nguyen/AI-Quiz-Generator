
$ErrorActionPreference = "Stop"

# ============================================================
# AI QUIZ GENERATOR - UNIFIED DEMO LAUNCHER
# ============================================================

$ProjectRoot = $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$BackendDir = Join-Path $ProjectRoot "backend"
$FrontendDir = Join-Path $ProjectRoot "frontend"
$ModelDir = Join-Path $ProjectRoot "vit5_checkpoint"
$LogDir = Join-Path $ProjectRoot "logs"

$BackendProcess = $null
$FrontendProcess = $null

$BackendStartedByLauncher = $false
$FrontendStartedByLauncher = $false

$ExitCode = 0

# ============================================================
# HELPER FUNCTIONS
# ============================================================

function Get-ExistingServiceProcess {
    param(
        [int]$Port,
        [string]$ExpectedPython,
        [string]$ExpectedCommand,
        [string]$ServiceName
    )

    $listeners = @(
        Get-NetTCPConnection -LocalPort $Port -State Listen `
            -ErrorAction SilentlyContinue
    )

    if ($listeners.Count -eq 0) {
        return $null
    }

    $ownerIds = @(
        $listeners |
            Select-Object -ExpandProperty OwningProcess -Unique
    )

    if ($ownerIds.Count -ne 1) {
        throw "Port $Port co nhieu tien trinh lang nghe. Khong the xac dinh $ServiceName an toan."
    }

    $ownerPid = [int]$ownerIds[0]

    $processInfo = Get-CimInstance Win32_Process `
        -Filter "ProcessId = $ownerPid"

    if ($null -eq $processInfo) {
        throw "Khong the lay thong tin PID $ownerPid tren port $Port."
    }

    $actualPython = $processInfo.ExecutablePath
    $actualCommand = $processInfo.CommandLine

    $samePython = (
        -not [string]::IsNullOrWhiteSpace($actualPython) -and
        [string]::Equals(
            $actualPython,
            $ExpectedPython,
            [System.StringComparison]::OrdinalIgnoreCase
        )
    )

    $sameCommand = (
        -not [string]::IsNullOrWhiteSpace($actualCommand) -and
        $actualCommand -match $ExpectedCommand
    )

    if (-not ($samePython -and $sameCommand)) {
        throw @"
Port $Port dang duoc su dung boi tien trinh khong duoc nhan dien la $ServiceName.
PID: $ownerPid
Khong tu dong dung tien trinh nay.
"@
    }

    Write-Host "$ServiceName already running. Reusing PID $ownerPid." `
        -ForegroundColor Green

    return Get-Process -Id $ownerPid
}

function Wait-BackendReady {
    param(
        [System.Diagnostics.Process]$Process,
        [int]$TimeoutSeconds = 180
    )

    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)

    while ((Get-Date) -lt $deadline) {
        $Process.Refresh()

        if ($Process.HasExited) {
            throw "Backend da dung. Kiem tra logs\backend-error.log"
        }

        try {
            $health = Invoke-RestMethod `
                -Uri "http://127.0.0.1:8000/health" `
                -TimeoutSec 3

            if ($health.status -eq "ok" -and $health.mode -eq "model") {
                return $true
            }
        }
        catch {
            # Backend chua san sang, tiep tuc cho.
        }

        Start-Sleep -Seconds 2
    }

    throw "Backend khong san sang sau $TimeoutSeconds giay."
}

function Wait-FrontendReady {
    param(
        [System.Diagnostics.Process]$Process,
        [int]$TimeoutSeconds = 60
    )

    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)

    while ((Get-Date) -lt $deadline) {
        $Process.Refresh()

        if ($Process.HasExited) {
            throw "Frontend da dung. Kiem tra logs\frontend-error.log"
        }

        try {
            $response = Invoke-WebRequest `
                -Uri "http://127.0.0.1:8501/_stcore/health" `
                -UseBasicParsing `
                -TimeoutSec 3

            if ($response.StatusCode -eq 200) {
                return $true
            }
        }
        catch {
            # Frontend chua san sang, tiep tuc cho.
        }

        Start-Sleep -Seconds 2
    }

    throw "Frontend khong san sang sau $TimeoutSeconds giay."
}

# ============================================================
# MAIN
# ============================================================

try {
    Write-Host "`n========== AI QUIZ GENERATOR ==========" `
        -ForegroundColor Cyan

    # --------------------------------------------------------
    # 1. CHECK PROJECT
    # --------------------------------------------------------

    if (-not (Test-Path $Python)) {
        throw "Khong tim thay Python environment: $Python"
    }

    if (-not (Test-Path (Join-Path $ModelDir "config.json"))) {
        throw "Checkpoint ViT5 khong hop le: $ModelDir"
    }

    if (-not (Test-Path (Join-Path $BackendDir "app\main.py"))) {
        throw "Khong tim thay Backend application."
    }

    if (-not (Test-Path (Join-Path $FrontendDir "app.py"))) {
        throw "Khong tim thay Frontend application."
    }

    New-Item -ItemType Directory -Path $LogDir -Force |
        Out-Null

    # --------------------------------------------------------
    # 2. CONFIGURE ENVIRONMENT FOR NEW PROCESSES
    # --------------------------------------------------------

    $env:MODEL_DIR = $ModelDir
    $env:DEVICE = "auto"
    $env:API_URL = "http://127.0.0.1:8000"

    $env:PYTHONUTF8 = "1"
    $env:PYTHONIOENCODING = "utf-8"
    $env:PYTHONUNBUFFERED = "1"

    # --------------------------------------------------------
    # 3. BACKEND
    # --------------------------------------------------------

    Write-Host "`n[1/3] Checking Backend..." `
        -ForegroundColor Yellow

    $BackendProcess = Get-ExistingServiceProcess `
        -Port 8000 `
        -ExpectedPython $Python `
        -ExpectedCommand '(?i)-m\s+uvicorn\s+app\.main:app' `
        -ServiceName "Backend"

    if ($null -eq $BackendProcess) {
        Write-Host "Starting Backend..." -ForegroundColor Yellow

        $BackendProcess = Start-Process `
            -FilePath $Python `
            -ArgumentList @(
                "-m", "uvicorn", "app.main:app",
                "--host", "127.0.0.1",
                "--port", "8000"
            ) `
            -WorkingDirectory $BackendDir `
            -PassThru `
            -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $LogDir "backend.log") `
            -RedirectStandardError (Join-Path $LogDir "backend-error.log")

        $BackendStartedByLauncher = $true
    }

    Wait-BackendReady -Process $BackendProcess |
        Out-Null

    Write-Host "Backend ready. Mode: model" `
        -ForegroundColor Green

    # --------------------------------------------------------
    # 4. FRONTEND
    # --------------------------------------------------------

    Write-Host "`n[2/3] Checking Frontend..." `
        -ForegroundColor Yellow

    $FrontendProcess = Get-ExistingServiceProcess `
        -Port 8501 `
        -ExpectedPython $Python `
        -ExpectedCommand '(?i)-m\s+streamlit\s+run\s+app\.py' `
        -ServiceName "Frontend"

    if ($null -eq $FrontendProcess) {
        Write-Host "Starting Frontend..." -ForegroundColor Yellow

        $FrontendProcess = Start-Process `
            -FilePath $Python `
            -ArgumentList @(
                "-m", "streamlit", "run", "app.py",
                "--server.address", "127.0.0.1",
                "--server.port", "8501",
                "--server.headless", "true"
            ) `
            -WorkingDirectory $FrontendDir `
            -PassThru `
            -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $LogDir "frontend.log") `
            -RedirectStandardError (Join-Path $LogDir "frontend-error.log")

        $FrontendStartedByLauncher = $true
    }

    Wait-FrontendReady -Process $FrontendProcess |
        Out-Null

    Write-Host "Frontend ready." -ForegroundColor Green

    # --------------------------------------------------------
    # 5. OPEN BROWSER
    # --------------------------------------------------------

    Write-Host "`n[3/3] Opening browser..." `
        -ForegroundColor Yellow

    Start-Process "http://127.0.0.1:8501"

    Write-Host "`n========================================" `
        -ForegroundColor Cyan

    Write-Host "AI QUIZ GENERATOR IS RUNNING" `
        -ForegroundColor Green

    Write-Host "Frontend: http://127.0.0.1:8501"
    Write-Host "Backend:  http://127.0.0.1:8000"
    Write-Host "API Docs: http://127.0.0.1:8000/docs"

    Write-Host "`nBackend PID:  $($BackendProcess.Id)"
    Write-Host "Frontend PID: $($FrontendProcess.Id)"

    Write-Host "`nBackend started by launcher: $BackendStartedByLauncher"
    Write-Host "Frontend started by launcher: $FrontendStartedByLauncher"

    Write-Host "`nPress Ctrl+C to stop services started by this launcher."

    Write-Host "========================================"

    # --------------------------------------------------------
    # 6. MONITOR SERVICES
    # --------------------------------------------------------

    while ($true) {
        $BackendProcess.Refresh()
        $FrontendProcess.Refresh()

        if ($BackendProcess.HasExited) {
            throw "Backend da ket thuc bat thuong."
        }

        if ($FrontendProcess.HasExited) {
            throw "Frontend da ket thuc bat thuong."
        }

        Start-Sleep -Seconds 1
    }
}
catch {
    Write-Host "`nERROR: $($_.Exception.Message)" `
        -ForegroundColor Red

    $ExitCode = 1
}
finally {
    Write-Host "`nStopping services started by launcher..." `
        -ForegroundColor Yellow

    $TaskKill = Join-Path $env:SystemRoot "System32\taskkill.exe"

    $servicesToStop = @(
        @{
            Name = "Frontend"
            Process = $FrontendProcess
            Started = $FrontendStartedByLauncher
        },
        @{
            Name = "Backend"
            Process = $BackendProcess
            Started = $BackendStartedByLauncher
        }
    )

    foreach ($service in $servicesToStop) {
        $process = $service.Process

        if ($null -eq $process -or -not $service.Started) {
            continue
        }

        try {
            $process.Refresh()

            if (-not $process.HasExited) {
                Write-Host "Stopping $($service.Name), PID $($process.Id)..."

                & $TaskKill /PID $process.Id /T /F 2>&1 |
                    Out-Null
            }
        }
        catch {
            Write-Warning "Could not stop $($service.Name): $($_.Exception.Message)"
        }
    }

    Write-Host "Launcher stopped." -ForegroundColor Cyan
}

if ($ExitCode -ne 0) {
    exit $ExitCode
}
