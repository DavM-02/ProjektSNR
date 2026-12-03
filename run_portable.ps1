$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$ProjectDir = $PSScriptRoot
Set-Location -LiteralPath $ProjectDir

Write-Host "================================================================" -ForegroundColor Cyan
Write-Host " Sterowanie wysokoscia drona - Regulator rozmyty Mamdaniego" -ForegroundColor Cyan
Write-Host " Automatyczny konfigurator i starter przenosny (Windows)" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan

function Test-PythonExe {
    param([string]$ExePath, [string[]]$ExtraArgs = @())
    if (-not $ExePath) { return $false }
    try {
        $out = & $ExePath @ExtraArgs -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
        if ($LASTEXITCODE -eq 0 -and $out -match "^3\.(\d+)$") {
            $minor = [int]$Matches[1]
            if ($minor -ge 9) { return $true }
        }
    } catch {
        return $false
    }
    return $false
}

function Find-SystemPython {
    # 1. Oficjalny Windows Python Launcher (py -3)
    $pyLauncher = Get-Command "py.exe" -ErrorAction SilentlyContinue
    if ($pyLauncher -and (Test-PythonExe $pyLauncher.Source @("-3"))) {
        return @{ Exe = $pyLauncher.Source; Args = @("-3") }
    }

    # 2. python / python3 w zmiennej PATH (z odfiltrowaniem pustego aliasu Microsoft Store 0 B)
    foreach ($cmdName in @("python.exe", "python3.exe")) {
        $cmds = Get-Command $cmdName -All -ErrorAction SilentlyContinue
        foreach ($c in $cmds) {
            if ($c.Source -notlike "*\WindowsApps\*" -and (Test-PythonExe $c.Source)) {
                return @{ Exe = $c.Source; Args = @() }
            }
        }
    }

    # 3. Typowe lokalizacje instalacji Pythona w systemie Windows (gdy nie zaznaczono "Add to PATH")
    $searchPatterns = @(
        "$env:LOCALAPPDATA\Programs\Python\Python3*\python.exe",
        "C:\Program Files\Python3*\python.exe",
        "C:\Python3*\python.exe",
        "$env:USERPROFILE\miniconda3\python.exe",
        "$env:USERPROFILE\anaconda3\python.exe",
        "$env:LOCALAPPDATA\miniconda3\python.exe",
        "$env:LOCALAPPDATA\anaconda3\python.exe",
        "C:\ProgramData\Miniconda3\python.exe",
        "C:\ProgramData\Anaconda3\python.exe"
    )

    $candidates = Get-Item $searchPatterns -ErrorAction SilentlyContinue | Sort-Object FullName -Descending
    foreach ($item in $candidates) {
        if (Test-PythonExe $item.FullName) {
            return @{ Exe = $item.FullName; Args = @() }
        }
    }

    return $null
}

$VenvDir = Join-Path $ProjectDir ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

# Sprawdzenie czy istniejący .venv działa na TYM komputerze (a nie pochodzi z innego PC)
$VenvValid = $false
if (Test-Path -LiteralPath $VenvPython) {
    if (Test-PythonExe $VenvPython) {
        $VenvValid = $true
    } else {
        Write-Host "[!] Wykryto folder .venv utworzony na innym komputerze. Przebudowuje srodowisko..." -ForegroundColor Yellow
        Remove-Item -LiteralPath $VenvDir -Recurse -Force
    }
}

if (-not $VenvValid) {
    $sysPy = Find-SystemPython
    if (-not $sysPy) {
        Write-Host ""
        Write-Host "[BLAD] Nie znaleziono zainstalowanego interpretera Python (wymagany Python 3.9 lub nowszy)." -ForegroundColor Red
        Write-Host "Pobierz i zainstaluj Pythona ze strony: https://www.python.org/downloads/" -ForegroundColor Yellow
        Write-Host "(Lub wpisz w terminalu: winget install Python.Python.3.12)" -ForegroundColor Yellow
        Write-Host ""
        exit 1
    }

    Write-Host "[1/2] Tworzenie lokalnego srodowiska wirtualnego (.venv) przy uzyciu: $($sysPy.Exe)..." -ForegroundColor Green
    $pyArgs = @() + $sysPy.Args + @("-m", "venv", $VenvDir)
    & $sysPy.Exe @pyArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[BLAD] Nie udalo sie utworzyc srodowiska wirtualnego .venv." -ForegroundColor Red
        exit 1
    }
}

# Sprawdzenie czy wymagane pakiety są już zainstalowane w .venv
$depsOk = $false
try {
    & $VenvPython -c "import dash, plotly, numpy, scipy, skfuzzy" 2>$null
    if ($LASTEXITCODE -eq 0) { $depsOk = $true }
} catch {
    $depsOk = $false
}

if (-not $depsOk) {
    Write-Host "[2/2] Instalowanie wymaganych bibliotek z requirements.txt (tylko przy pierwszym uruchomieniu)..." -ForegroundColor Green
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install -r (Join-Path $ProjectDir "requirements.txt")
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[BLAD] Instalacja pakietow nie powiodla sie. Sprawdz polaczenie z internetem." -ForegroundColor Red
        exit 1
    }
}

Write-Host ""
if (-not $env:AUTO_OPEN_BROWSER) {
    $env:AUTO_OPEN_BROWSER = "1"
}
& $VenvPython (Join-Path $ProjectDir "app.py")
