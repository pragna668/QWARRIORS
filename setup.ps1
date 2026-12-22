# setup.ps1 -- run INSIDE the extracted QWARRIORS folder:
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1
$ErrorActionPreference = "Stop"

$ver = (python --version) 2>&1
Write-Host "Detected: $ver"
if ($ver -notmatch "3\.12") {
    Write-Warning "Python 3.12 not detected as default 'python'. Continuing, but 3.12 is the tested target."
}

$dirs = @("dataset","notebooks","classical_ml","quantum_optimization","quantum_ml",
          "hybrid_model","evaluation","backend","frontend","database","models",
          "results","reports")
foreach ($d in $dirs) { New-Item -ItemType Directory -Force -Path $d | Out-Null }

if (-not (Test-Path ".venv")) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-core.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name qwarriors --display-name "Python (QWARRIORS)"
.\.venv\Scripts\python.exe -m pip freeze | Out-File -Encoding ascii requirements-core.lock.txt

Write-Host "`nSetup done. Next:"
Write-Host "  1) Put the PaySim CSV in dataset\PS_20174392719_1491204439457_log.csv"
Write-Host "  2) .\.venv\Scripts\Activate.ps1"
Write-Host "  3) python dataset\prepare_data.py"
Write-Host "  4) python data_utils.py"
