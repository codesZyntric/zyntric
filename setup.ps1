$ErrorActionPreference = "Stop"
$rootDir = $PSScriptRoot
Set-Location $rootDir

Write-Host "=== Zyntric Setup (Windows PowerShell) ==="

python --version
python -m pip install -r requirements.txt

$envFile = Join-Path $rootDir ".env"
$exampleFile = Join-Path $rootDir ".env.example"

if (-not (Test-Path $envFile)) {
    Copy-Item $exampleFile $envFile
    $secretKey = python -c "import secrets; print(secrets.token_hex(32))"
    $adminPass = Read-Host "Enter an initial Zyntric Console admin password (min 8 chars)" -AsSecureString
    $plainPass = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($adminPass))
    if ($plainPass.Length -lt 8) {
        throw "Admin password must be at least 8 characters."
    }
    $passHash = python -c "from werkzeug.security import generate_password_hash; import sys; print(generate_password_hash(sys.argv[1]))" $plainPass

    $content = Get-Content $envFile -Raw
    $content = $content -replace "(?m)^SECRET_KEY=.*$", "SECRET_KEY=$secretKey"
    $content = $content -replace "(?m)^ADMIN_PASSWORD_HASH=.*$", "ADMIN_PASSWORD_HASH=$passHash"
    Set-Content -Path $envFile -Value $content -NoNewline
    Write-Host "Created .env with generated SECRET_KEY and ADMIN_PASSWORD_HASH."
} else {
    Write-Host "Preserving existing .env file."
}

New-Item -ItemType Directory -Force (Join-Path $rootDir "instance") | Out-Null
New-Item -ItemType Directory -Force (Join-Path $rootDir "uploads") | Out-Null
New-Item -ItemType Directory -Force (Join-Path $rootDir "sample_documents") | Out-Null

python -c "from app import create_app; create_app()"
Write-Host "Zyntric database initialized. Run .\start.ps1 to launch Zyntric."
