$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "Starting Zyntric AI & Zyntric Console on http://127.0.0.1:5000 ..."
Write-Host "Chat UI:         http://127.0.0.1:5000/"
Write-Host "Zyntric Console: http://127.0.0.1:5000/admin"
python app.py
