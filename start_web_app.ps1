# Multi-Lingual Fake News Detector - Web App Launcher
# This script starts the Flask web server and opens the browser

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Multi-Lingual Fake News Detector - Web Application" -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Starting Flask web server..." -ForegroundColor Green
Write-Host ""
Write-Host "The model will load automatically (may take 30 seconds)"
Write-Host ""
Write-Host "Opening browser at: http://localhost:5000" -ForegroundColor Cyan
Write-Host ""
Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# Start Flask in background
$job = Start-Job -ScriptBlock {
    Set-Location $using:PWD
    python app.py
}

# Wait a bit for server to start
Start-Sleep -Seconds 3

# Open browser
Start-Process "http://localhost:5000"

# Wait for user to stop
Write-Host "Web application is running!" -ForegroundColor Green
Write-Host "Press any key to stop the server..." -ForegroundColor Yellow
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")

# Stop the Flask server
Stop-Job -Job $job
Remove-Job -Job $job

Write-Host ""
Write-Host "Server stopped." -ForegroundColor Red
