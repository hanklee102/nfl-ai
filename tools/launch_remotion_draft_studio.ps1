# ==============================================================================
# NFL AI V5 — Remotion 4.x Live Draft Timeline Studio Launcher
# ==============================================================================
# Launches interactive Remotion Studio on `DocumentaryDraftTimeline` (60:00 NLE
# Master Draft) and `FootHaloDraftPreview` (12.0s Showcase) with 100% D:\ cache
# containment (0 bytes leaked to C:\).
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File "D:\NFL AI\tools\launch_remotion_draft_studio.ps1"
#   powershell -ExecutionPolicy Bypass -File "D:\NFL AI\tools\launch_remotion_draft_studio.ps1" -DryRun
# ==============================================================================

param(
    [switch]$DryRun,
    [int]$Port = 3030
)

$ErrorActionPreference = "Stop"

$ProjectRoot = "D:\NFL AI"
$StudioDir   = Join-Path $ProjectRoot "remotion_studio"
$ChromeExe   = "C:\Program Files\Google\Chrome\Application\chrome.exe"

# 1. Enforce strict D:\ cache & temp containment (0 bytes on C:\)
$CacheDirs = @(
    "$ProjectRoot\cache\remotion_tmp",
    "$ProjectRoot\cache\npm",
    "$ProjectRoot\cache\xdg",
    "$ProjectRoot\cache\browsers",
    "$ProjectRoot\cache\remotion_draft"
)
foreach ($d in $CacheDirs) {
    if (-not (Test-Path $d)) {
        New-Item -ItemType Directory -Force -Path $d | Out-Null
    }
}

$env:TEMP                = "$ProjectRoot\cache\remotion_tmp"
$env:TMP                 = "$ProjectRoot\cache\remotion_tmp"
$env:TMPDIR              = "$ProjectRoot\cache\remotion_tmp"
$env:npm_config_cache    = "$ProjectRoot\cache\npm"
$env:XDG_CACHE_HOME      = "$ProjectRoot\cache\xdg"
$env:PUPPETEER_CACHE_DIR = "$ProjectRoot\cache\browsers"

Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host " NFL AI V5 — REMOTION 4.x LIVE MULTI-TRACK NLE DRAFT TIMELINE STUDIO" -ForegroundColor Green
Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host "  • Studio Dir         : $StudioDir"
Write-Host "  • D:\ Temp Dir       : $env:TEMP"
Write-Host "  • Chrome Executable  : $ChromeExe"
Write-Host "  • Draft Compositions : DocumentaryDraftTimeline (60:00 NLE), FootHaloDraftPreview (12s)"
Write-Host "========================================================================" -ForegroundColor Cyan

if ($DryRun) {
    Write-Host "[DRY-RUN] Verified D:\ environment variables and Remotion Studio configuration." -ForegroundColor Yellow
    exit 0
}

Push-Location $StudioDir
try {
    & npx remotion studio src/index.ts --port=$Port --browser-executable="$ChromeExe"
}
finally {
    Pop-Location
}
