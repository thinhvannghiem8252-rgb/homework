# test 01: environment probe, driven by DSH (DeepSeek Harness)
# Purpose: find out what the machine actually has BEFORE asking AI to do anything.
# Observation recorded: `gh` (GitHub CLI) is NOT installed on this machine,
# so the GitHub repo cannot be created automatically -> manual push plan.

$ErrorActionPreference = 'Continue'

Write-Host '=== PowerShell / OS ===' -ForegroundColor Cyan
$PSVersionTable | Select-Object PSVersion, OS, Platform | Format-List

Write-Host '=== Core toolchain ===' -ForegroundColor Cyan
git --version
node --version
npm --version

Write-Host '=== Is GitHub CLI available? ===' -ForegroundColor Cyan
$gh = Get-Command gh -ErrorAction SilentlyContinue
if ($gh) { Write-Host "gh found at: $($gh.Source)" }
else { Write-Host 'gh NOT found -> create the repo in the browser, then push manually.' }

Write-Host '=== DeepSeek Harness home and profile ===' -ForegroundColor Cyan
$home_ = if ($env:DSH_HOME) { $env:DSH_HOME } else { Join-Path $env:USERPROFILE '.dsh' }
Write-Host "DSH home: $home_"
Get-ChildItem $home_ -Force -ErrorAction SilentlyContinue | Select-Object Name | Format-Table -AutoSize
Get-ChildItem (Join-Path $home_ 'profiles') -Recurse -File -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty FullName

Write-Host '=== Installed dsh version (read from package.json, not guessed) ===' -ForegroundColor Cyan
$pkg = Join-Path $env:APPDATA 'npm\node_modules\@deepseek-ai\dsh\package.json'
if (Test-Path $pkg) {
    (Get-Content $pkg -Raw | ConvertFrom-Json) | Select-Object name, version | Format-List
} else {
    Write-Host "dsh package.json not found at $pkg"
}

Write-Host '=== Done. Report every finding back to the AI before planning the work. ===' -ForegroundColor Green
