# upload-to-homework.ps1  (ASCII only, safe for Windows PowerShell 5.1)
#
# Upload Assignment 0 into your EXISTING repository as a subfolder,
# recreate the commit and the `assignment-zero` tag inside that repo, then push.
#
# Usage (run from any writable folder):
#   Set-ExecutionPolicy -Scope Process Bypass      # only if scripts are blocked
#   .\upload-to-homework.ps1                       # prepare locally, no push
#   .\upload-to-homework.ps1 -Push                 # prepare and push

[CmdletBinding()]
param(
    [string]$Source   = 'C:\Users\yang\Documents\deepseek-harness\default-workspace\assignment-zero',
    [string]$RepoUrl  = 'https://github.com/thinhvannghiem8252-rgb/homework.git',
    [string]$Branch   = 'main',
    [string]$Tag      = 'assignment-zero',
    [string]$Subdir   = 'assignment-zero',
    [string]$CloneDir = (Join-Path $env:TEMP 'homework-upload'),
    [switch]$Push
)

$ErrorActionPreference = 'Continue'   # git writes progress to stderr; never treat that as fatal

$ExpectedFiles = @(
    '.gitignore',
    'PUSH.md',
    'README.md',
    'report.md',
    'workflow.md',
    'tests\01-env-probe.ps1',
    'tests\02-git-setup.ps1',
    'tests\03-concept-qa.md',
    'tests\04-reflection.md',
    'tests\upload-to-homework.ps1'
)

function Get-NormalizedHash([string]$Path) {
    $text  = (Get-Content -LiteralPath $Path -Raw) -replace "`r`n", "`n"
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($text)
    $sha   = [System.Security.Cryptography.SHA256]::Create()
    ($sha.ComputeHash($bytes) | ForEach-Object { $_.ToString('x2') }) -join ''
}

Write-Host '=== 1/4 check source files ===' -ForegroundColor Cyan
$missing = 0
foreach ($rel in $ExpectedFiles) {
    $p = Join-Path $Source $rel
    if (-not (Test-Path -LiteralPath $p)) {
        Write-Host "  [MISSING] $rel" -ForegroundColor Red
        $missing++
    } else {
        Write-Host ('  [OK] {0,-24} {1}' -f $rel, (Get-NormalizedHash $p).Substring(0, 12))
    }
}
if ($missing -gt 0) { throw "$missing required file(s) missing under $Source" }

Write-Host '=== 2/4 clone or update the target repo ===' -ForegroundColor Cyan
if (Test-Path (Join-Path $CloneDir '.git')) {
    Write-Host "  reusing $CloneDir"
    & git -C $CloneDir fetch origin 2>&1 | ForEach-Object { "  $_" }
    & git -C $CloneDir checkout $Branch 2>&1 | ForEach-Object { "  $_" }
    & git -C $CloneDir pull --ff-only 2>&1 | ForEach-Object { "  $_" }
} else {
    if (Test-Path $CloneDir) { Remove-Item $CloneDir -Recurse -Force }
    Write-Host "  cloning $RepoUrl"
    & git clone $RepoUrl $CloneDir 2>&1 | ForEach-Object { "  $_" }
    if ($LASTEXITCODE -ne 0) { throw "git clone failed (exit $LASTEXITCODE). Check the URL and your GitHub authentication." }
    & git -C $CloneDir checkout $Branch 2>$null
    if ($LASTEXITCODE -ne 0) { & git -C $CloneDir checkout -b $Branch 2>$null }
}

$dest = Join-Path $CloneDir $Subdir

Write-Host '=== 3/4 copy files into the subfolder ===' -ForegroundColor Cyan
New-Item -ItemType Directory -Path $dest -Force | Out-Null
# robocopy (not Copy-Item) so the source .git folder is never copied along:
# a nested .git would be added as a gitlink/submodule instead of real files.
& robocopy $Source $dest /E /XD .git /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy failed (exit $LASTEXITCODE)" }
$global:LASTEXITCODE = 0
Get-ChildItem $dest -Recurse -File |
    Where-Object { $_.FullName -notmatch '\\\.git\\' } |
    ForEach-Object { '  ' + $_.FullName.Substring($CloneDir.Length + 1) }

Write-Host '=== 4/4 commit and tag ===' -ForegroundColor Cyan
& git -C $CloneDir add -A 2>&1 | ForEach-Object { "  $_" }
& git -C $CloneDir -c user.name='Yang Bingxin' -c user.email='2023521006@example.com' `
    commit -m 'Assignment 0: build a personal AI collaboration workflow with DeepSeek Harness' 2>&1 |
    ForEach-Object { "  $_" }
if ($LASTEXITCODE -ne 0) { Write-Host '  nothing to commit (content already identical)' -ForegroundColor Yellow }

$existingTag = & git -C $CloneDir tag -l $Tag 2>$null
if ($existingTag) {
    & git -C $CloneDir tag -f -a $Tag -m 'Assignment 0 final submission' 2>&1 | ForEach-Object { "  $_" }
} else {
    & git -C $CloneDir tag -a $Tag -m 'Assignment 0 final submission' 2>&1 | ForEach-Object { "  $_" }
}

Write-Host '--- local result ---'
& git -C $CloneDir log --oneline --decorate -n 3 2>&1 | ForEach-Object { "  $_" }
& git -C $CloneDir tag -n 2>&1 | ForEach-Object { "  $_" }
& git -C $CloneDir status --short 2>&1 | ForEach-Object { "  $_" }

if ($Push) {
    Write-Host '=== push ===' -ForegroundColor Cyan
    & git -C $CloneDir push origin $Branch 2>&1 | ForEach-Object { "  $_" }
    if ($LASTEXITCODE -ne 0) {
        Write-Host '  push of the branch FAILED. Fix authentication (or branch name) and rerun with -Push.' -ForegroundColor Red
        exit 1
    }
    & git -C $CloneDir push origin $Tag 2>&1 | ForEach-Object { "  $_" }   # assignment requires the tag on the remote
    if ($LASTEXITCODE -ne 0) { Write-Host '  push of the tag FAILED.' -ForegroundColor Red; exit 1 }
    & git -C $CloneDir remote -v 2>&1 | ForEach-Object { "  $_" }
    Write-Host '=== done: branch and tag are on the remote ===' -ForegroundColor Green
} else {
    Write-Host ''
    Write-Host 'Not pushed yet. When it looks right, run:' -ForegroundColor Green
    Write-Host ('  git -C "{0}" push origin {1}' -f $CloneDir, $Branch)
    Write-Host ('  git -C "{0}" push origin {1}' -f $CloneDir, $Tag)
}
