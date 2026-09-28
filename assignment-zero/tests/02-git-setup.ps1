# test 02: git setup for submission, driven by DSH
# Purpose: create the repo content, commit it, and tag the final commit
# as required by Assignment 0 ("tag the final submission `assignment-zero`").
#
# Run this from the repository root (the folder containing README.md).

$ErrorActionPreference = 'Stop'
$repo = 'assignment-zero'
$tag = 'assignment-zero'

if (-not (Test-Path (Join-Path (Get-Location) 'report.md'))) {
    throw "report.md not found. Run this script from the repository root."
}

if (-not (Test-Path '.git')) {
    Write-Host "Initializing git repository: $repo" -ForegroundColor Cyan
    git init -b main
}

# Local identity (only used if not configured globally)
if (-not (git config user.email)) { git config user.email '2023521006@example.com' }
if (-not (git config user.name)) { git config user.name 'Yang Bingxin' }

git add -A
git status --short

$staged = git diff --cached --name-only
if ($staged) {
    git commit -m 'Assignment 0: build a personal AI collaboration workflow with DeepSeek Harness'
} else {
    Write-Host 'Nothing new to commit.' -ForegroundColor Yellow
}

# Tag the final submission (idempotent: replace the tag if it already exists)
if (git tag -l $tag) {
    Write-Host "Tag $tag already exists, moving it to HEAD." -ForegroundColor Yellow
    git tag -f -a $tag -m 'Assignment 0 final submission'
} else {
    git tag -a $tag -m 'Assignment 0 final submission'
}

Write-Host '=== Result ===' -ForegroundColor Green
git log --oneline -n 5
git tag -l
Write-Host @"

Next steps (manual, because gh CLI is not installed):
  1) Create an EMPTY repo named "$repo" on GitHub (no README, no .gitignore).
  2) Then run:
       git remote add origin https://github.com/<your-username>/$repo.git
       git push -u origin main
       git push origin $tag
  3) In the repo: Settings -> Collaborators -> add heiyue49 and qianwangsh.
"@
