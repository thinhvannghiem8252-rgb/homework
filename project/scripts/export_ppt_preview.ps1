param(
    [Parameter(Mandatory = $false)]
    [string]$PptxPath = "IS_RNA_Scout_Presentation_v5_Master.pptx",
    [Parameter(Mandatory = $false)]
    [string]$OutDir = "ppt_preview",
    [Parameter(Mandatory = $false)]
    [switch]$AlsoExportPdf
)

$ErrorActionPreference = "Stop"

$resolvedPptx = (Resolve-Path -LiteralPath $PptxPath).Path
$resolvedOut = Join-Path (Get-Location).Path $OutDir
if (-not (Test-Path -LiteralPath $resolvedOut)) {
    New-Item -ItemType Directory -Path $resolvedOut -Force | Out-Null
}

# Clean previous Slide*.PNG previews
Get-ChildItem -LiteralPath $resolvedOut -Filter "Slide*.png" -ErrorAction SilentlyContinue | Remove-Item -Force

Write-Output "Opening PowerPoint COM for: $resolvedPptx"
$pptApp = $null
$pres = $null
try {
    $pptApp = New-Object -ComObject PowerPoint.Application
    # WithWindow = msoFalse (0) allows headless background export when supported
    $pres = $pptApp.Presentations.Open($resolvedPptx, $true, $false, $false)
    $slideCount = $pres.Slides.Count
    Write-Output "Exporting $slideCount slides to PNG (1920x1080) -> $resolvedOut"

    for ($i = 1; $i -le $slideCount; $i++) {
        $slide = $pres.Slides.Item($i)
        $outPng = Join-Path $resolvedOut ("Slide{0:D2}.png" -f $i)
        $slide.Export($outPng, "PNG", 1920, 1080)
    }

    if ($AlsoExportPdf) {
        $pdfOut = [System.IO.Path]::ChangeExtension($resolvedPptx, ".pdf")
        # ppSaveAsPDF = 32
        $pres.SaveAs($pdfOut, 32)
        Write-Output "Exported PDF backup -> $pdfOut"
    }

    Write-Output "DONE: Exported $slideCount slide PNGs cleanly."
}
finally {
    if ($pres -ne $null) { $pres.Close() }
    if ($pptApp -ne $null) { $pptApp.Quit() }
    [System.GC]::Collect()
    [System.GC]::WaitForPendingFinalizers()
}
