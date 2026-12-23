param(
    [Parameter(Mandatory = $false)]
    [string]$PptxPath = "IS_RNA_Scout_Presentation_v5_Master.pptx"
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.IO.Compression.FileSystem

$resolved = (Resolve-Path -LiteralPath $PptxPath).Path
$zip = [System.IO.Compression.ZipFile]::OpenRead($resolved)

try {
    $slides = $zip.Entries |
        Where-Object { $_.FullName -match '^ppt/slides/slide\d+\.xml$' } |
        Sort-Object { [int]([regex]::Match($_.FullName, 'slide(\d+)').Groups[1].Value) }

    Write-Output "=== PPTX Style & Density Audit: $(Split-Path $resolved -Leaf) ==="
    Write-Output ("Total Slides: " + $slides.Count)

    $allFonts = New-Object System.Collections.Generic.HashSet[string]
    $allColors = New-Object System.Collections.Generic.HashSet[string]

    foreach ($s in $slides) {
        $idx = [int]([regex]::Match($s.FullName, 'slide(\d+)').Groups[1].Value)
        $sr = New-Object System.IO.StreamReader($s.Open())
        [xml]$xml = $sr.ReadToEnd()
        $sr.Close()

        $ns = New-Object System.Xml.XmlNamespaceManager($xml.NameTable)
        $ns.AddNamespace('a', 'http://schemas.openxmlformats.org/drawingml/2006/main')
        $ns.AddNamespace('p', 'http://schemas.openxmlformats.org/presentationml/2006/main')

        $textNodes = $xml.SelectNodes('//a:t', $ns)
        $joined = ($textNodes | ForEach-Object { $_.InnerText }) -join ' '
        $cleanText = ($joined.Trim() -replace '\s+', ' ')

        $szList = @($xml.SelectNodes('//a:rPr[@sz]', $ns) | ForEach-Object { [double]$_.GetAttribute('sz') / 100.0 } | Sort-Object -Unique)
        $minSz = if ($szList.Count -gt 0) { $szList[0] } else { "-" }
        $maxSz = if ($szList.Count -gt 0) { $szList[-1] } else { "-" }

        $fonts = @($xml.SelectNodes('//a:latin[@typeface]|//a:ea[@typeface]', $ns) | ForEach-Object { $_.GetAttribute('typeface') } | Where-Object { $_ -and $_ -notmatch '^\+' } | Sort-Object -Unique)
        foreach ($f in $fonts) { [void]$allFonts.Add($f) }

        $colors = @($xml.SelectNodes('//a:srgbClr[@val]', $ns) | ForEach-Object { $_.GetAttribute('val').ToUpper() } | Sort-Object -Unique)
        foreach ($c in $colors) { [void]$allColors.Add($c) }

        $pics = $xml.SelectNodes('//p:pic', $ns).Count
        $notesEntry = $zip.GetEntry("ppt/notesSlides/notesSlide$idx.xml")
        $hasNotes = if ($notesEntry -ne $null) { "Y" } else { "N" }

        $flags = @()
        if ($minSz -ne "-" -and [double]$minSz -lt 10.0) { $flags += "TINY_FONT(<10pt)" }
        if ($cleanText.Length -gt 450) { $flags += "HIGH_DENSITY(>450chars)" }
        $flagStr = if ($flags.Count -gt 0) { " !! " + ($flags -join ", ") } else { "" }

        $head = if ($cleanText.Length -gt 52) { $cleanText.Substring(0, 52) + "..." } else { $cleanText }
        Write-Output ("P{0:D2} | chars={1,4} | pics={2,2} | notes={3} | sz={4}..{5} | fonts=[{6}] | {7}{8}" -f $idx, $cleanText.Length, $pics, $hasNotes, $minSz, $maxSz, ($fonts -join ','), $head, $flagStr)
    }

    $media = $zip.Entries | Where-Object { $_.FullName -match '^ppt/media/' }
    $videos = $media | Where-Object { $_.Name -match '\.(mp4|mov|wmv|avi)$' }
    Write-Output ""
    Write-Output ("Unique Fonts (" + $allFonts.Count + "): " + (($allFonts | Sort-Object) -join ', '))
    Write-Output ("Unique RGB Colors (" + $allColors.Count + "): " + (($allColors | Sort-Object) -join ', '))
    Write-Output ("Embedded Media: " + $media.Count + " files | Videos: " + (($videos | ForEach-Object { $_.Name + " (" + [math]::Round($_.Length / 1MB, 2) + " MB)" }) -join ', '))
}
finally {
    $zip.Dispose()
}
