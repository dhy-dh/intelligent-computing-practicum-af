$ErrorActionPreference = "Stop"

$url = "https://drive.usercontent.google.com/download?id=1UslulCCx8GoTflm1gpfIGZeXIsCAdMG5&export=download&confirm=t"
$totalSize = 2504142666L
$partCount = 16
$outputDir = Join-Path $PSScriptRoot "..\data\raw\task_c\hrsc2016_ms"
$outputDir = [IO.Path]::GetFullPath($outputDir)
$outputFile = Join-Path $outputDir "HRSC2016-MS.zip"

New-Item -ItemType Directory -Force -Path $outputDir | Out-Null

$oldDownload = $outputFile
if (Test-Path -LiteralPath $oldDownload) {
    Remove-Item -LiteralPath $oldDownload -Force
}

$chunkSize = [math]::Ceiling($totalSize / $partCount)
$curlArgs = @(
    "--parallel",
    "--parallel-max", "$partCount",
    "--parallel-immediate",
    "--silent",
    "--show-error",
    "--location",
    "--insecure",
    "--fail",
    "--retry", "20",
    "--retry-all-errors",
    "--retry-delay", "3"
)

$parts = @()
for ($index = 0; $index -lt $partCount; $index++) {
    $start = [int64]($index * $chunkSize)
    $end = [int64][math]::Min($totalSize - 1, (($index + 1) * $chunkSize) - 1)
    $partPath = Join-Path $outputDir ("HRSC2016-MS.part{0:D2}" -f $index)
    $parts += [pscustomobject]@{
        Path = $partPath
        ExpectedSize = ($end - $start + 1)
    }
    $curlArgs += @("--range", "$start-$end", "--output", $partPath, $url)
    if ($index -lt ($partCount - 1)) {
        $curlArgs += "--next"
    }
}

& curl.exe @curlArgs
if ($LASTEXITCODE -ne 0) {
    throw "curl failed with exit code $LASTEXITCODE"
}

foreach ($part in $parts) {
    $actualSize = (Get-Item -LiteralPath $part.Path).Length
    if ($actualSize -ne $part.ExpectedSize) {
        throw "Range size mismatch for $($part.Path): expected $($part.ExpectedSize), got $actualSize"
    }
}

$destination = [IO.File]::Open($outputFile, [IO.FileMode]::Create, [IO.FileAccess]::Write)
try {
    foreach ($part in $parts) {
        $source = [IO.File]::OpenRead($part.Path)
        try {
            $source.CopyTo($destination)
        }
        finally {
            $source.Dispose()
        }
    }
}
finally {
    $destination.Dispose()
}

$actualTotal = (Get-Item -LiteralPath $outputFile).Length
if ($actualTotal -ne $totalSize) {
    throw "Merged file size mismatch: expected $totalSize, got $actualTotal"
}

foreach ($part in $parts) {
    Remove-Item -LiteralPath $part.Path -Force
}

Write-Output "Downloaded and merged: $outputFile ($actualTotal bytes)"
