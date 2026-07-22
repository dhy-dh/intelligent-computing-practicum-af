param(
    [Parameter(Mandatory = $true)]
    [string]$Url,

    [Parameter(Mandatory = $true)]
    [string]$Destination,

    [ValidateRange(1, 32)]
    [int]$Connections = 12
)

$ErrorActionPreference = "Stop"
$destinationPath = [System.IO.Path]::GetFullPath($Destination)
$destinationDirectory = [System.IO.Path]::GetDirectoryName($destinationPath)
[System.IO.Directory]::CreateDirectory($destinationDirectory) | Out-Null

$headers = & curl.exe -sS -I -L --fail --max-time 30 $Url
$lengthHeader = $headers | Where-Object { $_ -match '^Content-Length:\s*(\d+)' } | Select-Object -Last 1
if (-not $lengthHeader -or $lengthHeader -notmatch '^Content-Length:\s*(\d+)') {
    throw "Unable to determine Content-Length for $Url"
}
$totalLength = [int64]$Matches[1]

if ((Test-Path -LiteralPath $destinationPath) -and (Get-Item -LiteralPath $destinationPath).Length -eq $totalLength) {
    Write-Output "Already complete: $destinationPath ($totalLength bytes)"
    exit 0
}

$segmentDirectory = "$destinationPath.segments"
if (Test-Path -LiteralPath $segmentDirectory) {
    $resolvedSegments = [System.IO.Path]::GetFullPath($segmentDirectory)
    if (-not $resolvedSegments.StartsWith($destinationDirectory, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to reuse segment directory outside destination directory: $resolvedSegments"
    }
} else {
    [System.IO.Directory]::CreateDirectory($segmentDirectory) | Out-Null
}

$chunkSize = [int64][Math]::Ceiling($totalLength / [double]$Connections)
$curlArguments = [System.Collections.Generic.List[string]]::new()
$curlArguments.Add('--parallel')
$curlArguments.Add('--parallel-max')
$curlArguments.Add([string]$Connections)
$segments = @()
$pendingTransfers = 0

for ($index = 0; $index -lt $Connections; $index++) {
    $start = [int64]$index * $chunkSize
    if ($start -ge $totalLength) { break }
    $end = [Math]::Min($totalLength - 1, $start + $chunkSize - 1)
    $segmentPath = Join-Path $segmentDirectory ("segment_{0:D3}.part" -f $index)
    $expectedLength = $end - $start + 1
    $resumePath = "$segmentPath.resume"
    if (Test-Path -LiteralPath $resumePath) {
        $existingLength = if (Test-Path -LiteralPath $segmentPath) { (Get-Item -LiteralPath $segmentPath).Length } else { 0 }
        $resumeLength = (Get-Item -LiteralPath $resumePath).Length
        if ($existingLength + $resumeLength -le $expectedLength) {
            $outputStream = [System.IO.File]::Open($segmentPath, [System.IO.FileMode]::Append, [System.IO.FileAccess]::Write)
            try {
                $resumeStream = [System.IO.File]::OpenRead($resumePath)
                try { $resumeStream.CopyTo($outputStream) } finally { $resumeStream.Dispose() }
            } finally { $outputStream.Dispose() }
        }
        Remove-Item -LiteralPath $resumePath -Force
    }
    $existingLength = if (Test-Path -LiteralPath $segmentPath) { (Get-Item -LiteralPath $segmentPath).Length } else { 0 }
    # Old non-following downloads saved the ~1 KB redirect body, not model bytes.
    if ($existingLength -gt 0 -and ($existingLength -le 4096 -or $existingLength -gt $expectedLength)) {
        Remove-Item -LiteralPath $segmentPath -Force
        $existingLength = 0
    }
    if ($existingLength -eq $expectedLength) {
        $segments += [pscustomobject]@{ Path = $segmentPath; Expected = $expectedLength }
        continue
    }
    if ($pendingTransfers -gt 0) {
        $curlArguments.Add('--next')
    }
    # --location is a per-transfer option and is reset by --next.
    $curlArguments.Add('--location')
    # Avoid one throttled HTTP/2 multiplexed connection for every segment.
    $curlArguments.Add('--http1.1')
    $curlArguments.Add('--fail')
    $curlArguments.Add('--retry')
    $curlArguments.Add('5')
    $curlArguments.Add('--retry-delay')
    $curlArguments.Add('2')
    $curlArguments.Add('--range')
    $curlArguments.Add("$($start + $existingLength)-$end")
    $curlArguments.Add('--output')
    $curlArguments.Add($resumePath)
    $curlArguments.Add($Url)
    $pendingTransfers += 1
    $segments += [pscustomobject]@{ Path = $segmentPath; Expected = $expectedLength; Resume = $resumePath }
}

if ($pendingTransfers -gt 0) {
    & curl.exe @curlArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Segmented curl download failed with exit code $LASTEXITCODE"
    }
}

foreach ($segment in $segments) {
    if ($segment.Resume -and (Test-Path -LiteralPath $segment.Resume)) {
        $outputStream = [System.IO.File]::Open($segment.Path, [System.IO.FileMode]::Append, [System.IO.FileAccess]::Write)
        try {
            $resumeStream = [System.IO.File]::OpenRead($segment.Resume)
            try { $resumeStream.CopyTo($outputStream) } finally { $resumeStream.Dispose() }
        } finally { $outputStream.Dispose() }
        Remove-Item -LiteralPath $segment.Resume -Force
    }
    if (-not (Test-Path -LiteralPath $segment.Path)) {
        throw "Missing segment: $($segment.Path)"
    }
    $actualLength = (Get-Item -LiteralPath $segment.Path).Length
    if ($actualLength -ne $segment.Expected) {
        throw "Segment length mismatch for $($segment.Path): expected $($segment.Expected), got $actualLength"
    }
}

$assembledPath = "$destinationPath.assembling"
$output = [System.IO.File]::Open($assembledPath, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write)
try {
    foreach ($segment in $segments) {
        $input = [System.IO.File]::OpenRead($segment.Path)
        try {
            $input.CopyTo($output)
        } finally {
            $input.Dispose()
        }
    }
} finally {
    $output.Dispose()
}

$assembledLength = (Get-Item -LiteralPath $assembledPath).Length
if ($assembledLength -ne $totalLength) {
    throw "Assembled length mismatch: expected $totalLength, got $assembledLength"
}
Move-Item -LiteralPath $assembledPath -Destination $destinationPath -Force
Write-Output "Downloaded: $destinationPath ($totalLength bytes)"
