param(
    [Parameter(Mandatory = $true)]
    [int]$PipelinePid
)

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RunRoot = Join-Path $Root "runs\orchestration"
$PipelineLog = Join-Path $RunRoot "after_gpu_pipeline.log"
$MonitorLog = Join-Path $RunRoot "lab_pipeline_monitor.csv"
New-Item -ItemType Directory -Force -Path $RunRoot | Out-Null

if (-not (Test-Path $MonitorLog)) {
    "timestamp,pipeline_pid,state,stage,memory_used_mb,memory_free_mb,gpu_util_percent,temperature_c" |
        Set-Content -Encoding UTF8 $MonitorLog
}

while (Get-Process -Id $PipelinePid -ErrorAction SilentlyContinue) {
    $gpu = (nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu `
        --format=csv,noheader,nounits 2>$null) -split ","
    $stage = "unknown"
    if (Test-Path $PipelineLog) {
        $stageLine = Select-String -Path $PipelineLog -Pattern "\| (START|DONE|FAILED|ABORT|SKIP)" |
            Select-Object -Last 1
        if ($stageLine) {
            $stage = ($stageLine.Line -replace ",", ";").Trim()
        }
    }
    $used = if ($gpu.Count -gt 0) { $gpu[0].Trim() } else { "unknown" }
    $free = if ($gpu.Count -gt 1) { $gpu[1].Trim() } else { "unknown" }
    $util = if ($gpu.Count -gt 2) { $gpu[2].Trim() } else { "unknown" }
    $temp = if ($gpu.Count -gt 3) { $gpu[3].Trim() } else { "unknown" }
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'),$PipelinePid,running,$stage,$used,$free,$util,$temp" |
        Add-Content -Encoding UTF8 $MonitorLog
    Start-Sleep -Seconds 20
}

"$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'),$PipelinePid,finished,pipeline exited,unknown,unknown,unknown,unknown" |
    Add-Content -Encoding UTF8 $MonitorLog
