param(
    [Parameter(Mandatory = $true)]
    [int]$TargetPid
)

$ErrorActionPreference = "Continue"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = (Get-Command python).Source
$Main = Join-Path $Root "main.py"
$RunRoot = Join-Path $Root "runs\orchestration"
$LogPath = Join-Path $RunRoot "after_gpu_pipeline.log"
$MonitorPath = Join-Path $RunRoot "gpu_monitor.csv"
New-Item -ItemType Directory -Force -Path $RunRoot | Out-Null

function Write-Log([string]$Message) {
    $line = "{0} | {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    $line | Tee-Object -FilePath $LogPath -Append
}

function Invoke-LabStep {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )
    Write-Log "START $Name"
    Push-Location $Root
    try {
        & $Python $Main @Arguments 2>&1 | Tee-Object -FilePath $LogPath -Append
        if ($LASTEXITCODE -ne 0) {
            Write-Log "FAILED $Name exit_code=$LASTEXITCODE"
            return $false
        }
        Write-Log "DONE $Name"
        return $true
    }
    catch {
        Write-Log "FAILED $Name exception=$($_.Exception.Message)"
        return $false
    }
    finally {
        Pop-Location
    }
}

if (-not (Test-Path $MonitorPath)) {
    "timestamp,memory_used_mb,memory_free_mb,gpu_util_percent,temperature_c,target_pid,state" |
        Set-Content -Encoding UTF8 $MonitorPath
}

Write-Log "Monitoring target PID $TargetPid; no lab GPU task will start before it exits."
while (Get-Process -Id $TargetPid -ErrorAction SilentlyContinue) {
    $gpu = nvidia-smi --query-gpu=timestamp,memory.used,memory.free,utilization.gpu,temperature.gpu `
        --format=csv,noheader,nounits 2>$null
    if ($gpu) {
        "$gpu,$TargetPid,running" | Add-Content -Encoding UTF8 $MonitorPath
    }
    Start-Sleep -Seconds 20
}

Write-Log "Target PID $TargetPid exited. Waiting for its CUDA context to be released."
$stableSamples = 0
while ($stableSamples -lt 3) {
    $values = (nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits 2>$null) -split ","
    $used = if ($values.Count -ge 1) { [int]$values[0].Trim() } else { 99999 }
    $util = if ($values.Count -ge 2) { [int]$values[1].Trim() } else { 100 }
    if ($used -lt 1500 -and $util -lt 20) {
        $stableSamples++
    }
    else {
        $stableSamples = 0
    }
    Start-Sleep -Seconds 10
}
Write-Log "GPU is idle enough; starting the A-F lab pipeline."

$RawHrsc = Join-Path $Root "data\raw\task_c\HRSC2016_dataset.zip.zip"
$InterimHrsc = Join-Path $Root "data\interim\hrsc2016_full"
$ProcessedHrsc = Join-Path $Root "data\processed\hrsc2016"
$HrscYaml = Join-Path $ProcessedHrsc "data.yaml"

Invoke-LabStep "Extract full HRSC2016" @(
    "extract-hrsc", "--source", $RawHrsc, "--output", $InterimHrsc
) | Out-Null

Invoke-LabStep "Convert HRSC2016 XML to YOLO OBB" @(
    "prepare-hrsc", "--source", $InterimHrsc, "--output", $ProcessedHrsc
) | Out-Null

if (-not (Test-Path $HrscYaml)) {
    Write-Log "ABORT: HRSC dataset YAML was not created: $HrscYaml"
    exit 2
}

Invoke-LabStep "Task E dataset cleaning" @(
    "clean-dataset", "--data", $HrscYaml,
    "--output", (Join-Path $Root "runs\augmentation\hrsc_cleaning_report.json")
) | Out-Null

Invoke-LabStep "Task E synchronized augmentation" @(
    "augment-dataset", "--data", $HrscYaml,
    "--output", (Join-Path $Root "data\processed\hrsc2016_augmented"), "--copies", "1"
) | Out-Null

$DemoImages = @(Get-ChildItem (Join-Path $ProcessedHrsc "images\test") -File |
    Where-Object { $_.Extension.ToLower() -in @(".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff") } |
    Select-Object -First 2)
if ($DemoImages.Count -lt 2) {
    $DemoImages = @(Get-ChildItem (Join-Path $ProcessedHrsc "images\train") -File | Select-Object -First 2)
}

if ($DemoImages.Count -ge 2) {
    Invoke-LabStep "Task A segmentation and compositing" @(
        "segment", "--image", $DemoImages[0].FullName, "--background", $DemoImages[1].FullName,
        "--blend", "alpha", "--output", (Join-Path $Root "runs\segmentation\hrsc_demo")
    ) | Out-Null

    Invoke-LabStep "Task B fast neural style transfer" @(
        "style", "--source", $DemoImages[0].FullName, "--style", "mosaic",
        "--output", (Join-Path $Root "runs\style\hrsc_demo")
    ) | Out-Null
}
else {
    Write-Log "SKIP Tasks A/B: fewer than two prepared HRSC images were found."
}

$ObbProject = Join-Path $Root "runs\hrsc"
Invoke-LabStep "Task C Rotated YOLOv8 formal training" @(
    "train-obb", "--data", $HrscYaml, "--weights", (Join-Path $Root "yolov8n-obb.pt"),
    "--epochs", "50", "--imgsz", "1024", "--batch", "4", "--device", "0",
    "--workers", "0", "--project", $ObbProject, "--name", "train"
) | Out-Null

$BestWeights = Join-Path $ObbProject "train\weights\best.pt"
if (Test-Path $BestWeights) {
    Invoke-LabStep "Task C exact rotated-IoU mAP" @(
        "evaluate-obb", "--weights", $BestWeights, "--data", $HrscYaml,
        "--output", (Join-Path $ObbProject "evaluation"), "--imgsz", "1024", "--device", "0"
    ) | Out-Null

    Invoke-LabStep "Task D TP-FP-FN and Eigen-CAM analysis" @(
        "analyze-obb", "--weights", $BestWeights, "--data", $HrscYaml,
        "--output", (Join-Path $ObbProject "analysis"), "--imgsz", "1024",
        "--device", "0", "--cases", "5"
    ) | Out-Null
}
else {
    Write-Log "SKIP Tasks C evaluation/D: best.pt was not produced."
}

$TrainImages = Join-Path $ProcessedHrsc "images\train"
$GanTrain = Join-Path $Root "runs\generation\hrsc_train"
$GanGenerated = Join-Path $Root "runs\generation\hrsc_generated"
Invoke-LabStep "Task F stable small-sample GAN training" @(
    "gan-train", "--images", $TrainImages, "--output", $GanTrain,
    "--epochs", "50", "--batch", "32", "--device", "cuda:0"
) | Out-Null

$GanCheckpoint = Join-Path $GanTrain "last.pt"
if (Test-Path $GanCheckpoint) {
    Invoke-LabStep "Task F image generation and provenance" @(
        "gan-generate", "--checkpoint", $GanCheckpoint, "--output", $GanGenerated,
        "--count", "64", "--device", "cuda:0"
    ) | Out-Null

    Invoke-LabStep "Task F FID-KID-SSIM evaluation" @(
        "gan-evaluate", "--real", $TrainImages, "--generated", $GanGenerated,
        "--output", (Join-Path $Root "runs\generation\quality_metrics.json"),
        "--max-images", "200", "--device", "cuda:0"
    ) | Out-Null
}
else {
    Write-Log "SKIP Task F generation/evaluation: GAN last.pt was not produced."
}

Write-Log "A-F automatic pipeline finished. Review failed steps above before preparing the report."
