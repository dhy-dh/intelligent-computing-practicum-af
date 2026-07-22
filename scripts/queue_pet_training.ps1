param(
    [Parameter(Mandatory = $true)]
    [int]$WatchProcessId,
    [string]$Root = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = "Stop"
$queueLog = Join-Path $Root "tmp\pet_training_queue.log"
$trainingLog = Join-Path $Root "tmp\pet_training_console.log"
$pidFile = Join-Path $Root "tmp\pet_training_queue.pid"
$output = Join-Path $Root "runs\segmentation\oxford_pet_train"
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $queueLog), $output | Out-Null
Set-Content -LiteralPath $pidFile -Value $PID -Encoding ascii

function Write-QueueLog([string]$Message) {
    $line = "{0:o} | {1}" -f (Get-Date), $Message
    Add-Content -LiteralPath $queueLog -Value $line -Encoding utf8
}

Write-QueueLog "Waiting for external GPU owner PID=$WatchProcessId"
while (Get-Process -Id $WatchProcessId -ErrorAction SilentlyContinue) {
    $gpu = (& nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu --format=csv,noheader,nounits) -join ""
    Write-QueueLog "External process active | GPU $gpu"
    Start-Sleep -Seconds 30
}

do {
    $usedText = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -join ""
    $used = 99999
    [void][int]::TryParse($usedText.Trim(), [ref]$used)
    if ($used -gt 2500) {
        Write-QueueLog "External PID ended but GPU still busy: used=${used}MB"
        Start-Sleep -Seconds 30
    }
} while ($used -gt 2500)

Write-QueueLog "GPU available; starting Oxford Pet segmentation training"
Push-Location $Root
try {
    Write-QueueLog "Verifying all 7390 image/mask hashes and the segmentation quarantine"
    & py -3.12 -u scripts/verify_pet_dataset.py `
        --data data/processed/oxford_iiit_pet `
        --output runs/segmentation/oxford_pet_integrity.json *>> $trainingLog
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & py -3.12 -u main.py train-pet-seg `
        --data data/processed/oxford_iiit_pet `
        --output runs/segmentation/oxford_pet_train `
        --epochs 10 --batch 8 --size 320 --workers 0 --device cuda:0 --seed 42 `
        *>> $trainingLog
    $exitCode = $LASTEXITCODE
    Write-QueueLog "Training exited with code $exitCode"
    if ($exitCode -ne 0) {
        exit $exitCode
    }

    $targetEpochs = 10
    while ($targetEpochs -lt 20) {
        $bestMetrics = Get-Content -LiteralPath (Join-Path $output "best_metrics.json") -Encoding utf8 | ConvertFrom-Json
        $qualityPassed = `
            [double]$bestMetrics.mean_iou -ge 0.80 -and `
            [double]$bestMetrics.dice -ge 0.88 -and `
            [double]$bestMetrics.boundary_f1 -ge 0.65
        Write-QueueLog (
            "Quality gate epoch={0}: mIoU={1:N4}, Dice={2:N4}, BoundaryF1={3:N4}, pass={4}" -f `
                $targetEpochs, $bestMetrics.mean_iou, $bestMetrics.dice, $bestMetrics.boundary_f1, $qualityPassed
        )
        if ($qualityPassed) { break }
        $targetEpochs += 5
        Write-QueueLog "Quality gate not met; resuming through epoch $targetEpochs"
        & py -3.12 -u main.py train-pet-seg `
            --data data/processed/oxford_iiit_pet `
            --output runs/segmentation/oxford_pet_train `
            --epochs $targetEpochs --batch 8 --size 320 --workers 0 --device cuda:0 --seed 42 `
            --resume runs/segmentation/oxford_pet_train/last.pt *>> $trainingLog
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    Write-QueueLog "Evaluating all 1468 quality-screened Oxford Pet validation trimaps"
    & py -3.12 -u main.py evaluate-pet-seg `
        --weights runs/segmentation/oxford_pet_train/best.pt `
        --data data/processed/oxford_iiit_pet `
        --output runs/segmentation/oxford_pet_evaluation/metrics.json `
        --device cuda:0 *>> $trainingLog
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-QueueLog "Creating Task A Oxford Pet four-panel demo"
    & py -3.12 -u main.py segment `
        --backend pet `
        --pet-weights runs/segmentation/oxford_pet_train/best.pt `
        --image data/processed/oxford_iiit_pet/images/val/Abyssinian_10.jpg `
        --output runs/segmentation/oxford_pet_demo `
        --threshold 0.5 --feather 9 --blend alpha --device cuda:0 *>> $trainingLog
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-QueueLog "Creating Task B Oxford Pet single-image triptych"
    & py -3.12 -u main.py style `
        --source data/processed/oxford_iiit_pet/images/val/Abyssinian_10.jpg `
        --style mosaic --reference models/style/references/mosaic.jpg `
        --output runs/style/oxford_pet_demo `
        --strength 0.9 --content-preserve 0.15 --content-levels 2 *>> $trainingLog
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-QueueLog "Creating Task B batch results for all 5913 training images"
    & py -3.12 -u main.py style `
        --source data/processed/oxford_iiit_pet/images/train `
        --style mosaic --reference models/style/references/mosaic.jpg `
        --output runs/style/oxford_pet_train_mosaic `
        --strength 0.9 --content-preserve 0.15 --content-levels 2 *>> $trainingLog
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-QueueLog "Creating Task B batch results for all 1477 validation images"
    & py -3.12 -u main.py style `
        --source data/processed/oxford_iiit_pet/images/val `
        --style mosaic --reference models/style/references/mosaic.jpg `
        --output runs/style/oxford_pet_val_mosaic `
        --strength 0.9 --content-preserve 0.15 --content-levels 2 *>> $trainingLog
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) { exit $exitCode }

    Write-QueueLog "Writing measured Oxford Pet metrics and grids into the LaTeX report"
    & py -3.12 -u scripts/update_pet_report.py *>> $trainingLog
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-QueueLog "Running source lint and the complete automated test suite"
    & py -3.12 -m ruff check src tests scripts main.py *>> $trainingLog
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & py -3.12 -m pytest -q *>> $trainingLog
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-QueueLog "Running the three experiment pages plus settings page PySide6 offscreen smoke test"
    & py -3.12 -u scripts/smoke_ui.py *>> $trainingLog
    $smokeExitCode = $LASTEXITCODE
    Write-QueueLog "UI smoke test exited with code $smokeExitCode"
    if ($smokeExitCode -ne 0) { exit $smokeExitCode }

    Write-QueueLog "Running A-F delivery acceptance gates"
    & py -3.12 -u scripts/verify_delivery.py `
        --output docs/final_acceptance.json --require-report *>> $trainingLog
    $exitCode = $LASTEXITCODE
    Write-QueueLog "Full Oxford Pet A/B pipeline and acceptance exited with code $exitCode"
    exit $exitCode
}
finally {
    Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue
    Pop-Location
}
