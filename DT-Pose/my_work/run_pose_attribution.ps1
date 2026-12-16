param(
    [string]$Python = 'python',
    [int]$ExistingTrainPid = 0,
    [switch]$Pretrain100,
    [int]$ExistingQueuePid = 0
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$script = 'reproduce_dt_pose.py'
$config = 'attribution_pose_50.json'
$pretrain = 'checkpoints/seed_42/full/pretrain/last.pt'
$epochs = @(1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50)

function Invoke-Python([string[]]$Arguments) {
    & $Python -B -u @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE" }
}

if ($Pretrain100 -and $ExistingQueuePid -gt 0) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$ExistingQueuePid"
    if ($process -and $process.CommandLine -notmatch 'run_pose_attribution\.ps1') {
        throw "PID $ExistingQueuePid belongs to a different process"
    }
    if ($process) { Write-Output "Waiting for pose comparison queue PID $ExistingQueuePid" }
    while (Get-Process -Id $ExistingQueuePid -ErrorAction SilentlyContinue) {
        Wait-Process -Id $ExistingQueuePid -Timeout 60 -ErrorAction SilentlyContinue
    }
}

$variants = if ($Pretrain100) { @('global_24_pretrain100') } else { @('global_24_pose50', 'global_30_pose50') }
foreach ($variant in $variants) {
    $run = "attribution/$variant"
    $root = "$run/checkpoints/seed_42/full"
    if ($variant -eq 'global_24_pose50' -and $ExistingTrainPid -gt 0) {
        $process = Get-CimInstance Win32_Process -Filter "ProcessId=$ExistingTrainPid"
        if ($process -and $process.CommandLine -notmatch 'attribution[/\\]global_24_pose50') {
            throw "PID $ExistingTrainPid belongs to a different process"
        }
        while (Get-Process -Id $ExistingTrainPid -ErrorAction SilentlyContinue) {
            Wait-Process -Id $ExistingTrainPid -Timeout 60 -ErrorAction SilentlyContinue
        }
    }
    if ($variant -eq 'global_24_pretrain100') {
        $config = 'attribution_pretrain_100.json'
        $pretrain = "$root/pretrain/last.pt"
        $pretrainStatus = if (Test-Path -LiteralPath "$root/pretrain/training_time.json") {
            Get-Content -LiteralPath "$root/pretrain/training_time.json" -Raw | ConvertFrom-Json
        }
        if ($pretrainStatus.status -ne 'completed' -or $pretrainStatus.completed_epochs -ne 100) {
            $pretrainOptions = @($script, '--pretrain', '--config', $config, '--run-dir', $run)
            if (Test-Path -LiteralPath $pretrain) { $pretrainOptions += '--resume' }
            Invoke-Python $pretrainOptions
        }
    }
    $status = if (Test-Path -LiteralPath "$root/training_time.json") {
        Get-Content -LiteralPath "$root/training_time.json" -Raw | ConvertFrom-Json
    }
    if ($status.status -ne 'completed' -or $status.completed_epochs -ne 50) {
        $options = @($script, '--train', '--config', $config, '--run-dir', $run,
            '--pretrained-from', $pretrain, '--global-pose-shuffle')
        if ($variant -eq 'global_30_pose50') { $options += '--all-source-subjects' }
        if (Test-Path -LiteralPath "$root/last.pt") { $options += '--resume' }
        $options += '--keep-pose-epochs'
        $options += $epochs
        Invoke-Python $options
    }
    $evaluationEpochs = if ($variant -eq 'global_30_pose50') { @(30, 40, 50) } else { @(30, 50) }
    foreach ($epoch in $evaluationEpochs) {
        Invoke-Python @($script, '--predict-e04-all', '--run-dir', $run, '--eval-epoch', $epoch)
    }
    Invoke-Python @('summarize_pose_attribution.py')
}
