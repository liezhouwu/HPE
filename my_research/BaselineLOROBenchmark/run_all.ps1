param([string]$PythonExe = 'D:\myapp\anaconda\anaconda_app\envs\pytorch\python.exe')
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $root
try {
    foreach ($model in @('metafipp','hpeli','graphposefi','dtpose','xfi')) {
        & $PythonExe -B -u "BaselineLOROBenchmark/run_${model}_loro.py" --held-room all --seed 42 --device cuda
        Write-Output "Baseline $model finished with exit code $LASTEXITCODE"
        & $PythonExe -B -u 'BaselineLOROBenchmark/aggregate_baselines.py'
    }
} finally {
    Pop-Location
}
