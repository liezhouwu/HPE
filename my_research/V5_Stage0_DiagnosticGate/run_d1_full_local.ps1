$ErrorActionPreference = 'Stop'
$python = 'D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe'
& $python -B (Join-Path $PSScriptRoot '03_run_d1_p2_univariate.py') --mode full
exit $LASTEXITCODE
