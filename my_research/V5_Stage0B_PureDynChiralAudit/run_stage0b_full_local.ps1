$ErrorActionPreference = 'Stop'
$pythonExe = 'D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe'
& $pythonExe -B (Join-Path $PSScriptRoot 'run_stage0b.py') --mode full --device auto
exit $LASTEXITCODE
