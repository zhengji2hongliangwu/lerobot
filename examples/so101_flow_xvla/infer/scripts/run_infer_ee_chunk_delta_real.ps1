# SO-101 实机推理入口（PowerShell 版，等价于 python infer_ee_chunk_delta_real.py）
#
#   .\scripts\run_infer_ee_chunk_delta_real.ps1
#   .\scripts\run_infer_ee_chunk_delta_real.ps1 --episodes 1 --no-display
#
# 指定解释器：$env:PYTHON = "C:\path\to\python.exe"

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path      # infer/scripts
Set-Location (Split-Path -Parent $here)                      # infer

$python = $env:PYTHON
if (-not $python) {
    $candidates = @(
        (Join-Path $env:USERPROFILE "miniconda3\envs\lerobot\python.exe"),
        (Join-Path $env:USERPROFILE "miniforge3\envs\lerobot\python.exe")
    )
    $found = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    $python = if ($found) { $found } else { "python" }
}

# 先确认 lerobot / fibo_motion 都在，避免连上电机后才发现缺包
& $python -c @"
import importlib
for m in ('lerobot', 'fibo_motion', 'yaml'):
    try:
        mod = importlib.import_module(m)
    except Exception as e:
        raise SystemExit(f'[错误] 缺少 {m}: {e}')
    print(f'  {m:<12} ' + str(getattr(mod, '__version__', 'ok')))
"@
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "配置: configs/infer_ee_chunk_delta_real.yaml"
Write-Host "URDF: so101_sim/so101_new_calib_with_handeye_real.urdf"
Write-Host "解释器: $python`n"

& $python infer_ee_chunk_delta_real.py @args
exit $LASTEXITCODE
