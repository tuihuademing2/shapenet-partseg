param(
    [string]$ConfigRoot = "configs/ablation",
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"

foreach ($experiment in @("E1", "E2", "E3", "E4")) {
    $configList = Join-Path (Join-Path $ConfigRoot $experiment) "config_list.txt"
    if (-not (Test-Path -LiteralPath $configList -PathType Leaf)) {
        throw "Missing $configList; run generate_experiment_configs.py first"
    }
    foreach ($configPath in Get-Content -LiteralPath $configList) {
        if ([string]::IsNullOrWhiteSpace($configPath)) { continue }
        Write-Host "Running $configPath"
        & $Python train.py --config $configPath
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $Python scripts/plot_history.py --config $configPath
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
