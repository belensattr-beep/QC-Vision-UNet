param(
    [string]$Data = "data",
    [string]$Runs = "runs",
    [int]$Seed = 42,
    [int]$Epochs = 100,
    [int]$Batch = 8,
    [int]$Workers = 0,
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
$stamp = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssfffZ")
$id = [Guid]::NewGuid().ToString("N").Substring(0, 8)
$output = Join-Path $Runs "ablacion-$stamp-$id"
foreach ($mode in @("both", "diffuse", "raking")) {
    $run = Join-Path $output $mode
    & $Python -m src.train $Data $run --mode $mode --seed $Seed --epochs $Epochs --batch $Batch --workers $Workers
    if ($LASTEXITCODE -ne 0) { throw "Entrenamiento fallido: $mode" }
    & $Python -m src.eval $Data (Join-Path $run "best.pt") (Join-Path $run "calibration.json")
    if ($LASTEXITCODE -ne 0) { throw "Calibración fallida: $mode" }
}
Write-Output "Ablación calibrada: $output. Evalúa test cuando el protocolo esté congelado."

