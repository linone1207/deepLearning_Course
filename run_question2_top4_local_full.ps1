param(
    [ValidateSet("cpu", "cuda", "auto")]
    [string]$Device = "cpu",
    [int]$BatchSize = 16
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = "S:\Anaconda\envs\huaweibei\python.exe"
$Config = Join-Path $ProjectRoot "config.autodl.v4_top4.json"
$Checkpoint = Join-Path $ProjectRoot "runs\v4_top4_full_pipeline\with_moe\best_model.pt"
$Builder = Join-Path $ProjectRoot "build_local_question2_results.py"
$OutputDir = Join-Path $ProjectRoot "question2_local_results_top4"
$AlignedPkl = "E:\huaweibei_e\E题数据\附件2-数据集特征文件\aligned_50.pkl"
$Attachment3 = "E:\huaweibei_e\E题数据\附件3-模态缺失特征样本\对齐版本"
$Bert = "C:\Users\linone\.cache\huggingface\hub\models--bert-base-uncased\snapshots\86b5e0934494bd15c9632b12f734a8a67f723594"

$Required = @($Python, $Config, $Checkpoint, $Builder, $AlignedPkl, $Attachment3, $Bert)
foreach ($Path in $Required) {
    if (-not (Test-Path -LiteralPath $Path)) {
        throw "缺少必需文件或目录：$Path"
    }
}

Write-Host "生成完整Top-4本地结果：验证集图01-05 + 附件3图06" -ForegroundColor Cyan
Write-Host "模型：6 experts, Top-k=4, seed=2026" -ForegroundColor Cyan
Write-Host "输出：$OutputDir" -ForegroundColor Cyan

Push-Location $ProjectRoot
try {
    & $Python -u $Builder `
        --config $Config `
        --checkpoint $Checkpoint `
        --device $Device `
        --output-dir $OutputDir `
        --bert-model $Bert `
        --aligned-pkl $AlignedPkl `
        --attachment3-dir $Attachment3 `
        --batch-size $BatchSize `
        --num-workers 0

    if ($LASTEXITCODE -ne 0) {
        throw "完整结果生成失败，Python退出码：$LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

$ExpectedFigures = @(
    "01_missing_rate_line.png",
    "02_missing_type_heatmap.png",
    "03_missing_position_bar.png",
    "04_validation_confusion_matrix.png",
    "05_validation_intensity_scatter.png",
    "06_attachment3_distribution.png"
)

Write-Host "`n图表检查：" -ForegroundColor Cyan
foreach ($Name in $ExpectedFigures) {
    $Figure = Join-Path (Join-Path $OutputDir "figures") $Name
    if (-not (Test-Path -LiteralPath $Figure)) {
        throw "缺少预期图表：$Figure"
    }
    Write-Host "[OK] $Name"
}

Write-Host "`n全部完成。图表目录：$(Join-Path $OutputDir 'figures')" -ForegroundColor Green
Write-Host "附件3预测：$(Join-Path $OutputDir 'predictions\attachment3_predictions.csv')" -ForegroundColor Green

