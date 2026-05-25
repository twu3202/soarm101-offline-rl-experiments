# Real-arm eval for Residual IQL on SO-ARM101 + SmolVLA v2.
#
# Two A/B test modes:
#   smolvla_only  : baseline (SmolVLA chunks alone, current 70% production)
#   residual_iql  : SmolVLA + Residual IQL f=0.5 correction (our final method)
#   both          : run smolvla_only then residual_iql back-to-back for direct A/B
#
# Each episode: 20s default, manual success rating after each.
# Output: D:\soarm101\rl_residual\real_arm_eval\<timestamp>_<mode>\
#   - ep00.mp4, ep01.mp4, ... (front camera videos)
#   - ep00.npz, ep01.npz, ... (state/action/base_action/residual trajectories)
#   - summary.json
#
# Usage:
#   .\eval_real_arm.ps1                                     # both modes, 5 ep each
#   .\eval_real_arm.ps1 -Mode residual_iql -NumEpisodes 10  # 10 ep, residual only
#   .\eval_real_arm.ps1 -Mode smolvla_only -NumEpisodes 5   # baseline only
#   .\eval_real_arm.ps1 -ResidualCkpt "...\residual_iql_f03\residual_iql_final.pt"  # try f=0.3

param(
    [ValidateSet("smolvla_only", "residual_iql", "both")]
    [string]$Mode = "both",
    [string]$SmolvlaCkpt = "D:\soarm101\outputs\smolvla_napkin_v2\checkpoints\160000\pretrained_model",
    [string]$ResidualCkpt = "D:\soarm101\rl_residual\runs\residual_iql_f05\residual_iql_final.pt",
    [int]$NumEpisodes = 5,
    [int]$EpisodeTimeS = 20,
    [int]$ResetTimeS = 10,
    [string]$Task = "Hand me the blue napkin",
    [string]$FollowerPort = "COM4",
    [string]$FollowerId = "my_awesome_follower_arm",
    [int]$HandeyeIndex = 1,
    [int]$FrontIndex = 0,
    [int]$Fps = 30
)

$ErrorActionPreference = "Stop"
$pythonExe = "C:\Users\asus\miniconda3\envs\lerobot\python.exe"
if (-not (Test-Path $pythonExe)) { Write-Error "lerobot env python not found at $pythonExe"; exit 1 }
if (-not (Test-Path $SmolvlaCkpt)) { Write-Error "SmolVLA ckpt not found: $SmolvlaCkpt"; exit 1 }
if (($Mode -ne "smolvla_only") -and (-not (Test-Path $ResidualCkpt))) {
    Write-Error "Residual IQL ckpt not found: $ResidualCkpt"; exit 1
}

# Kill leftover Python processes (free COM/cameras)
Write-Host "Killing leftover Python processes..." -ForegroundColor Cyan
Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Milliseconds 500

Write-Host ""
Write-Host "=== Real-Arm Residual IQL Eval ===" -ForegroundColor Green
Write-Host "  Mode         : $Mode"
Write-Host "  SmolVLA ckpt : $SmolvlaCkpt"
if ($Mode -ne "smolvla_only") {
    Write-Host "  Residual ckpt: $ResidualCkpt"
}
Write-Host "  Episodes     : $NumEpisodes x ${EpisodeTimeS}s  (+ ${ResetTimeS}s reset)"
Write-Host "  Task         : $Task"
Write-Host "  Follower     : $FollowerPort  (id=$FollowerId)"
Write-Host "  Cameras      : handeye=$HandeyeIndex front=$FrontIndex @ ${Fps}fps"
Write-Host ""

$env:PYTHONUNBUFFERED = "1"
& $pythonExe "D:\soarm101\rl_residual\eval_residual_iql.py" `
    --mode $Mode `
    --smolvla_ckpt $SmolvlaCkpt `
    --residual_ckpt $ResidualCkpt `
    --num_episodes $NumEpisodes `
    --episode_time_s $EpisodeTimeS `
    --reset_time_s $ResetTimeS `
    --task $Task `
    --follower_port $FollowerPort `
    --follower_id $FollowerId `
    --handeye_index $HandeyeIndex `
    --front_index $FrontIndex `
    --fps $Fps

$exitCode = $LASTEXITCODE
Write-Host ""
if ($exitCode -eq 0) {
    Write-Host "Eval complete. Output in: D:\soarm101\rl_residual\real_arm_eval\" -ForegroundColor Green
} else {
    Write-Host "Eval exited with code $exitCode" -ForegroundColor Red
}
exit $exitCode
