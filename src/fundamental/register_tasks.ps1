# Registers weekday Windows scheduled tasks for the fundamental-model bot. Run once in PowerShell:
#   powershell -ExecutionPolicy Bypass -File src\fundamental\register_tasks.ps1
# Remove later with:  Get-ScheduledTask -TaskName 'MC_Fund_*' | Unregister-ScheduledTask -Confirm:$false
# Each job checks the date itself: refresh runs only on the evening before the month's last trading day,
# rebalance only on the month's last trading day 15:20-15:28. Other days they exit immediately.
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$bat  = Join-Path $root 'run_fund.bat'
$jobs = @(
  @{n='refresh'; t='20:30'}, @{n='rebalance'; t='15:21'}, @{n='reconcile'; t='15:45'}
)
foreach ($x in $jobs) {
  $a = New-ScheduledTaskAction -Execute $bat -Argument $x.n -WorkingDirectory $root
  $tr = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At $x.t
  $lim = if ($x.n -eq 'refresh') { 60 } else { 10 }
  $s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -WakeToRun -ExecutionTimeLimit (New-TimeSpan -Minutes $lim)
  Register-ScheduledTask -TaskName ("MC_Fund_" + $x.n) -Action $a -Trigger $tr -Settings $s -Force | Out-Null
  Write-Host ("registered MC_Fund_" + $x.n + " at " + $x.t)
}
