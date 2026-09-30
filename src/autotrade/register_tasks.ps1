# Registers weekday Windows scheduled tasks for the autotrade jobs. Run once in PowerShell:
#   powershell -ExecutionPolicy Bypass -File src\autotrade\register_tasks.ps1
# Remove later with:  Get-ScheduledTask -TaskName 'MC_Autotrade_*' | Unregister-ScheduledTask -Confirm:$false
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$bat  = Join-Path $root 'run_autotrade.bat'
$jobs = @(
  @{n='premarket'; t='08:35'}, @{n='openfill'; t='09:02'}, @{n='reconcile_am'; t='09:10'; j='reconcile'},
  @{n='select'; t='15:12'}, @{n='preclose'; t='15:17'}, @{n='close'; t='15:21'},
  @{n='reconcile_pm'; t='15:45'; j='reconcile'}, @{n='report'; t='18:30'}
)
foreach ($x in $jobs) {
  $job = if ($x.j) { $x.j } else { $x.n }
  $a = New-ScheduledTaskAction -Execute $bat -Argument $job -WorkingDirectory $root
  $tr = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At $x.t
  $s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -WakeToRun -ExecutionTimeLimit (New-TimeSpan -Minutes 10)
  Register-ScheduledTask -TaskName ("MC_Autotrade_" + $x.n) -Action $a -Trigger $tr -Settings $s -Force | Out-Null
  Write-Host ("registered MC_Autotrade_" + $x.n + " at " + $x.t)
}
