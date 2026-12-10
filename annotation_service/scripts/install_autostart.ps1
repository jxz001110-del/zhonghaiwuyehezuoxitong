$ErrorActionPreference = 'Stop'
$vbs = 'E:\D-date\aaa\zhonghaiwuyehezuoxitong\annotation_service\scripts\start_service.vbs'
$user = "$env:USERDOMAIN\$env:USERNAME"

$action = New-ScheduledTaskAction -Execute 'wscript.exe' -Argument ('"' + $vbs + '"')
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask -TaskName 'AI-Labeling-Service' -Action $action -Trigger $trigger `
    -Settings $settings -Description '缺陷标注服务常驻（uvicorn 8020）' -Force | Out-Null

Remove-ItemProperty -Path 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run' `
    -Name 'AI-Labeling-Service' -ErrorAction SilentlyContinue

Start-ScheduledTask -TaskName 'AI-Labeling-Service'
Write-Host ''
Write-Host '已注册计划任务 AI-Labeling-Service，并已尝试启动。'
Write-Host '登录 Windows 后会自动运行标注服务。'
Start-Sleep -Seconds 3
