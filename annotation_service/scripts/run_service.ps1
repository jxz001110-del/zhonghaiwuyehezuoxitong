# 常驻运行标注服务：端口空闲时启动 uvicorn，进程退出后自动重启
$dir = 'E:\D-date\aaa\zhonghaiwuyehezuoxitong\annotation_service'
$python = 'E:\D-date\aaa\zhonghaiwuyehezuoxitong\.venv\Scripts\python.exe'
$log = Join-Path $dir 'data\service.log'
Set-Location $dir
Add-Content -Path $log -Value "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] keeper started"
while ($true) {
    $busy = Get-NetTCPConnection -LocalPort 8020 -State Listen -ErrorAction SilentlyContinue
    if (-not $busy) {
        Add-Content -Path $log -Value "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] starting uvicorn"
        & $python -m uvicorn app:app --host 127.0.0.1 --port 8020 --log-level warning *>> $log
        Add-Content -Path $log -Value "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] uvicorn exited"
    }
    Start-Sleep -Seconds 10
}
