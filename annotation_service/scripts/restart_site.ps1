$ErrorActionPreference = 'SilentlyContinue'
$root = 'E:\D-date\aaa\zhonghaiwuyehezuoxitong\annotation_service'
$vbs = Join-Path $root 'scripts\start_service.vbs'
$ts = 'C:\Program Files\Tailscale\tailscale.exe'
$site = 'https://ai-labeling-system.pages.dev'

Write-Host ''
Write-Host '=== 启动缺陷标注网站 ===' -ForegroundColor Cyan
Write-Host ''
Write-Host '[1/3] 启动本地标注服务（后台）...'

# 已经在运行就不重复启动
$running = $false
$busy = Get-NetTCPConnection -LocalPort 8020 -State Listen
if ($busy) { $running = $true }

if (-not $running) {
    Start-Process -FilePath 'wscript.exe' -ArgumentList ('"' + $vbs + '"') -WindowStyle Hidden
}

Write-Host '[2/3] 等待服务就绪（最多 80 秒）...'
$resp = $null
for ($i = 0; $i -lt 40; $i++) {
    try {
        $resp = Invoke-WebRequest 'http://127.0.0.1:8020/api/health' -UseBasicParsing -TimeoutSec 3
        if ($resp.StatusCode -eq 200) { break }
    } catch { $resp = $null }
    Start-Sleep -Seconds 2
}

if (-not $resp) {
    Write-Host ''
    Write-Host '本地服务启动失败，请把下面的日志发给维护者：' -ForegroundColor Red
    Write-Host (Join-Path $root 'data\service.log')
    Read-Host '按回车退出'
    exit 1
}
Write-Host ('      本地服务正常：' + $resp.Content)

Write-Host '[3/3] 检查公网通道并打开网站...'
if (Test-Path $ts) {
    & $ts funnel --bg 8020 | Out-Null
}
Start-Process $site

Write-Host ''
Write-Host '完成。浏览器会自动打开，首次加载可能需要 5-10 秒。' -ForegroundColor Green
Write-Host '如果页面打不开，等 20 秒后刷新一次。'
Start-Sleep -Seconds 3
