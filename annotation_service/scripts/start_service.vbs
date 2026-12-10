' Start the annotation service keeper in background (no window)
Set sh = CreateObject("WScript.Shell")
sh.Run "powershell.exe -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File ""E:\D-date\aaa\zhonghaiwuyehezuoxitong\annotation_service\scripts\run_service.ps1""", 0, False
