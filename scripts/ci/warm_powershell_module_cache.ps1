# Leave Windows PowerShell's module analysis cache warm for the test processes.
#
# The first cmdlet a fresh powershell.exe autoloads makes it analyse every module on
# PSModulePath (Az, AWS, Graph on the hosted images: ~22s on the arm64 runners).
# PowerShell writes that analysis to the cache from a timer ~10s later, so a process
# that exits right after its first cmdlet, which is every PowerShell child a test
# spawns, never saves it and the next one pays the 22s again. When the analysis ran
# here, stay up until the cache file is rewritten. A warm cache returns at once.
Get-ChildItem . | Out-Null
$analysed = Get-Date
$process = Get-Process -Id $PID
$analysis = ($analysed - $process.StartTime).TotalSeconds
$cache = $env:PSModuleAnalysisCachePath
if (-not $cache) { $cache = Join-Path $env:LOCALAPPDATA 'Microsoft\Windows\PowerShell\ModuleAnalysisCache' }
$saved = $analysis -le 5  # already warm: nothing new to save
# Wait for a write AFTER the analysis: while it is still running, a cold process rewrites
# the cache once with the content it loaded (seen ~13 s after start on arm64). Exiting on
# that write left every later launch cold. The real save follows ~9 s after the analysis.
for ($i = 0; -not $saved -and $i -lt 60; $i++) {
    $saved = (Test-Path $cache) -and (Get-Item $cache).LastWriteTime -gt $analysed
    if (-not $saved) { Start-Sleep -Milliseconds 500 }
}
if ($saved) {
    Write-Host ("module analysis cache ready; this launch analysed for {0:N1}s" -f $analysis)
} else {
    # Not fatal: the tests still run, each PowerShell child paying the cold start.
    Write-Host ("::warning::PowerShell did not save its module analysis cache to {0} within 30s; Windows tests will start PowerShell cold" -f $cache)
}
