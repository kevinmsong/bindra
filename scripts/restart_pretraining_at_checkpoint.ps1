param([Parameter(Mandatory=$true)][int]$WorkerPid,
      [Parameter(Mandatory=$true)][int]$PretrainPid,
      [Parameter(Mandatory=$true)][string]$RunRoot,
      [ValidateSet('pretrain','benchmark','optimization')][string]$TrainerKind='pretrain')
$ErrorActionPreference = 'Stop'
$normalizedRoot = $RunRoot.Replace('\','/')
$inventory = @(Get-CimInstance Win32_Process)
$trainerText = if ($TrainerKind -eq 'benchmark') { '-m bindra manuscript benchmark' } elseif ($TrainerKind -eq 'optimization') { '-m bindra manuscript optimize-davis' } else { '-m bindra pretrain' }
foreach ($expected in @(@{Id=$WorkerPid;Text='-m bindra manuscript broad'},@{Id=$PretrainPid;Text=$trainerText})) {
    $item = $inventory | Where-Object ProcessId -EQ $expected.Id
    if (!$item -or !$item.CommandLine.Contains($expected.Text) -or !$item.CommandLine.Replace('\','/').Contains($normalizedRoot)) {
        throw "Worker identity changed for PID $($expected.Id); refusing to stop it"
    }
}
$selected = [System.Collections.Generic.List[object]]::new()
$queue = [System.Collections.Generic.Queue[int]]::new()
$queue.Enqueue($WorkerPid)
$queue.Enqueue($PretrainPid)
$seen = [System.Collections.Generic.HashSet[int]]::new()
while ($queue.Count -gt 0) {
    $taskPid = $queue.Dequeue()
    if (!$seen.Add($taskPid)) { continue }
    $item = $inventory | Where-Object ProcessId -EQ $taskPid
    if (!$item) { continue }
    if ($item.CommandLine -match 'training_progress') { continue }
    $selected.Add($item)
    foreach ($child in @($inventory | Where-Object ParentProcessId -EQ $taskPid)) { $queue.Enqueue($child.ProcessId) }
}
# Stop the supervisor first so it cannot advance to another GPU stage.
foreach ($item in $selected) {
    $current = Get-CimInstance Win32_Process -Filter "ProcessId=$($item.ProcessId)"
    if (!$current) { continue }
    if ($current.CreationDate -ne $item.CreationDate -or $current.CommandLine -ne $item.CommandLine) {
        throw "PID $($item.ProcessId) was reused; refusing to stop it"
    }
    # A launcher may exit naturally between the identity check and this call.
    # The subsequent fresh inventory detects actual termination failures.
    Stop-Process -Id $item.ProcessId -Force -ErrorAction SilentlyContinue
}
# Windows launcher wrappers can take a moment to exit after their child does.
$selectedIds = [System.Collections.Generic.HashSet[int]]::new()
foreach ($item in $selected) { [void]$selectedIds.Add($item.ProcessId) }
$exitDeadline = [DateTime]::UtcNow.AddSeconds(10)
do {
    Start-Sleep -Milliseconds 300
    $alive = @(Get-CimInstance Win32_Process | Where-Object { $selectedIds.Contains($_.ProcessId) })
} while ($alive.Count -gt 0 -and [DateTime]::UtcNow -lt $exitDeadline)
if ($alive.Count) { throw 'Some original workers remain; do not start another GPU worker' }
@{stopped=@($selected | ForEach-Object ProcessId);remaining=@()} | ConvertTo-Json -Compress
