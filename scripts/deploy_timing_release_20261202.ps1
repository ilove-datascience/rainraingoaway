[CmdletBinding()]
param(
    [string]$Repository = 'S:\rainraingoaway',
    [string]$ReleaseCommit = '00e269f2d0f0225146ecc27df815ce4b410008cc'
)

# Run on the remote desktop. Preserves the running image until all checks pass.
$ErrorActionPreference = 'Stop'
function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed (exit $LASTEXITCODE)." }
}

if (!(Test-Path -LiteralPath (Join-Path $Repository '.git'))) {
    throw "Expected the existing repository at $Repository. No deployment performed."
}
Set-Location -LiteralPath $Repository
$resolvedRepository = (Resolve-Path -LiteralPath $Repository).Path
$gitRoot = (Invoke-Checked git @('rev-parse', '--show-toplevel')).Trim()
if ([IO.Path]::GetFullPath($gitRoot) -ne [IO.Path]::GetFullPath($resolvedRepository)) {
    throw 'Repository root does not match the requested target.'
}
if (!(Test-Path -LiteralPath 'compose.bot.yaml')) { throw 'Missing existing compose.bot.yaml.' }
$beforeCommit = (Invoke-Checked git @('rev-parse', 'HEAD')).Trim()
$dirty = @(Invoke-Checked git @('status', '--porcelain', '--untracked-files=no'))
if ($dirty.Count) {
    $dirty | Write-Output
    throw 'Tracked remote changes exist. Preserve/review them before deployment; nothing was overwritten.'
}

$compose = @('compose', '-f', 'compose.bot.yaml')
$containerIds = @(Invoke-Checked docker ($compose + @('ps', '-q', 'bot')))
if ($containerIds.Count -ne 1) { throw 'Expected one running bot container for an explicit rollback image.' }
$oldContainer = $containerIds[0].Trim()
$oldImage = (Invoke-Checked docker @('inspect', '--format', '{{.Image}}', $oldContainer)).Trim()
$oldState = (Invoke-Checked docker @('inspect', '--format', '{{.State.Status}}', $oldContainer)).Trim()
if ($oldState -ne 'running') { throw "Existing bot is $oldState; inspect it before replacing it." }
$imageNames = @(Invoke-Checked docker ($compose + @('config', '--images')) | Select-Object -Unique)
if ($imageNames.Count -ne 1) { throw 'Unexpected multi-image compose configuration; inspect before rollout.' }
$imageName = $imageNames[0].Trim()
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$rollbackTag = "rainraingoaway-bot:rollback-timing-$stamp"
Invoke-Checked docker @('image', 'tag', $oldImage, $rollbackTag)
$assets = @('models\model_best_latest.pkl', 'models\normalization_stats.json')
$assetHashes = @{}
foreach ($asset in $assets) {
    if (!(Test-Path -LiteralPath $asset)) { throw "Missing production asset $asset; no model substitution allowed." }
    $assetHashes[$asset] = (Get-FileHash -LiteralPath $asset -Algorithm SHA256).Hash
}
$logFolder = Join-Path $Repository 'logs'
if (!(Test-Path -LiteralPath $logFolder)) { New-Item -ItemType Directory -Path $logFolder | Out-Null }
$recordPath = Join-Path $logFolder "timing-release-$stamp.json"
$priorLogs = Join-Path $logFolder "timing-release-$stamp-before"
New-Item -ItemType Directory -Path $priorLogs | Out-Null
Get-ChildItem -LiteralPath $logFolder -File -Filter 'rainraingoaway.log*' |
    Copy-Item -Destination $priorLogs
$record = [ordered]@{
    started_at = (Get-Date).ToUniversalTime().ToString('o')
    before_commit = $beforeCommit; target_commit = $ReleaseCommit
    old_container = $oldContainer; old_image = $oldImage; rollback_tag = $rollbackTag
    image_name = $imageName; asset_sha256 = $assetHashes; prior_logs = $priorLogs; status = 'preflight'
}
$record | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $recordPath -Encoding UTF8
$rolloutAttempted = $false
try {
    Invoke-Checked git @('fetch', 'origin', 'main')
    Invoke-Checked git @('merge-base', '--is-ancestor', $beforeCommit, $ReleaseCommit)
    Invoke-Checked git @('merge', '--ff-only', $ReleaseCommit)
    $afterCommit = (Invoke-Checked git @('rev-parse', 'HEAD')).Trim()
    if ($afterCommit -ne $ReleaseCommit) { throw 'Checkout differs from the tested release.' }
    # Compose settings must remain identical for this diagnostic-only rollout.
    $configChanges = @(Invoke-Checked git @('diff', '--name-only', $beforeCommit, $ReleaseCommit, '--', 'compose.bot.yaml'))
    if ($configChanges.Count) { throw 'Compose configuration changed; inspect/merge it before restarting.' }
    foreach ($asset in $assets) {
        if ((Get-FileHash -LiteralPath $asset -Algorithm SHA256).Hash -ne $assetHashes[$asset]) {
            throw "Production asset changed: $asset. Bot was not restarted."
        }
    }
    Invoke-Checked docker ($compose + @('build', 'bot'))
    Invoke-Checked docker ($compose + @('run', '--rm', '--no-deps', 'bot', '--check'))
    $schemaCheck = "import sys; sys.path.insert(0, '/app/scripts'); from run_bot_service import prepare_database; prepare_database(); print('Database schema check passed; no migration')"
    Invoke-Checked docker ($compose + @('run', '--rm', '--no-deps', '--entrypoint', 'python', 'bot', '-c', $schemaCheck))
    $rolloutAttempted = $true
    Invoke-Checked docker ($compose + @('up', '-d', '--no-deps', 'bot'))
    # Bounded stability check, not a claim of rain-warning skill or log completeness.
    for ($i = 0; $i -lt 6; $i++) {
        Start-Sleep -Seconds 5
        $newIds = @(Invoke-Checked docker ($compose + @('ps', '-q', 'bot')))
        if ($newIds.Count -ne 1) { throw 'New bot container is absent.' }
        $state = (Invoke-Checked docker @('inspect', '--format', '{{.State.Status}} {{.RestartCount}}', $newIds[0])).Trim()
        if ($state -ne 'running 0') { throw "New bot is not stable: $state" }
    }
    $record.status = 'running_30_seconds_runtime_evidence_pending'
    $record['new_container'] = $newIds[0]
    $record['new_image'] = (Invoke-Checked docker @('inspect', '--format', '{{.Image}}', $newIds[0])).Trim()
    $record['finished_at'] = (Get-Date).ToUniversalTime().ToString('o')
    $record | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $recordPath -Encoding UTF8
    Invoke-Checked docker ($compose + @('ps', 'bot'))
    & docker @compose logs --tail 150 bot 2>&1 |
        Select-String 'RAIN_TIMING|Application started|Loading model checkpoint|Database schema|Traceback|ERROR'
    Write-Output "Release $ReleaseCommit is running. Rollback image: $rollbackTag"
    Write-Output "Saved release record: $recordPath"
    Write-Output 'Next: verify ordinary fresh forecasts and preserve timing logs; this is not a live-quality pass.'
} catch {
    $failure = $_
    $record.status = 'failed'
    $record['error'] = $failure.Exception.Message
    if ($rolloutAttempted) {
        try {
            Invoke-Checked docker @('image', 'tag', $oldImage, $imageName)
            Invoke-Checked docker ($compose + @('up', '-d', '--no-deps', 'bot'))
            $record.status = 'failed_restored_previous_image'
        } catch {
            $record.status = 'failed_rollback_needs_attention'
            $record['rollback_error'] = $_.Exception.Message
        }
    }
    $record | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $recordPath -Encoding UTF8
    throw $failure
}
