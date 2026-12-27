# Windows PowerShell. Use only a dedicated local kind cluster and an isolated kubeconfig.
# -Namespace keeps a trial version apart from the running one: other database, other storage, same cluster.
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-z0-9][a-z0-9-]{0,29}$')][string]$Version,
    [ValidatePattern('^[a-z0-9][a-z0-9-]{0,29}$')][string]$Namespace = 'default'
)
$ErrorActionPreference = 'Stop'
function Invoke-CheckedTool {
    param([string]$Tool, [string[]]$Arguments)
    # Windows PowerShell maps redirected Docker progress on stderr to ErrorRecord.
    # Only the native exit status distinguishes progress from a failed build.
    $ErrorActionPreference = 'Continue'
    $null = Get-Command $Tool -ErrorAction Stop
    & $Tool @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Tool failed ($LASTEXITCODE)" }
}
if (-not (Test-Path ".runtime/releases/$Version/manifest.json")) { throw 'Build the model bundle first.' }
$cfg = Join-Path $PWD '.runtime/kind-config'
$k = @('--kubeconfig', $cfg, '--context', 'kind-newsbrief', '--namespace', $Namespace)
Invoke-CheckedTool kubectl ($k + @('get','nodes'))
$found = & kubectl @k get namespace $Namespace --ignore-not-found -o name
if ($LASTEXITCODE -ne 0) { throw 'Cannot read the cluster' }
if (-not $found) { Invoke-CheckedTool kubectl ($k + @('create','namespace',$Namespace)) }
$image = "newsbrief:$Version"
$job = "newsbrief-check-$Version"
$exists = & kubectl @k get job $job --ignore-not-found -o name
if ($LASTEXITCODE -ne 0 -or $exists) { throw 'Each rollout needs a new version name.' }
Invoke-CheckedTool docker @('build', '--build-arg', "RELEASE=$Version", '-t', $image, '.')
Invoke-CheckedTool kind @('load', 'docker-image', $image, '--name', 'newsbrief')

# PostgreSQL holds announcements, verdicts and reviews. The password is random and only lives in the cluster.
$secret = & kubectl @k get secret newsbrief-db --ignore-not-found -o name
if ($LASTEXITCODE -ne 0) { throw 'Cannot read the cluster' }
if (-not $secret) {
    $bytes = New-Object byte[] 24
    [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $password = -join ($bytes | ForEach-Object { $_.ToString('x2') })
    @"
apiVersion: v1
kind: Secret
metadata: {name: newsbrief-db}
stringData:
  password: $password
  url: postgresql://postgres:$password@newsbrief-db:5432/newsbrief
"@ | & kubectl @k apply -f -
    if ($LASTEXITCODE -ne 0) { throw 'Cannot create the database secret' }
}
Invoke-CheckedTool kubectl ($k + @('apply','-f','deploy/postgres.yaml'))
Invoke-CheckedTool kubectl ($k + @('rollout','status','statefulset/newsbrief-db','--timeout=180s'))
foreach ($step in @('gate','desk')) {
    $source = Get-Content -Raw -Encoding UTF8 "deploy/$step.yaml"
    $source.Replace('newsbrief:v1',$image).Replace('newsbrief-check-v1',$job).Replace('/releases/v1',"/releases/$Version") | & kubectl @k apply -f -
    if ($LASTEXITCODE -ne 0) { throw "Cannot apply $step" }
    if ($step -eq 'gate') {
        Invoke-CheckedTool kubectl ($k + @('wait','--for=condition=complete',"job/$job",'--timeout=910s'))
    }
}
Invoke-CheckedTool kubectl ($k + @('rollout','status','deployment/newsbrief','--timeout=330s'))
Invoke-CheckedTool kubectl ($k + @('create','job',"refresh-$Version",'--from=cronjob/newsbrief-feeds'))
Invoke-CheckedTool kubectl ($k + @('create','job',"sources-$Version",'--from=cronjob/newsbrief-sources'))
