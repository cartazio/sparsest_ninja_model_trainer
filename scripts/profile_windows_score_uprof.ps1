$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
$uprof = 'C:\Program Files\AMD\AMDuProf\bin\AMDuProfCLI.exe'
$exe = Get-ChildItem -LiteralPath (Join-Path $repo 'target\profiling\deps') `
    -Filter 'streaming_sink_attention-*.exe' |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
if (-not $exe) {
    throw 'native profiling benchmark executable is missing'
}

$env:SPARSE_ENABLE_LAYOUT_ADDRESS_RUN = '1'
$env:SPARSE_LAYOUT_TOKENS = '513'
$env:SPARSE_CONTEXT_TOKENS = '513'
$env:SPARSE_LAYOUT_SUPPORT = 'sink_plus_band'
$env:SPARSE_LAYOUT_SCHEDULE = 'all'
$env:SPARSE_CPU_AFFINITY = 'cpu0'

$output = Join-Path $repo 'benches\results\uprof_native_n513_assess'
$log = Join-Path $repo 'benches\results\uprof_native_n513_assess.log'
$filter = 'layout_address_run_compute_only/layout/sink_plus_band/all/indexed/1t/n513'

$ErrorActionPreference = 'Continue'
& $uprof collect --config assess -o $output `
    $exe.FullName $filter --bench --profile-time 15 *>&1 |
    Tee-Object -FilePath $log
$profileStatus = $LASTEXITCODE
"exit_code=$profileStatus" | Add-Content -LiteralPath $log
exit $profileStatus
