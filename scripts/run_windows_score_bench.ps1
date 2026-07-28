$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
$vcvars = 'C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$cargo = Join-Path $env:USERPROFILE '.cargo\bin\cargo.exe'

if (-not (Test-Path -LiteralPath $vcvars)) {
    throw "MSVC environment script is missing: $vcvars"
}
if (-not (Test-Path -LiteralPath $cargo)) {
    throw "Windows cargo is missing: $cargo"
}

$configured = & cmd.exe /d /s /c "`"$vcvars`" >nul && set"
foreach ($entry in $configured) {
    $name, $value = $entry -split '=', 2
    if ($name -and $null -ne $value) {
        Set-Item -LiteralPath "Env:$name" -Value $value
    }
}

Push-Location $repo
try {
    & $cargo build --locked --profile profiling --bench streaming_sink_attention
    if ($LASTEXITCODE -ne 0) {
        throw "native benchmark build failed with exit code $LASTEXITCODE"
    }

    $bench = Get-ChildItem -LiteralPath 'target\profiling\deps' `
        -Filter 'streaming_sink_attention-*.exe' |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if (-not $bench) {
        throw 'native benchmark executable was not produced'
    }

    $env:SPARSE_ENABLE_LAYOUT_ADDRESS_RUN = '1'
    $env:SPARSE_LAYOUT_TOKENS = '513'
    $env:SPARSE_CONTEXT_TOKENS = '513'
    $env:SPARSE_LAYOUT_SUPPORT = 'sink_plus_band'
    $env:SPARSE_LAYOUT_SCHEDULE = 'all'
    $env:SPARSE_CPU_AFFINITY = 'cpu0'
    $filter = 'layout_address_run_compute_only/layout/sink_plus_band/all/indexed/1t/n513'

    $process = Start-Process -FilePath $bench.FullName `
        -ArgumentList @($filter, '--bench') `
        -NoNewWindow -PassThru
    $process.ProcessorAffinity = [IntPtr]1
    $process.WaitForExit()
    exit $process.ExitCode
}
finally {
    Pop-Location
}
