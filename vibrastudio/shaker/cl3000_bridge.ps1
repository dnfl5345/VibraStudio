# Bridge between VibraStudio (64-bit) and a KEYENCE CL-3000 confocal displacement controller on USB.
# Runs in 32-bit Windows PowerShell and uses the communication modules installed with CL-NavigatorN
# (Command.dll, CmnLib.dll). One JSON command per line on stdin, one JSON answer per line on stdout.
# Only reading commands are used: the controller's settings are never written.
#   status          -> first, count (the controller's running buffer of OUT values), value (current, counts)
#   read from, to   -> first, n, b64 (int32, little endian, counts of OUT 1)
#   quit
param([string]$Dir = 'C:\Program Files (x86)\KEYENCE\CL-NavigatorN')
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.Encoding]::UTF8

function Send($o) { [Console]::Out.WriteLine(($o | ConvertTo-Json -Compress -Depth 4)); [Console]::Out.Flush() }
function Reason($e) { while ($e.InnerException) { $e = $e.InnerException }; $c = ''; try { $c = " (controller code $($e.GetRecvCommandErrorCode()))" } catch {}; "$($e.GetType().Name)$c" }

try {
    if ([IntPtr]::Size -ne 4) { throw "the bridge must run in 32-bit PowerShell" }
    if (-not (Test-Path (Join-Path $Dir 'Command.dll'))) { throw "CL-NavigatorN is not installed ($Dir)" }
    Set-Location $Dir
    [Environment]::CurrentDirectory = $Dir
    $env:PATH = "$Dir;$env:PATH"
    $asm = [Reflection.Assembly]::LoadFrom((Join-Path $Dir 'Command.dll'))
    function T($n) { $asm.GetType("Keyence.LaserDisplacementSensor.Command.$n", $true) }
    $native = T 'Native.NativeMethods'
    Add-Type -Namespace VibraCl -Name Lib -MemberDefinition '[DllImport("CmnLib.dll")] public static extern void InitCmnLib(); [DllImport("CmnLib.dll")] public static extern void FinalizeCmnLib();'
    [VibraCl.Lib]::InitCmnLib()
    # CL-NavigatorN sets this once at start-up (value 1) before it connects.
    [void]$native::SetLimitControl([Enum]::ToObject((T 'LIMIT_CONTROL'), 1))
    $info = ([Activator]::CreateInstance((T 'ConnectionInformationFactory'))).CreateUsbConnectionInformation()
    $rc = $native::OpenConnection($info)
    if ($rc -ne 0) { throw "no USB connection to the CL-3000 (code $rc). Is it powered, plugged in, and is CL-NavigatorN closed?" }
    $cp = [Activator]::CreateInstance((T 'CommandProcedure'))
    $td = $cp.GetThroughData()
    $unit = "$($td.GetMinimumDisplayUnitList().GetMinimumDisplayUnit(0))"
    $st = $cp.ReadTrendStorageStatus().GetReceivedData()
    Send @{ ok = $true; ready = $true; unit = $unit; target_out = [int]$st.GetTargetOut(); storage = "$($st.GetStorageStatus())" }
} catch {
    Send @{ ok = $false; error = "CL-3000 bridge start: " + $_.Exception.Message }
    exit 1
}

function Status {
    $r = $cp.ReadTrendStorageStatus().GetReceivedData()
    $v = $cp.GetThroughData().GetThroughValueList().GetThroughValue(0).MeasurementValue
    @{ ok = $true; first = [long]$r.GetEarliestIndexOfControllerStorageData(); count = [long]$r.GetCountOfControllerStorageData(); value = [int]$v; storage = "$($r.GetStorageStatus())" }
}

function ReadRange([long]$from, [long]$to) {
    $r = $cp.ReadTrendStorageStatus().GetReceivedData()
    $first = [long]$r.GetEarliestIndexOfControllerStorageData(); $end = $first + [long]$r.GetCountOfControllerStorageData()
    if ($to -le 0 -or $to -gt $end) { $to = $end }
    if ($from -lt $first) { $from = $first }
    $n = [int][math]::Max(0, $to - $from)
    $vals = New-Object 'int[]' $n
    $k = 0; $idx = $from; $calls = 0
    while ($k -lt $n -and $calls -lt 400) {
        $g = $cp.SendGetDataTrendStorage([uint32]$idx, [uint32]($n - $k)).GetReceivedData(); $calls++
        $got = [int]$g.GetCountOfReadStorageData()
        if ($got -le 0) { break }
        $i0 = [long]$g.GetEarliestIndexOfReadStorageData()
        if ($k -eq 0 -and $i0 -ne $idx) { $from = $i0; $idx = $i0 }       # the buffer moved on: start where it starts now
        for ($i = 0; $i -lt $got -and $k -lt $n; $i++) { $vals[$k] = $g.GetReceivedMeasuredData($i).GetReceivedMeasuredOutData()[0].GetMeasuredData(); $k++ }
        $idx += $got
    }
    $bytes = New-Object 'byte[]' ($k * 4)
    [Buffer]::BlockCopy($vals, 0, $bytes, 0, $k * 4)
    @{ ok = $true; first = $from; n = $k; end = $end; b64 = [Convert]::ToBase64String($bytes) }
}

try {
    while ($true) {
        $line = [Console]::In.ReadLine()
        if ($null -eq $line) { break }
        $line = $line.Trim()
        if (-not $line) { continue }
        try {
            $c = $line | ConvertFrom-Json
            switch ($c.cmd) {
                'status' { Send (Status) }
                'read' { Send (ReadRange ([long]$c.from) ([long]$c.to)) }
                'quit' { Send @{ ok = $true }; return }
                default { Send @{ ok = $false; error = "unknown command $($c.cmd)" } }
            }
        } catch { Send @{ ok = $false; error = (Reason $_.Exception) + ": " + $_.Exception.Message } }
    }
} finally {
    try { [void]$native::CloseConnection() } catch {}
    try { [VibraCl.Lib]::FinalizeCmnLib() } catch {}
}
