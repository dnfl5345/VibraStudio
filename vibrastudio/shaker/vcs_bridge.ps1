# Bridge between VibraStudio (64-bit) and the ECON VCS remote-control COM server (32-bit, in-process).
# Runs in 32-bit Windows PowerShell. One JSON command per line on stdin, one JSON answer per line on stdout.
# The COM class is used without registration: an activation context built from a manifest next to a
# private copy of VCSCtrlSrv.dll (folder given as -ComDir).
param([Parameter(Mandatory = $true)][string]$ComDir)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:PATH = "$ComDir;$env:PATH"

function Send($o) { [Console]::Out.WriteLine(($o | ConvertTo-Json -Compress -Depth 4)); [Console]::Out.Flush() }

try {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class VcsActCtx {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    public struct ACTCTX { public int cbSize; public uint dwFlags; public string lpSource; public ushort wProcessorArchitecture; public ushort wLangId; public string lpAssemblyDirectory; public string lpResourceName; public string lpApplicationName; public IntPtr hModule; }
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)] public static extern IntPtr CreateActCtxW(ref ACTCTX a);
    [DllImport("kernel32.dll", SetLastError = true)] public static extern bool ActivateActCtx(IntPtr h, out IntPtr cookie);
    public static void Activate(string manifest, string dir) {
        ACTCTX a = new ACTCTX(); a.cbSize = Marshal.SizeOf(typeof(ACTCTX)); a.lpSource = manifest; a.lpAssemblyDirectory = dir; a.dwFlags = 0x004;
        IntPtr h = CreateActCtxW(ref a);
        if (h == new IntPtr(-1)) throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
        IntPtr c; if (!ActivateActCtx(h, out c)) throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
    }
}
'@
    if ([IntPtr]::Size -ne 4) { throw "the bridge must run in 32-bit PowerShell" }
    [VcsActCtx]::Activate((Join-Path $ComDir 'vcsctrl.manifest'), $ComDir)
    $vcs = New-Object -ComObject 'VCSCtrlSrv.VCSCtrlSrv_V5'
    $vcs.ConnectSrv()
    Send @{ ok = $true; ready = $true }
} catch {
    Send @{ ok = $false; error = "bridge start: " + $_.Exception.Message }
    exit 1
}

function Status {
    $s = @{}
    foreach ($p in 'TestType', 'RunStatus', 'AbortReason', 'LoopChan', 'TestLevel', 'DemandVal', 'CtrlVal', 'DriveVal',
                   'DrivePeak', 'TotalTime', 'TestTime', 'FullLevelTime', 'CurLevelTime', 'SchTotalItem', 'SchCurSch', 'SchCurItem') {
        try { $s[$p] = $vcs.$p } catch { $s[$p] = $null }
    }
    return $s
}

while ($true) {
    $line = [Console]::In.ReadLine()
    if ($null -eq $line) { break }
    $line = $line.Trim()
    if (-not $line) { continue }
    try {
        $c = $line | ConvertFrom-Json
        switch ($c.cmd) {
            'status'   { Send @{ ok = $true; status = (Status) } }
            'open'     { $vcs.OpenTest([string]$c.path); Send @{ ok = $true } }
            'start'    { $r = $vcs.StartTest(); Send @{ ok = $true; ret = $r } }
            'stop'     { $r = $vcs.StopTest(); Send @{ ok = $true; ret = $r } }
            'pause'    { $r = $vcs.PauseTest(); Send @{ ok = $true; ret = $r } }
            'continue' { $r = $vcs.ContinueTest(); Send @{ ok = $true; ret = $r } }
            'connect'  { $vcs.ConnectSrv(); Send @{ ok = $true } }
            'quit'     { Send @{ ok = $true }; exit 0 }
            default    { Send @{ ok = $false; error = "unknown command: " + $c.cmd } }
        }
    } catch {
        Send @{ ok = $false; error = $_.Exception.Message }
    }
}
