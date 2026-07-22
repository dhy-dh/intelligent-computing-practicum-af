param(
    [Parameter(Mandatory = $true)][int]$PausedPid,
    [Parameter(Mandatory = $true)][int]$BlockingPid,
    [Parameter(Mandatory = $true)][string]$LogPath
)

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class NativeProcessControl {
    [DllImport("ntdll.dll")]
    public static extern int NtSuspendProcess(IntPtr processHandle);
    [DllImport("ntdll.dll")]
    public static extern int NtResumeProcess(IntPtr processHandle);
}
"@

function Write-GuardLog([string]$Message) {
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') | $Message" | Add-Content -Encoding UTF8 $LogPath
}

$target = Get-Process -Id $PausedPid -ErrorAction SilentlyContinue
if (-not $target) {
    Write-GuardLog "Pause guard: target PID $PausedPid was not running."
    exit 2
}

$suspended = $false
try {
    if (Get-Process -Id $BlockingPid -ErrorAction SilentlyContinue) {
        $status = [NativeProcessControl]::NtSuspendProcess($target.Handle)
        if ($status -ne 0) {
            Write-GuardLog "Pause guard: failed to suspend PID $PausedPid; NTSTATUS=$status."
            exit 3
        }
        $suspended = $true
        Write-GuardLog "Pause guard: suspended PID $PausedPid until blocking PID $BlockingPid exits."
        while (Get-Process -Id $BlockingPid -ErrorAction SilentlyContinue) {
            Start-Sleep -Seconds 10
        }
    }
}
finally {
    if ($suspended) {
        $target = Get-Process -Id $PausedPid -ErrorAction SilentlyContinue
        if ($target) {
            $status = [NativeProcessControl]::NtResumeProcess($target.Handle)
            Write-GuardLog "Pause guard: resumed PID $PausedPid after blocker exit; NTSTATUS=$status."
        }
        else {
            Write-GuardLog "Pause guard: target PID $PausedPid exited while waiting."
        }
    }
}
