<#
Run a WSL script while keeping Windows from going to sleep, e.g. a long training run on a laptop.
The display stays on too, so the screen doesn't lock by itself: when it turns off, laptops with Modern Standby enter it,
which keeps the run going but cuts the GPU's power (training ran at less than half speed). Start this while the
display is on, dim it if you like, and don't close the lid or press the power button.
    powershell -ExecutionPolicy Bypass -File scripts\run_awake.ps1 /home/me/train.sh [-Distro Ubuntu-24.04]
#>
param([Parameter(Mandatory = $true)][string]$Script, [string]$Distro = "Ubuntu-24.04")

Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
# ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED. Windows drops the request when this process ends.
if ([Win32.Power]::SetThreadExecutionState([uint32]2147483648 -bor [uint32]3) -eq 0) {
    Write-Warning "Windows refused the keep-awake request; the laptop may sleep during the run."
}
& wsl.exe -d $Distro -- bash -l $Script
exit $LASTEXITCODE
