<#
.SYNOPSIS
Safely restore a verified PostgreSQL custom-format (-Fc) backup into a specified target database.

.DESCRIPTION
Enforces strict pre-restore checks and explicit confirmation gates:
- Verifies the archive with `pg_restore --list` prior to touching PostgreSQL.
- Requires explicit `-TargetDatabase` and matching `-ConfirmTarget`.
- Refuses restoring into the primary active database (`POSTGRES_DB`) unless `-AllowPrimaryRestore`
  is explicitly set AND interactive confirmation is typed.
- Never drops databases or schemas automatically, and never runs on application startup.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$BackupFile,

    [Parameter(Mandatory = $true)]
    [string]$TargetDatabase,

    [Parameter(Mandatory = $true)]
    [string]$ConfirmTarget,

    [Parameter(Mandatory = $false)]
    [switch]$AllowPrimaryRestore,

    [Parameter(Mandatory = $false)]
    [switch]$NoOwnerAndPrivileges,

    [Parameter(Mandatory = $false)]
    [string]$ComposeService = "postgres"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot

if ($TargetDatabase -notmatch '^[a-zA-Z_][a-zA-Z0-9_]{0,62}$') {
    throw "Invalid TargetDatabase identifier '$TargetDatabase'. Allowed pattern: ^[a-zA-Z_][a-zA-Z0-9_]{0,62}$"
}

if ($ConfirmTarget -cne $TargetDatabase) {
    throw "Confirmation mismatch: -ConfirmTarget must exactly match -TargetDatabase ('$TargetDatabase')."
}

if (-not (Test-Path -LiteralPath $BackupFile -PathType Leaf)) {
    throw "Backup file not found: $BackupFile"
}
$ResolvedBackupFile = (Resolve-Path -LiteralPath $BackupFile).Path
$BackupSize = (Get-Item -LiteralPath $ResolvedBackupFile).Length
if ($BackupSize -le 0) {
    throw "Backup file is empty (0 bytes): $ResolvedBackupFile"
}

function Invoke-ContainerCommand {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Service,
        [Parameter(Mandatory = $true)]
        [string]$ShellCommand,
        [Parameter(Mandatory = $false)]
        [string]$InputFilePath = ""
    )

    $escapedCmd = $ShellCommand.Replace('"', '\"')
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = "docker"
    $psi.WorkingDirectory = $RepoRoot
    $psi.Arguments = "compose exec -T $Service sh -c `"$escapedCmd`""
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.RedirectStandardInput = [bool]$InputFilePath

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    if (-not $proc.Start()) {
        throw "Failed to start docker compose process."
    }

    $stdoutTask = $proc.StandardOutput.ReadToEndAsync()
    $stderrTask = $proc.StandardError.ReadToEndAsync()

    if ($InputFilePath) {
        $inFs = [System.IO.File]::OpenRead($InputFilePath)
        try {
            $inFs.CopyTo($proc.StandardInput.BaseStream)
            $proc.StandardInput.BaseStream.Flush()
        }
        finally {
            $inFs.Dispose()
            $proc.StandardInput.Close()
        }
    }

    $proc.WaitForExit()
    return [PSCustomObject]@{
        ExitCode = $proc.ExitCode
        StdOut   = $stdoutTask.GetAwaiter().GetResult()
        StdErr   = $stderrTask.GetAwaiter().GetResult()
    }
}

# 1. Pre-flight PostgreSQL readiness & primary DB discovery
$readyRes = Invoke-ContainerCommand -Service $ComposeService -ShellCommand 'pg_isready -U "$POSTGRES_USER"'
if ($readyRes.ExitCode -ne 0) {
    throw "PostgreSQL container '$ComposeService' is not ready."
}

$primaryDbRes = Invoke-ContainerCommand -Service $ComposeService -ShellCommand 'printf "%s" "$POSTGRES_DB"'
$PrimaryDb = ($primaryDbRes.StdOut).Trim()

if ($TargetDatabase -eq $PrimaryDb -and -not $AllowPrimaryRestore) {
    throw "Refusing to restore directly into primary database '$PrimaryDb' without -AllowPrimaryRestore. Restore into a separate test database first."
}

# 2. Verify archive integrity before database operations
Write-Output "Verifying backup archive before restore: $ResolvedBackupFile"
$tocRes = Invoke-ContainerCommand -Service $ComposeService -ShellCommand 'pg_restore --list' -InputFilePath $ResolvedBackupFile
if ($tocRes.ExitCode -ne 0) {
    throw "Pre-restore archive check (pg_restore --list) failed: $($tocRes.StdErr)"
}

# 3. Verify target database exists (never automatically create or drop databases/schemas)
$dbExistsCmd = "psql -tAc `"SELECT 1 FROM pg_database WHERE datname = '$TargetDatabase'`" -U `"`$POSTGRES_USER`" -d postgres"
$existsRes = Invoke-ContainerCommand -Service $ComposeService -ShellCommand $dbExistsCmd
if ($existsRes.ExitCode -ne 0 -or $existsRes.StdOut.Trim() -ne "1") {
    throw "Target database '$TargetDatabase' does not exist. Create an empty target database manually before restoring (this script never creates or drops databases automatically)."
}

# 4. Check whether target database already has public tables
$tblCountCmd = "psql -tAc `"SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = 'public'`" -U `"`$POSTGRES_USER`" -d '$TargetDatabase'"
$tblRes = Invoke-ContainerCommand -Service $ComposeService -ShellCommand $tblCountCmd
if ($tblRes.ExitCode -ne 0) {
    throw "Unable to inspect target database '$TargetDatabase': $($tblRes.StdErr)"
}
$existingTableCount = [int]($tblRes.StdOut.Trim())

if ($TargetDatabase -eq $PrimaryDb -or $existingTableCount -gt 0) {
    Write-Warning "Target database '$TargetDatabase' currently contains $existingTableCount table(s) in schema 'public'."
    $expectedPhrase = "RESTORE $TargetDatabase"
    $typed = Read-Host "Type '$expectedPhrase' to confirm restoring into '$TargetDatabase'"
    if ($typed -cne $expectedPhrase) {
        throw "Restore aborted by user confirmation check."
    }
}

# 5. Execute transactional custom-format restore (never drops database/schema)
$restoreFlags = "-U `"`$POSTGRES_USER`" -d '$TargetDatabase' --single-transaction --exit-on-error"
if ($NoOwnerAndPrivileges) {
    $restoreFlags = "$restoreFlags --no-owner --no-privileges"
}
$restoreCmd = "pg_restore $restoreFlags"

Write-Output "Restoring backup into target database '$TargetDatabase'..."
$restoreRes = Invoke-ContainerCommand -Service $ComposeService -ShellCommand $restoreCmd -InputFilePath $ResolvedBackupFile
if ($restoreRes.ExitCode -ne 0) {
    throw "pg_restore failed (exit=$($restoreRes.ExitCode)): $($restoreRes.StdErr)"
}

Write-Output "Restore completed cleanly into '$TargetDatabase'."
