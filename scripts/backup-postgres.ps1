<#
.SYNOPSIS
Create, verify, and prune custom-format (-Fc) PostgreSQL backups from Docker Compose.

.DESCRIPTION
Runs `pg_dump -Fc` inside the running `postgres` Docker Compose service without exposing
credentials on host command lines, writes atomically to a timestamped host backup file
without overwriting existing files, verifies archive integrity using `pg_restore --list`,
and enforces configurable retention over backups created by this workflow.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [string]$BackupDir = $(if ($env:NEXUS_BACKUP_DIR) { $env:NEXUS_BACKUP_DIR } else { Join-Path (Split-Path -Parent $PSScriptRoot) "backups\postgres" }),

    [Parameter(Mandatory = $false)]
    [ValidateRange(1, 3650)]
    [int]$KeepCount = $(if ($env:BACKUP_RETENTION_COUNT -and ($env:BACKUP_RETENTION_COUNT -as [int])) { [int]$env:BACKUP_RETENTION_COUNT } else { 7 }),

    [Parameter(Mandatory = $false)]
    [string]$ComposeService = "postgres",

    [Parameter(Mandatory = $false)]
    [string]$VerifyOnlyPath = "",

    [Parameter(Mandatory = $false)]
    [switch]$PruneOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$BackupFilePattern = '^nexus-pg-\d{8}T\d{6}Z\.dump$'

function Invoke-BinaryContainerCommand {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Service,
        [Parameter(Mandatory = $true)]
        [string]$ShellCommand,
        [Parameter(Mandatory = $false)]
        [string]$OutputFilePath = "",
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

    $stdoutBytesText = ""
    if ($OutputFilePath) {
        $outFs = [System.IO.File]::Open($OutputFilePath, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write)
        try {
            $proc.StandardOutput.BaseStream.CopyTo($outFs)
            $outFs.Flush()
        }
        finally {
            $outFs.Dispose()
        }
    }
    else {
        $stdoutBytesText = $proc.StandardOutput.ReadToEnd()
    }

    $proc.WaitForExit()
    $stderrText = $stderrTask.GetAwaiter().GetResult()

    return [PSCustomObject]@{
        ExitCode = $proc.ExitCode
        StdOut   = $stdoutBytesText
        StdErr   = $stderrText
    }
}

function Test-BackupIntegrity {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,
        [Parameter(Mandatory = $true)]
        [string]$Service
    )

    if (-not (Test-Path -LiteralPath $FilePath -PathType Leaf)) {
        throw "Backup file does not exist: $FilePath"
    }
    $info = Get-Item -LiteralPath $FilePath
    if ($info.Length -le 0) {
        throw "Backup file is empty (0 bytes): $FilePath"
    }

    $verifyResult = Invoke-BinaryContainerCommand `
        -Service $Service `
        -ShellCommand 'pg_restore --list' `
        -InputFilePath $FilePath

    if ($verifyResult.ExitCode -ne 0) {
        throw "pg_restore --list failed (exit=$($verifyResult.ExitCode)): $($verifyResult.StdErr)"
    }

    $tocLines = @($verifyResult.StdOut -split "`r?`n" | Where-Object { $_ -and -not $_.StartsWith(";") })
    if ($tocLines.Count -eq 0) {
        throw "pg_restore --list succeeded but returned zero archive TOC entries."
    }

    return $tocLines.Count
}

function Invoke-BackupRetention {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Directory,
        [Parameter(Mandatory = $true)]
        [int]$Keep
    )

    $backups = @(
        Get-ChildItem -LiteralPath $Directory -File |
            Where-Object { $_.Name -match $BackupFilePattern } |
            Sort-Object -Property Name -Descending
    )

    if ($backups.Count -le $Keep) {
        return @()
    }

    $toDelete = @($backups | Select-Object -Skip $Keep)
    $deletedNames = @()
    foreach ($old in $toDelete) {
        Remove-Item -LiteralPath $old.FullName -Force
        $deletedNames += $old.Name
    }
    return $deletedNames
}

# --- Verification-Only Mode ---
if ($VerifyOnlyPath) {
    $resolvedVerify = (Resolve-Path -LiteralPath $VerifyOnlyPath).Path
    $entryCount = Test-BackupIntegrity -FilePath $resolvedVerify -Service $ComposeService
    Write-Output "Backup verified OK: $resolvedVerify (archive_entries=$entryCount)"
    exit 0
}

# --- Retention-Only Mode ---
if ($PruneOnly) {
    if (-not (Test-Path -LiteralPath $BackupDir)) {
        Write-Output "Backup directory does not exist; pruned_count=0"
        exit 0
    }
    $resolvedDir = (Resolve-Path -LiteralPath $BackupDir).Path
    $prunedOnly = @(Invoke-BackupRetention -Directory $resolvedDir -Keep $KeepCount)
    Write-Output "Retention applied on $resolvedDir (retention_keep=$KeepCount, pruned_count=$($prunedOnly.Count))"
    exit 0
}

# --- Pre-Flight Health Check ---
$readyCheck = Invoke-BinaryContainerCommand `
    -Service $ComposeService `
    -ShellCommand 'pg_isready -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
if ($readyCheck.ExitCode -ne 0) {
    throw "PostgreSQL service '$ComposeService' is not ready (exit=$($readyCheck.ExitCode))."
}

if (-not (Test-Path -LiteralPath $BackupDir)) {
    New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null
}
$ResolvedBackupDir = (Resolve-Path -LiteralPath $BackupDir).Path

$timestamp = (Get-Date).ToUniversalTime().ToString("yyyyMMdd'T'HHmmss'Z'")
$fileName = "nexus-pg-$timestamp.dump"
$finalPath = Join-Path $ResolvedBackupDir $fileName
$tempPath = "$finalPath.tmp"

if (Test-Path -LiteralPath $finalPath) {
    throw "Refusing to overwrite existing backup file: $finalPath"
}
if (Test-Path -LiteralPath $tempPath) {
    throw "Temporary backup file already exists: $tempPath"
}

try {
    Write-Output "Creating PostgreSQL custom-format backup: $fileName"
    $dumpRes = Invoke-BinaryContainerCommand `
        -Service $ComposeService `
        -ShellCommand 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc' `
        -OutputFilePath $tempPath

    if ($dumpRes.ExitCode -ne 0) {
        throw "pg_dump failed (exit=$($dumpRes.ExitCode)): $($dumpRes.StdErr)"
    }

    $tocEntries = Test-BackupIntegrity -FilePath $tempPath -Service $ComposeService
    Move-Item -LiteralPath $tempPath -Destination $finalPath

    $finalInfo = Get-Item -LiteralPath $finalPath
    $pruned = @(Invoke-BackupRetention -Directory $ResolvedBackupDir -Keep $KeepCount)

    Write-Output "Backup succeeded: $($finalInfo.FullName) (size_bytes=$($finalInfo.Length), archive_entries=$tocEntries, retention_keep=$KeepCount, pruned_count=$($pruned.Count))"
}
catch {
    if (Test-Path -LiteralPath $tempPath) {
        Remove-Item -LiteralPath $tempPath -Force -ErrorAction SilentlyContinue
    }
    throw
}
