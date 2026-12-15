# NEXUS AI — PostgreSQL Backup & Restore Guide (Phase 12.5.1)

This runbook documents safe, non-destructive PostgreSQL backup creation, archive verification, retention pruning, test-database validation, and gated production restores for the NEXUS AI Docker Compose stack.

---

## 1. Architecture Summary

- **Engine & Source:** Executes `pg_dump -Fc` (PostgreSQL custom compressed archive format) inside the running `postgres` Docker Compose service (`nexus_pgdata` volume) using container-internal `POSTGRES_USER` and `POSTGRES_DB` environment variables over the container socket — **no credentials appear in host CLI arguments or logs**.
- **Binary-Safe Streaming:** Streams raw binary archive bytes directly via `.NET System.IO.Stream` to prevent Windows PowerShell 5.1 text-encoding corruption.
- **Atomic & Non-Overwriting Writes:** Writes to `<filename>.dump.tmp`, verifies the host-side file back through `pg_restore --list`, and renames atomically to `nexus-pg-<YYYYMMDDTHHMMSSZ>.dump`. Existing backups are never overwritten.
- **Default Host Location:** `<repo_root>\backups\postgres\` (excluded from Git via `.gitignore`; configurable via `-BackupDir` or `NEXUS_BACKUP_DIR`).
- **Default Retention:** Keeps the `7` newest `nexus-pg-*.dump` backups created by this workflow (`-KeepCount` or `BACKUP_RETENTION_COUNT`). Never removes unrelated files or Docker volumes.

---

## 2. Create and Verify Backups

### Create a Backup (with automatic `pg_restore --list` verification & retention)
```powershell
# From repository root:
.\scripts\backup-postgres.ps1

# Optional custom retention / directory:
.\scripts\backup-postgres.ps1 -KeepCount 14 -BackupDir "D:\nexus-offsite-backups\postgres"
```

### Verify an Existing Backup Without Creating a New One
```powershell
.\scripts\backup-postgres.ps1 -VerifyOnlyPath .\backups\postgres\nexus-pg-20261214T113000Z.dump
```

---

## 3. Restore Verification into a Separate Test Database (Recommended First)

Never test restores directly against the live production database. Always restore into a separate empty database first:

```powershell
# 1. Create an empty isolated test database inside the Postgres container:
docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER" -d postgres -c "CREATE DATABASE nexus_ai_restore_test;"'

# 2. Run the safe restore script against the isolated test database:
.\scripts\restore-postgres.ps1 `
  -BackupFile .\backups\postgres\nexus-pg-20261214T113000Z.dump `
  -TargetDatabase nexus_ai_restore_test `
  -ConfirmTarget nexus_ai_restore_test

# 3. Inspect row counts and Alembic revision in the restored test database:
docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER" -d nexus_ai_restore_test -c "SELECT COUNT(*) FROM users; SELECT COUNT(*) FROM orders; SELECT version_num FROM alembic_version;"'

# 4. Drop ONLY the disposable test database when done:
docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER" -d postgres -c "DROP DATABASE nexus_ai_restore_test;"'
```

---

## 4. Production Restore Procedure

`scripts/restore-postgres.ps1` **never** runs automatically on startup, **never** drops databases or schemas, and **blocks** direct restores into `POSTGRES_DB` unless `-AllowPrimaryRestore`, `-ConfirmTarget`, and interactive `RESTORE <db>` confirmation all succeed.

1. **Quiesce writes:** Stop the backend container (`docker compose stop backend`) while keeping `postgres` running.
2. **Take a safety snapshot** of the current database first (`.\scripts\backup-postgres.ps1`).
3. **Prepare target state:** If restoring into a clean empty database, ensure the target database exists and is empty (never run `docker compose down -v`).
4. **Execute gated restore:**
   ```powershell
   .\scripts\restore-postgres.ps1 `
     -BackupFile .\backups\postgres\<verified-file>.dump `
     -TargetDatabase nexus_ai `
     -ConfirmTarget nexus_ai `
     -AllowPrimaryRestore
   ```
   *(If role names differ in the target cluster, add `-NoOwnerAndPrivileges` and reconcile roles afterward.)*
5. **Run migrations & BI read-only role reconciliation:**
   ```powershell
   docker compose run --rm migrate
   ```
6. **Restart backend and verify readiness:**
   ```powershell
   docker compose up -d backend
   curl.exe -fsS http://127.0.0.1:8000/api/v1/ready
   ```

---

## 5. Limitations & Operational Considerations

- **PostgreSQL Only:** This workflow backs up PostgreSQL (`nexus_pgdata`). Document vector embeddings (`nexus_chroma`) and Redis rate-limit/revocation state (`nexus_redisdata`) live in separate Docker volumes and are covered in separate volume/offsite backup procedures.
- **Role / Privilege Portability:** Database-wide `CREATE ROLE` / password definitions are cluster-global objects not included in single-database `pg_dump -Fc`. After restoring into a fresh cluster, re-run `python -m app.database.bi_role --if-configured` (or `docker compose run --rm migrate`) to ensure `nexus_readonly` grants exist.
- **On-Host Storage:** Default backups reside on the same Docker host under `backups\postgres\`. Copy verified `.dump` files to encrypted offsite storage (S3/Blob/NAS) for disaster recovery.
- **No Built-In Encryption at Rest:** `pg_dump -Fc` compresses data (`zlib`) but does not encrypt files. Encrypt backups before offsite transfer if stored outside encrypted disks.
