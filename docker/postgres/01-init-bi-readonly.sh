#!/bin/sh
set -eu

# Idempotently initialize the least-privilege PostgreSQL BI read-only role on fresh DB init.
# Skips gracefully when BI_READONLY_PASSWORD is empty or still set to a placeholder.

RO_USER="${BI_READONLY_USER:-nexus_readonly}"
RO_PASS="${BI_READONLY_PASSWORD:-}"
DB_NAME="${POSTGRES_DB:-nexus_ai}"
OWNER_USER="${POSTGRES_USER:-nexus}"

if [ -z "$RO_PASS" ]; then
  echo "[bi-readonly-init] BI_READONLY_PASSWORD not set; skipping automatic role initialization."
  exit 0
fi

case "$RO_PASS" in
  *CHANGE_ME*|*change_me*|*replace_with*)
    echo "[bi-readonly-init] BI_READONLY_PASSWORD contains a placeholder; skipping role initialization."
    exit 0
    ;;
esac

if ! printf '%s' "$RO_USER" | grep -Eq '^[a-z_][a-z0-9_]{0,62}$'; then
  echo "[bi-readonly-init] Invalid BI_READONLY_USER identifier." >&2
  exit 1
fi

psql -v ON_ERROR_STOP=1 \
  --username "$OWNER_USER" \
  --dbname "$DB_NAME" \
  -v ro_user="$RO_USER" \
  -v ro_pass="$RO_PASS" \
  -v db_name="$DB_NAME" \
  -v owner_user="$OWNER_USER" <<'EOSQL'
SELECT format(
  CASE
    WHEN EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'ro_user')
    THEN 'ALTER ROLE %I WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L'
    ELSE 'CREATE ROLE %I WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L'
  END,
  :'ro_user',
  :'ro_pass'
) \gexec

SELECT format('ALTER ROLE %I SET default_transaction_read_only = on', :'ro_user') \gexec
SELECT format('ALTER ROLE %I SET statement_timeout = %L', :'ro_user', '10000ms') \gexec
SELECT format('REVOKE ALL PRIVILEGES ON DATABASE %I FROM %I', :'db_name', :'ro_user') \gexec
SELECT format('REVOKE ALL ON SCHEMA public FROM %I', :'ro_user') \gexec
SELECT format('REVOKE ALL ON ALL TABLES IN SCHEMA public FROM %I', :'ro_user') \gexec
SELECT format('REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM %I', :'ro_user') \gexec
SELECT format('REVOKE ALL ON ALL FUNCTIONS IN SCHEMA public FROM %I', :'ro_user') \gexec
SELECT format('ALTER DEFAULT PRIVILEGES FOR ROLE %I IN SCHEMA public REVOKE ALL ON TABLES FROM %I', :'owner_user', :'ro_user') \gexec
SELECT format('ALTER DEFAULT PRIVILEGES FOR ROLE %I IN SCHEMA public REVOKE ALL ON SEQUENCES FROM %I', :'owner_user', :'ro_user') \gexec
SELECT format('GRANT CONNECT ON DATABASE %I TO %I', :'db_name', :'ro_user') \gexec
SELECT format('GRANT USAGE ON SCHEMA public TO %I', :'ro_user') \gexec
EOSQL

echo "[bi-readonly-init] Provisioned least-privilege base role '$RO_USER' on database '$DB_NAME'."
