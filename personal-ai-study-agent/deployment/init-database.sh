#!/bin/sh
(
set -eu

STUDY_ROLE_PASSWORD=$(cat /run/secrets/study_database_password)
export STUDY_ROLE_PASSWORD
psql --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" --set ON_ERROR_STOP=1 <<'SQL'
\getenv study_role_password STUDY_ROLE_PASSWORD
CREATE ROLE study_agent LOGIN PASSWORD :'study_role_password';
GRANT CREATE, CONNECT ON DATABASE study_agent TO study_agent;
GRANT USAGE, CREATE ON SCHEMA public TO study_agent;
SQL
)
