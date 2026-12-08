#!/bin/bash
# Creates the analytics warehouse alongside Airflow's own metadata database.
# Runs once, on first start of the Postgres container.
set -euo pipefail

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-SQL
    CREATE USER warehouse WITH PASSWORD 'warehouse';
    CREATE DATABASE warehouse OWNER warehouse;
    GRANT ALL PRIVILEGES ON DATABASE warehouse TO warehouse;
SQL

echo "warehouse database created"
