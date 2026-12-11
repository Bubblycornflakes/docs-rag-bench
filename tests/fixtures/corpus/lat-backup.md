# Backup and restore

Lattice can write a full backup while the server is running.

## Taking a backup

Run `lattice-dump --out file.ldb` to write a consistent snapshot. The dump tool compresses the snapshot with the `zst` method unless `--no-compress` is given. A snapshot of a one gigabyte database is usually about 300 megabytes.

## Restoring

Use `lattice-restore file.ldb` on a stopped server. Restoring replaces every table, so make sure you are using the right file. The tool refuses to start if the file was written by a newer major version of Lattice.

## Scheduling

The setting `backup_hour` starts an automatic dump at the given hour of the day, from 0 to 23. It is empty by default, which means no automatic backups are made.
