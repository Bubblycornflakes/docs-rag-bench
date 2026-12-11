# Locking and transactions

Lattice uses optimistic concurrency. Two sessions can change the same row at the same time, but only the first to commit succeeds.

## Conflicts

The second session receives the error `write conflict` and must retry its transaction. The setting `retry_limit` controls how many times the built-in client driver retries automatically. Its default is 3.

## Long transactions

A transaction that stays open for more than 60 seconds is reported in the `lat_long_tx` view. Long transactions delay cleanup of old row versions, which makes the data files grow.
