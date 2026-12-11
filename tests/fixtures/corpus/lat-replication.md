# Replication

A Lattice primary can stream changes to up to eight replicas.

## Setting up a replica

Create the replica with `lattice-restore` from a recent backup, then set `follow = 'host:7421'` in its `lattice.conf`. The replica connects, receives the changes made since the backup and stays up to date.

## Lag

The view `lat_replicas` shows the lag of each replica in seconds. Replicas are read only: an attempt to write returns the error `read only replica`. If a replica falls more than 600 seconds behind, the primary drops it and it must be recreated.
