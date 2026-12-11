# Installing Lattice

Lattice is a made-up embedded database used only to test this repository. It does not exist.

## Requirements

Lattice needs a 64-bit processor and at least 512 megabytes of memory. The installer places the server in a folder called `lattice-home` and starts a service named `latticed` listening on port 7421 by default.

## Upgrading

Stop the `latticed` service before upgrading. Lattice keeps its data files in the `data` directory inside `lattice-home`, and the upgrade tool `lattice-migrate` rewrites the catalogue in place. A backup of the catalogue is written to `catalogue.bak` before any change.
