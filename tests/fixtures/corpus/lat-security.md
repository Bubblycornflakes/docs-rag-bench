# Security

## Passwords

Lattice stores passwords as salted hashes using the `scrypt` method. The shortest password allowed by default is 10 characters, set by `min_password_len`.

## Encryption

Connections are encrypted when `tls_cert` and `tls_key` point to a certificate and key file. Data files can be encrypted at rest by running `lattice-crypt --enable`, which takes a few minutes per gigabyte and cannot be undone.

## Roles

A role can be granted `read`, `write` or `admin` on a database. The role `owner` is created with the database and has all three.
