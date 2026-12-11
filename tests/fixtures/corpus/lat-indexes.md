# Indexes

An index lets Lattice find rows without reading the whole table.

## Index types

Lattice offers the `tree` index, which supports equality and range searches, and the `bloom` index, which supports equality searches only but uses very little space. The `tree` index is the default type.

## Creating an index

Use `CREATE INDEX name ON table (column)`. Add `USING bloom` to build a bloom index. Building a tree index on a table of one million rows usually takes a few seconds. Adding the keyword `ONLINE` lets other sessions keep writing to the table while the index is built, but the build then takes about twice as long.

## Dropping an index

`DROP INDEX name` removes the index at once. Queries that relied on it become slower but still return correct results.
