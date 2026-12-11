# Query tuning

## Reading a plan

`EXPLAIN query` shows the plan Lattice chose. A line that says `full scan` means the table is read from start to end. A line that says `tree lookup` means an index is used.

## Statistics

Lattice keeps table statistics in the catalogue. The command `ANALYZE table` refreshes them. Statistics are also refreshed automatically after more than 10 percent of the rows in a table have changed.

## Common fixes

Add an index when a frequently used filter column shows a `full scan`. Raise `sort_buffer_kb` if the plan reports a temporary file for sorting. Avoid selecting every column when only a few are needed, because wide rows fill the page cache faster.
