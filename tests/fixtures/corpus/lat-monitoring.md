# Monitoring

Lattice exposes counters through views whose names start with `lat_`.

## Useful views

The view `lat_sessions` lists connected clients with their current query. The view `lat_cache` reports the page cache hit ratio. A hit ratio below 90 percent on a steady workload often means `page_cache_mb` is too small.

## Slow queries

Queries that run longer than `slow_query_ms` are written to the file `slow.log`. The default threshold is 500 milliseconds. Setting it to 0 logs every query, which can fill the disk quickly.
