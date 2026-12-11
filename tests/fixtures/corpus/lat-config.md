# Configuration

Settings live in the file `lattice.conf`, one setting per line.

## Memory settings

`page_cache_mb` sets the size of the page cache. The default is 256 megabytes. A larger cache reduces disk reads but leaves less memory for sorting.

`sort_buffer_kb` sets the memory used for one sort operation. The default is 2048 kilobytes. Queries that sort large result sets write temporary files when the buffer is too small.

## Connection settings

`max_sessions` limits how many clients can connect at once. The default is 50. A client that connects when the limit is reached receives the error `too many sessions`.

`idle_timeout_s` closes sessions that have sent no query for the given number of seconds. The default is 900, and zero turns the timeout off.
