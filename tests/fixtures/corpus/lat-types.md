# Data types

## Numbers

`int` stores a 32-bit integer. `bigint` stores a 64-bit integer. `real` stores a single-precision floating point number, and `dec(p, s)` stores an exact decimal number with p digits, s of them after the decimal point.

## Text

`text` stores strings of any length. `char(n)` stores exactly n characters and pads shorter values with spaces. Comparison of text uses the collation chosen when the database was created and cannot be changed afterwards.

## Dates

`stamp` stores a date and time with microsecond precision, always in UTC. `day` stores a date without a time.
