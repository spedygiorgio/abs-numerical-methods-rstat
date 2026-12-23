## Test environments

GitHub Actions: Ubuntu (R release, devel, oldrel-1, 4.1), Windows (R release, devel), macOS (R release).

## R CMD check results

No ERRORs or WARNINGs.

These NOTEs are accepted by the CI (`.github/scripts/check-cran-notes.R`); any other one must be
solved, or explained here and added to that list:

* *checking installed package size*: the package contains a compiled C++ library.
* *unable to verify current time*: the time server is not reachable from some machines.
* *Days since last update*.

The first submission also has the NOTE *New submission*.
