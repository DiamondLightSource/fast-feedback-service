# Standalone dispersion spotfinding

This folder holds a re-implementation of the DIALS dispersion
spotfinding algorithm that needs nothing from DIALS, built as the
`standalone` library with a small C++ interface in `standalone.h`. The
GPU spotfinder links it, and its `--validate` flag compares each
image's GPU result against it pixel by pixel.

`local.h` is the DIALS thresholding code the re-implementation was
written from, kept for reference. Nothing compiles it.

## What used to be here

Three developer tools were removed with the `h5read` library they read
their images through. They date from February 2023, when the
re-implementation was being proved against DIALS, and were built only
when this folder was configured on its own:

| Tool | What it did | Needed |
| --- | --- | --- |
| `check_no_tbx` | Ran DIALS's own dispersion and the standalone one on each image and reported the first pixel where they disagreed. | A DIALS C++ build |
| `miniapp` | Ran DIALS's dispersion over a file and printed strong pixel counts, and checked the old reader's splitting of an image into detector modules. | A DIALS C++ build |
| `bm` | Timed the dispersion threshold on one image with Google Benchmark: DIALS's classes in `double` and `float`, DIALS through a C wrapper, and the standalone code. | Google Benchmark; DIALS for its half |

With them went `baseline.cpp` and `baseline.h`, the C wrapper around
DIALS's classes that the tools called, and `spotfind_test_utils.h`.
`cmake/Modules/FindDials.cmake`, which located the DIALS build, is
still in the repository.

The comparison worth having back is `check_no_tbx`: the standalone
code against a live DIALS build. A new one would read whole frames and
the mask through `dx2::H5ImageSource` and `read_nexus_metadata`, link
DIALS through `FindDials.cmake`, and compare the two masks; the module
check has no counterpart, since dx2 does not split images. The removed
files are in the history before the commit that deleted them.
