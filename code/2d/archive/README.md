# code/2d/archive — the older `fvm2d_unstr.py` versions used by E2 and E3

The top level of `code/2d/` keeps a single `fvm2d_unstr.py` (the latest version, from the A root, 2026-12-16 07:45). However, **the E2 and E3 results were produced with the older versions in their own directories**, and those two versions must not be lost, otherwise neither set of results can be reproduced. They are therefore archived here unchanged, with the experiment number appended to the file name; the contents are byte-for-byte identical to the source files (no modifications).

| archived file | corresponding study | original path | md5 | bytes | source mtime |
|---|---|---|---|---|---|
| `fvm2d_unstr_e2.py` | **E2**: unstructured triangular annulus (orth / skew x BJ / gradient type) | `A/e2/fvm2d_unstr.py` | `cd5a05118637f3a0c2d4f7ff7fb4675a` | 28617 | 2026-12-15 19:53 |
| `fvm2d_unstr_e3.py` | **E3**: LS-59 single-cascade transonic | `A/e3/fvm2d_unstr.py` | `ba607e2234bff065e62d766c76628fb3` | 29169 | 2026-12-16 02:36 |

`A` = the original `d1p` source directory (other working directories of the internal analysis package are not part of this repository).

## Usage

To reproduce E2, copy `fvm2d_unstr_e2.py` back into `code/2d/` as `fvm2d_unstr.py` (or point the import in `e2.py` at it) and then run `e2.py`; to reproduce E3, do the same with `fvm2d_unstr_e3.py` together with `e3.py` and `fvm3_cascade.py`. Running E2/E3 with the latest top-level version is not guaranteed to reproduce the numerical results obtained at the time.

## Relation to the other copies

- `code/2d/fvm2d_unstr.py`: the latest version (A root, md5 `23a2be685875573a9c7c338321687dac`), the only copy retained at the top level.
- `code/rans/fvm2d_unstr.py`: the copy on the B (RANS) side (md5 `ff5a359d4bdba0780167b8c542e373d5`), which belongs to the RANS code line and has nothing to do with E2/E3.
- The three copies differ from each other; do not substitute one for another.
