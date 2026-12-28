# E3 transonic cascade case - geometry and reference data package (VKI LS-59 / RG)

Contents: the profile coordinates of the VKI LS-59 blade (blade designation **RG**), the nominal cascade parameters, the geometries of the four wind-tunnel test sections and the list of measured reference data.
**The files contain no estimated, interpolated or "from memory" numbers**; wherever verification was impossible the text says "not verified".

---

## 1. File inventory

| file | content |
|---|---|
| `ls59_coords.csv` | blade profile coordinates, 71 points, `x_over_c, y_over_c_suction, y_over_c_pressure`; the header comment states that these are the **corrected coordinates** and gives the source |
| `ls59_cascade.md` | nominal cascade parameters, geometry and operating points of the four tunnels, measured reference data (isentropic Mach-number distributions / wake losses), unverified items, suggested case setup |
| `README.md` | this file: provenance, search process, verification levels A/B/C, items that could not be verified, reproduction method |

The working copy lives in `/workspace/geometry/` and the delivered copy in `/trae/shared/agv2_7b44b4633da375fda31c672e1765507bf343724e/d1p/geometry/`; the two are identical.

---

## 2. Provenance (all cross-checked)

1. **Primary source (text and all tables)**
   Kiock, R., Lehthaus, F., Baines, N.C., Sieverding, C.H.,
   *The Transonic Flow Through a Plane Turbine Cascade as Measured in Four European Wind Tunnels*,
   ASME Paper **85-IGT-44** (1985 Beijing International Gas Turbine Symposium and Exposition, 1985-09-01/07).
   PDF: ASME Digital Collection, `GT/proceedings-pdf/IGT1985/79429/V001T02A018/2477368/v001t02a018-85-igt-44.pdf`.
   -> Table 1 (Blade coordinates), Table 2 (Cascade data, nominal), Table 3 (Geometric parameters of test sections and cascades), Table 4 (Measurement of flow quantities), Figs. 4/6/7/8 and their captions.

2. **Journal version (used to verify DOI/volume/pages)**
   *Journal of Engineering for Gas Turbines and Power*, **108(2): 277–284**, DOI **10.1115/1.3239900**.
   Crossref `works/10.1115/1.3239900` returns: same title, the same four authors, volume 108, issue 2, pages 277–284, `published-print 1986-04-01`.
   Note: the conference paper is dated **1985** while the journal issue is the April **1986** issue; both forms appear in the literature, and citations should preferably say "ASME 85-IGT-44 (1985) / JEGTP 108(2):277–284 (1986)".

3. **Independent confirmation of the Table 1 column order**
   Besides the PDF text layer, page 2 of the PDF was rendered in a browser and compared by hand: the header is `x/c | (y/c)_p | (y/c)_s`, and the first three rows are `0.0000/0.0638/0.0638`, `0.0061/0.0255/0.1135`, `0.0153/0.0120/0.1586`, consistent with the text-layer transcription.

---

## 3. Search process (reproducible)

| step | source | purpose |
|---|---|---|
| 1 | Crossref REST API (`api.crossref.org/works/10.1115/1.3239900`) | verify DOI, authors, volume/issue/pages, publication date |
| 2 | OpenAlex / Semantic Scholar Graph API | confirm that no open-access version exists (`openAccessPdf.status = CLOSED`), ruling out "there is an OA copy" |
| 3 | ASME Digital Collection PDF (conference paper) | obtain the text layers of Tables 1-4 |
| 4 | browser rendering of the same PDF (page 2) | re-check the Table 1 header column order and the first three rows |
| 5 | on-site search (Kiock 1985 keywords, `LS59`, `RG blade`, numeric strings from the tables) | no third-party transcription or digitised copy of Table 1 was found |

> Key judgement: the **coordinate table of that paper can only be obtained from the original PDF**; there is no publicly released coordinate file such as `LS59.dat` on the web (at least not found in this search, so no "plausible-looking" third-party coordinates are cited).

---

## 4. Definition of the verification levels and item-by-item labelling

- **A: directly readable in the source** - appears verbatim in a table, caption or the body of the source, and was cross-checked in two ways (text layer + rendered page) or against two metadata sources.
- **B: reasonably reconstructed from the source** - e.g. the treatment of a merged cell (the OX column reads "Identical with BS cascade"), or restoration of a `±` sign garbled by OCR; the numbers themselves come from the source, but their correspondence involves one inference.
- **C: not verified** - absent from the source or unobtainable here, explicitly left blank, **no number is filled in**.

| item | level | note |
|---|---|---|
| Table 1 coordinates, 71 points (x/c, y_s, y_p) | **A** | transcribed verbatim with 4 decimals; the column order was confirmed on the rendered page; only the single value 0.0245 in the last row was copied into both columns as "the trailing-edge vertex closes both sides" (see the CSV header comment) |
| "corrected version, not the original Sieverding 1973 definition" | **A** | the TEST MODEL section of the source states explicitly that Table 1 holds modified coordinates used for GO/BS/OX, while the RG tunnel model keeps the original profile of ref. [2] |
| s/c = 0.71, beta_s = 33.3°, beta1 = 30°, arccos(o/s) = 67.8° | **A** | Table 2, marked "(nominal)" in the source |
| Re2 = 8e5 (based on outlet conditions) | **A** | the abstract |
| chord 32.6 / 60 / 100 / 100 mm | **A** (the OX value of 100 mm is **B**) | measured hardware values in Table 3; the OX column reads "Identical with BS cascade" |
| measured pitch/setting angle/stagger angle, test-section dimensions, blade count, aspect ratio of the four tunnels | **A** | the "true" values of Table 3; the `±` standard deviations were restored from OCR `,` and are therefore **B** |
| transducer accuracy 0.1% FS, axial traverse distances 21/27/40/40 mm | **A** | Table 4 and the text |
| existence of the Fig. 6 / Fig. 7 isentropic Mach-number distributions and their operating points (M2=0.78, Re2=6.8-8.2e5; M2=0.97, Re2=7.6-8.9e5) | **A** | figure captions |
| the **digitised values** of the isentropic Mach-number distributions | **C** | graphics only, no data table and no public digitised dataset; using them would require digitising in-house and stating the accuracy |
| **figure number and values** of the wake total-pressure loss | **C** | the existence of the wake traverses and loss curves is confirmed; the specific figure number and values could not be verified in the available text |
| design inlet Mach number | **C** | the source does not give this nominal value |
| original Sieverding (1973) coordinates | **C** | the VKI 1973 lecture notes / internal report were not obtained |
| per-column values of the Table 3 "true profile deviation" | **C** | the OCR-to-column correspondence is uncertain, so they are not cited |

---

## 5. Items that could not be verified (summary, no numbers filled in)

1. Design inlet Mach number - **not verified** (the source only gives the outlet M2 operating points and beta1 = 30°).
2. Original Sieverding (1973) profile coordinates - **not verified** (the original report was not obtained).
3. Digitised isentropic Mach-number distributions and wake losses for the four tunnels - **none** (graphics only).
4. The specific figure number and axis values of the wake-loss plot - **not verified**.
5. Per-tunnel values of the Table 3 profile deviation - **not verified** (uncertain OCR column correspondence).

---

## 6. Fallback option (not used)

The task specified "if the LS-59 coordinates cannot be obtained, switch to RAE2822". The **LS-59 coordinates were obtained and verified**, so the RAE2822 fallback was **not used**.
If a fallback were needed, the public and commonly used source is the RAE2822 coordinate table in the appendix of AGARD Advisory Report **AGARD-AR-138** (1979) (a transcribed version also exists on airfoiltools.com); neither was downloaded or transcribed here, so no numbers are given, to avoid introducing unverified data.

---

## 7. Usage and citation

- To recompute the GO/BS/OX data -> use `ls59_coords.csv` (the corrected coordinates).
- To recompute the RG (VKI) data -> the original Sieverding (1973) coordinates are needed and are not in this package; comparing this CSV directly with RG data would introduce profile differences (the source used a ZEISS profilometer and a time-marching computation to show that this difference raises the Mach number at the leading edge and on the rear part of the suction surface).
- When using the coordinates, apply beta_s = 33.3° (or the measured BS value 33.29°) and s/c = 0.71 yourself; the CSV holds unrotated chordwise/normal coordinates.

Citation (author-year):

> Kiock, R., Lehthaus, F., Baines, N.C., & Sieverding, C.H. (1985/1986). The transonic flow through a plane turbine cascade as measured in four European wind tunnels. *ASME Paper 85-IGT-44*; *J. Eng. Gas Turbines Power*, 108(2), 277–284. https://doi.org/10.1115/1.3239900

BibTeX (all fields come from the verified Crossref record):

```bibtex
@article{Kiock1986LS59,
  author  = {Kiock, R. and Lehthaus, F. and Baines, N. C. and Sieverding, C. H.},
  title   = {The Transonic Flow Through a Plane Turbine Cascade as Measured in Four European Wind Tunnels},
  journal = {Journal of Engineering for Gas Turbines and Power},
  volume  = {108},
  number  = {2},
  pages   = {277--284},
  year    = {1986},
  doi     = {10.1115/1.3239900},
  note    = {Also ASME Paper 85-IGT-44, 1985}
}
```
