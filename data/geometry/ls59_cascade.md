# VKI LS-59 (blade designation RG) transonic cascade: geometry and reference data

> This file only collects data that can be **verified item by item in the source**. The verification levels (A/B/C) are defined in `README.md`.
> All coordinates and numbers come from Tables 1-4 and the captions of Figs. 6/7 of the source; no interpolation, smoothing or added points were applied.

---

## 1. Publication and versions (two versions, do not mix them)

| item | content |
|---|---|
| conference paper | Kiock, R., Lehthaus, F., Baines, N.C., Sieverding, C.H. (1985). *The Transonic Flow Through a Plane Turbine Cascade as Measured in Four European Wind Tunnels.* ASME Paper **85-IGT-44**, 1985 Beijing International Gas Turbine Symposium (1985-09-01/07). The PDF header shows "85-IGT-44" and "Copyright © 1985 by ASME". |
| journal version | same title, *Journal of Engineering for Gas Turbines and Power*, **108(2): 277–284**, DOI **10.1115/1.3239900**. The Crossref record has `published-print = 1986-04-01`, i.e. the volume/issue belongs to the April 1986 issue (authors often cite it as 1985/1986). |
| metadata verification | Crossref `works/10.1115/1.3239900`: title, the four authors, volume 108, issue 2 and pages 277–284 match exactly (level A). |
| text used here | the text layer of the conference-paper PDF (ASME Digital Collection); for Table 1 the header and the first three rows were additionally compared by hand on a browser-rendered page of that PDF. |

The cascade appears under three names in the literature, all denoting the same object: **VKI LS-59**, **VKI-RG**, **"RG" blade**. Source: "The blade, designated *RG*, served as a test case for calculation [2] at the occasion of a VKI lecture series in 1973."

---

## 2. Blade coordinates (Table 1, **corrected** coordinates)

File: `ls59_coords.csv`, **71 points** in total (x/c from 0 to 1, denser at both ends), columns `x_over_c, y_over_c_suction, y_over_c_pressure`.

### 2.1 Key restriction: these are corrected coordinates, not the original Sieverding (1973) definition

Verbatim key points from the source (TEST MODEL section):

- The profile "was designed following Dejc's method", with the suction surface derived from a basic lemniscate and the pressure surface made of one circular arc plus one lemniscate segment.
- "Later it turned out that the manufactured blade of [2] actually did have an undesirable flat part on the front pressure side. **The coordinates were modified** and all subsequent blades, i.e. the blades tested at GO, BS and OX were made according to **the modified blade coordinates presented in table 1**."
- That is: **Table 1 = the modified coordinates**, used for the blades of the **GO / BS / OX** tunnels; **the RG (VKI) tunnel model still follows the original (Sieverding 1973) definition of [2]** and is not exactly identical to Table 1.

-> For CFD recomputation: to compare with GO/BS/OX data use this CSV; to compare with RG data one should in principle use the original Sieverding (1973) coordinates (not obtained here, see §6). The source also states that the profile difference between RG and the other three can be verified with a coordinate measuring machine (ZEISS).

### 2.2 Table column order and transcription rules

- The printed order of the source header is `x/c | (y/c)_p | (y/c)_s` (confirmed on the rendered PDF page); the CSV has been reordered to `x/c, s, p` for normal use.
- The numbers are transcribed verbatim with the 4 decimals of the source, with no unit conversion (all are dimensionless multiples of c).
- The coordinates are **not** rotated by the setting angle beta_s = 33.3°, nor scaled by the pitch ratio s/c = 0.71; the CSV is the raw profile in "chordwise + normal" coordinates.
- For the last row the source prints only a single ordinate (`1.0000  0.0245`), meaning that the two surfaces close at the trailing-edge vertex; the CSV fills 0.0245 into both the s and p columns.
- Geometric self-consistency checks (quality control only, not source data): x/c is strictly monotonic 0->1; y_s in [0.0245, 0.3736], y_p in [0.0000, 0.1644]; the two surfaces do not cross except at x/c=0 and x/c=1; the suction-surface arc length 1.281c exceeds the pressure-surface 1.129c, as expected for a longer suction surface.

### 2.3 Profile features (for setup and checking)

- The leading edge is at x/c = 0, where both sides meet at (0, 0.0638); the front part of the pressure surface contains a nearly horizontal "flat part" (x/c about 0.031-0.061, y/c about 0.003->0.000->0.003), corresponding to the front pressure side flat part mentioned in the source.
- The maximum normal thickness occurs near x/c about 0.12 (y spacing about 0.27c), typical of a thick-leading-edge, internally cooled rotor blade section.
- The trailing edge is a thick rounded base: at x/c = 0.9939 the two surfaces are 0.032c apart and close to 0.0245 at x/c = 1.0 (the midpoint of the trailing-edge base). The source calls the blade "a high-loaded blade with a thick, rounded, trailing edge".

---

## 3. Nominal cascade parameters (Table 2, marked *nominal* in the source)

| parameter | source value | source symbol | nature | level |
|---|---|---|---|---|
| pitch/chord | **0.71** | s/c | nominal (Table 2 "Cascade data (nominal)") | A |
| setting angle | **33.3°** | beta_s | nominal | A |
| design inlet flow angle | **30°** | beta1 | nominal | A |
| gauge angle | **67.8°** | arccos(o/s) | nominal | A |
| outlet Reynolds number | **8e5** | Re2 (based on outlet conditions) | test condition (abstract: "The Reynolds number of the transonic flow tests was Re2 = 8·10^5 based on exit flow conditions") | A |

Additional note: the source says the comparison is "restricted to investigations at the design inlet flow angle, beta1 = 30°", i.e. all comparison tests were run at the design inlet flow angle.

### Design inlet Mach number

**Not verified.** The available text and figures give the **outlet** isentropic Mach-number conditions (M2 = 0.78 / 0.97 etc.) and no nominal "design inlet Mach number"; no number is filled in here.

---

## 4. Geometry and operating points of the four tunnels (Table 3 / Table 4, **measured model values**)

| parameter | RG | GO | BS | OX | nature |
|---|---|---|---|---|---|
| tunnel | High speed cascade wind tunnel (C-2) | Plane cascade wind tunnel (EGG) | High speed cascade wind tunnel (HGS) | O.U.E.L. blowdown tunnel | — |
| type | Slowdown | Suckdown | Closed loop | Slowdown | — |
| test section | 50 x 180 mm | 125 x 353 mm | 300 x 427 mm | 300 x 420 mm | measured |
| **chord c** | **32.6 mm** | **60 mm** | **100 mm** | **100 mm** (same cascade as BS) | measured |
| aspect ratio h/c | 1.534 | 2.083 | 3.000 | same as BS | measured |
| blade count | 10 | 10 | 7 | same as BS | measured |
| measured gauge angle arccos(o/s) | 67.74° ± 0.10° | 67.92° ± 0.11° | 67.96° ± 0.03° | same as BS | measured (average over four middle pitches) |
| measured pitch | 23.15 ± 0.04 mm | 42.58 ± 0.19 mm | 70.88 ± 0.10 mm | same as BS | measured |
| measured setting angle | 33.14° ± 0.09° | 33.56° ± 0.12° | 33.29° ± 0.03° | same as BS | measured |

Notes:

- The chord and test-section sizes are the measured/nominal hardware values of Table 3; the RG value of 32.6 mm matches its 50x180 mm test section, GO is 60 mm and BS/OX are 100 mm. The OX column of Table 3 says "Identical with BS cascade" in several places, so c, s, h/c and beta_s for OX are taken from BS (level B, a reasonable reconstruction of a merged table cell).
- The measured setting/gauge angles differ only slightly from the nominal Table 2 values (33.3°, 67.8°) but **they are not the same numbers**, so do not mix them in a citation.
- Table 3 also gives the "deviation of the true blade profile from Table 1" (mean normal deviation plus standard deviation, of order 0.025-0.083 mm, positive meaning the actual blade is thicker). The OCR of that row cannot be mapped to the four columns with certainty, so this file **does not cite it item by item** (level C).
- Measurement accuracy (text of Table 4): the pressure transducers have an accuracy of **0.1%** of full scale; the axial position of the wake traverse (from the trailing-edge plane to the total-pressure probe) is **21 / 27 / 40 / 40 mm** (RG / GO / BS / OX); a single wake traverse takes 45 / 70 / 180 / 1 s.

---

## 5. Measured reference data: isentropic Mach-number distributions and wake total-pressure loss

| item | present in source | form | digitised data | level |
|---|---|---|---|---|
| blade-surface isentropic Mach-number distribution (subsonic) | **yes** | Fig. 6: beta1 = 30°, M2 = 0.78, Re2 = 6.8-8.2e5, four tunnels in one figure | **none** (graphics only, the paper gives no data table and no public digitised data exists) | A (figure exists) / C (values unobtainable) |
| blade-surface isentropic Mach-number distribution (transonic) | **yes** | Fig. 7: beta1 = 30°, M2 = 0.97, Re2 = 7.6-8.9e5, four tunnels in one figure | **none** | A / C |
| wake total-pressure loss (wake traverse) | **yes** | per-blade wake traverse (Table 4), results plotted against the "mixed-out outlet Mach number M2" | **none** (no digitised table; the specific figure number could not be verified here) | A (measurement exists) / C (figure number and values not verified) |
| cascade outlet Reynolds-number survey | **yes** | Fig. 4: Re2 versus outlet Mach number | **none** | A / C |
| schlieren (shock position) | **yes** | Fig. 8: GO tunnel schlieren, two compression waves on the suction surface at x/c about 0.65 and 0.98 | none | A (textual description) |

Qualitative conclusions of the source about the distributions (directly citable, level A):

- In the subsonic case the outlet Mach numbers of the four tunnels lie within a band of dM2 = 0.006, but the surface Mach-number distributions differ clearly on the **rear half of the suction surface**; GO and BS agree well.
- In the transonic case (M2 = 0.97) the sonic point is at about x/c = 0.47 on the suction surface and x/c = 0.99 on the pressure surface, with a nearly straight sonic line; the outlet Mach-number band of the four tunnels widens to dM2 = 0.027.
- The RG blade (original Sieverding coordinates) gives higher Mach numbers at the leading edge on both surfaces and in the rear part of the suction surface; the source attributes this to the profile contour difference (confirmed with a ZEISS profilometer and a time-marching computation) - this is exactly the coordinate-version issue of §2.1.
- The local peak on the GO suction surface at x/c = 0.61 is caused by a 0.05 mm tripping wire at x/c = 0.60.

> Conclusion: **for these four tunnels the isentropic Mach-number distributions and the wake losses exist only as graphics, with no usable digitised data**. Quantitative comparison therefore requires digitising Figs. 6/7 and the loss figure in-house, and must be labelled "digitized from figure, accuracy limited by the scan resolution"; it must not be presented as original data.

---

## 6. Items that could not be verified (listed explicitly, no numbers filled in)

1. **Design inlet Mach number**: the source gives no nominal design inlet Mach number (only the outlet M2 conditions and beta1 = 30°).
2. **Original Sieverding (1973) coordinates**: the original profile coordinates in the VKI 1973 lecture notes / internal report were not obtained, so the geometry of the RG model cannot be given.
3. **Figure number and values of the wake loss**: only the existence of the wake traverses and loss curves is confirmed; the specific figure number and axis values could not be verified.
4. **Per-column values of the Table 3 "true profile deviation"**: the OCR-to-column correspondence is uncertain.
5. **Digitised Mach-number/loss datasets**: no public digitised data were found (searches in ERCOFTAC, institutional repositories and paper supplements found nothing).

---

## 7. Directly usable case setup (a combination of the verified values above, not new data)

```text
blade designation : VKI LS-59 / VKI-RG
chord c           : 100 mm (BS/OX) ; 60 mm (GO) ; 32.6 mm (RG)
pitch s           : 0.71 c  -> 71.0 mm (c=100 mm)
setting angle bs  : 33.3° (nominal) ; 33.29° (measured, BS)
inlet flow angle b1: 30°
outlet Re2        : 8e5 (based on outlet conditions and chord)
outlet isentropic Mach: 0.78 (subsonic reference) / 0.97 (transonic reference)
geometry source   : Table 1 corrected coordinates (GO/BS/OX), see ls59_coords.csv
```

---

## 8. Citation format

Author-year (default):

> Kiock, R., Lehthaus, F., Baines, N.C., & Sieverding, C.H. (1985/1986). The transonic flow through a plane turbine cascade as measured in four European wind tunnels. *ASME Paper 85-IGT-44*; *Journal of Engineering for Gas Turbines and Power*, 108(2), 277–284. https://doi.org/10.1115/1.3239900

BibTeX can be generated from the fields of the table above (volume 108, issue 2, pages 277–284; the DOI has been verified).
