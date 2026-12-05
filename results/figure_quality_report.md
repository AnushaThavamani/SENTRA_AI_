# IEEE figure and table quality audit

Original manuscript and embedded media were preserved. Three replacement vector figures were created with page-scale typography and rendered to 4x PNG screenshots.

## Existing embedded figure audit

| Embedded file | Pixel dimensions | DOCX display size (in) | Effective resolution | Assessment |
|---|---:|---:|---:|---|
| fig1_pipeline.png | 1020 x 1260 | 2.75 x 3.40 | 371 x 371 dpi | Resolution is adequate for print; small labels/captions should still be checked at actual column scale. |
| fig2_guardrail.png | 1020 x 960 | 3.10 x 2.92 | 329 x 329 dpi | Resolution is adequate for print; small labels/captions should still be checked at actual column scale. |
| fig3_hallucination.png | 1020 x 660 | 3.10 x 2.01 | 329 x 329 dpi | Resolution is adequate for print; small labels/captions should still be checked at actual column scale. |

The source images are raster PNGs even though their effective resolutions are adequate. Figure 1 is the key architecture illustration and was recreated as vector PDF. Figures 2 and 3 were also redrawn to give consistent typography and a new empirical chart tied to locally stored test CSVs.

## Replacement vector figures and screenshots

| Figure | Vector source | Screenshot |
|---|---|---|
| 1 | `revised_figures/vector/figure1_revised_vector.pdf` | `revised_figures/screenshots/figure1_revised_screenshot.png` |
| 2 | `revised_figures/vector/figure2_revised_vector.pdf` | `revised_figures/screenshots/figure2_revised_screenshot.png` |
| 3 | `revised_figures/vector/figure3_revised_vector.pdf` | `revised_figures/screenshots/figure3_revised_screenshot.png` |

Figure 3 reports stored pre-retest and Phase 5 retest test-row pass counts (9 projects/system, 10 tiers/project). It explicitly flags the unreconciled Transformer/SENTRA-AI run 1 historical score; do not cite it as a valid improvement or unchanged result.

## Existing table audit

| Table | Rows (including header) | Columns | Explicit run font sizes in XML |
|---|---:|---:|---|
| 1 | 11 | 3 | 8 pt |
| 2 | 6 | 4 | Inherited styles |
| 3 | 11 | 3 | Inherited styles |

Table I is a compact three-column test-tier table; Table II is a four-column metric comparison; Table III is a three-column timing table. This audit confirms structure but does not validate the underlying Table II results. Those values conflict with current local result records and are flagged for replacement/verification in the revised manuscript draft. Table text layout should be inspected in the target IEEE template after final typesetting; no original table was edited.

## Scope

The revised PDFs and screenshots are artifacts for replacement after author review, not edits to the source DOCX. Final actual-scale legibility should be confirmed in the publisher's compiled IEEE PDF because a DOCX rendering tool was unavailable in this environment.
