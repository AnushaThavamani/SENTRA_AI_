# Figure quality correction (version 2)

This correction supersedes the first generated Figure 3 screenshot/vector in `figure_quality_report.md`; those files are preserved as requested.

A post-render check found that the first chart did not normalize the stored project-system directory names (`sentra`, `single_prompt`, `rag_only`) to the CSV labels. Its retest bars consequently displayed `0/0`. The corrected Figure 3 normalizes these labels and shows:

| System | Retested passes / tests |
|---|---:|
| SENTRA-AI | 34 / 90 |
| Single-prompt | 24 / 90 |
| RAG-only | 27 / 90 |

The warning about Transformer/SENTRA-AI run 1 is split over two lines so it fits the chart page. Corrected artifacts:

- `revised_figures/vector/figure3_revised_vector_v2.pdf`
- `revised_figures/screenshots/figure3_revised_screenshot_v2.png`

The 10/10 historical test record remains unreconciled; both preserved and current harnesses reproduced 3/10 on that saved project. The comparison remains diagnostic, not a validated before/after score.
