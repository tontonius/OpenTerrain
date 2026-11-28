# Stochastic geomorphological transport for terrain erosion simulation

Nicholas McDonald (erosiv Studio GmbH) and Guillaume Cordonnier (Centre Inria
d'Université Côte d'Azur). *ACM Transactions on Graphics* 45(4), Article 78
(SIGGRAPH 2026). DOI: [10.1145/3811336](https://doi.org/10.1145/3811336).
Project page: <https://erosiv.studio/publications/stochastic-geomorphological-transport>.

This paper is the basis of the `simulate.transport` node
(`crates/terrain-sim/src/erosion/transport.rs`, `shaders/transport.wgsl`).

## Files

| File | What it is |
|---|---|
| `stochastic-geomorphological-transport.pdf` | The original PDF, 12 pages, unchanged |
| `verbatim.txt` | Text of every page as extracted, with `===== PAGE n =====` headers. Includes the margin line numbers and page footers |
| `clean.txt` | The same text with lines that are only line numbers, and the page footers, removed. Easier to read and grep |
| `extract.swift` | The script that made `verbatim.txt` |

The text comes from macOS PDFKit, so two-column pages are interleaved in
places and equations come out as flat text. Check the PDF for equations and
tables (the key parameters are in Table 3, Appendix C).

To regenerate the text:

```bash
swift extract.swift stochastic-geomorphological-transport.pdf verbatim.txt
```

## Licence

The paper is licensed under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
© 2026 the authors. It is redistributed here unmodified (the PDF), and as a
plain-text extraction (the `.txt` files), for reference.
