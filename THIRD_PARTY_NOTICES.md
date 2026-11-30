# Third-party notices

OpenTerrain is MIT OR Apache-2.0 (see [LICENSE-MIT](LICENSE-MIT) and
[LICENSE-APACHE](LICENSE-APACHE)). It includes or derives from the work
below, under the terms given. Rust crates pulled in through Cargo carry
their own licences and are not listed here.

## LibreTerrain

The engine crates (`terrain-field`, `terrain-sim`, `terrain-core`,
`terrain-nodes`), `shaders/`, `assets/examples/` and `tests/` are forked from
[LibreTerrain](https://gitlab.com/libreterrain/libreterrain),
© EllisonDigital and the LibreTerrain contributors, MIT OR Apache-2.0: the
same licences as this project, whose licence files carry their copyright.
"LibreTerrain" and its logo are reserved by EllisonDigital. See
[UPSTREAM.md](UPSTREAM.md) for the fork point and changes.

## gpui-node-graph

`vendor/gpui-node-graph/` is vendored from
[ignition-is-go/gpui-node-graph](https://github.com/ignition-is-go/gpui-node-graph),
© gpui-node-graph contributors, Apache-2.0. Its licence is in
[vendor/gpui-node-graph/LICENSE](vendor/gpui-node-graph/LICENSE), and our
changes are listed in
[vendor/gpui-node-graph/UPSTREAM.md](vendor/gpui-node-graph/UPSTREAM.md).

## MultiScaleErosion (Schott et al. 2024)

Multiscale Erosion (`crates/terrain-sim/src/erosion/multiscale.rs`,
`shaders/multiscale.comp`) follows the passes of the shaders in
[H-Schott/MultiScaleErosion](https://github.com/H-Schott/MultiScaleErosion),
the code of Schott, Paris, Galin, Guérin et al., "Terrain Amplification using
Multi-scale Erosion" (ACM TOG 2024):

```
MIT License

Copyright (c) 2023 Schott

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Stochastic geomorphological transport (McDonald & Cordonnier 2026)

`docs/papers/mcdonald-cordonnier-2026/` holds the paper and its extracted
text: Nicholas McDonald and Guillaume Cordonnier, ACM Transactions on
Graphics 45(4), Article 78 (SIGGRAPH 2026),
[doi:10.1145/3811336](https://doi.org/10.1145/3811336), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Transport Erosion
implements the method the paper describes.

## Copernicus data (SatMaps)

`assets/satmaps/library.json` contains colours derived from modified
Copernicus Sentinel data (Sentinel-2 L2A, via Earth Search on AWS Open Data)
and Copernicus DEM GLO-30 (© DLR e.V. 2010-2014 and © Airbus Defence and
Space GmbH 2014-2018, provided under COPERNICUS by the European Union and
ESA), under the free and open Copernicus data licence. See
[assets/satmaps/README.md](assets/satmaps/README.md).
