# Frozen project format

Project format 1 (`format_version: 1`, binary container 1) is the stable format of
LibreTerrain 2026.1. The projects in `v1/` were saved by 2026.1, as `.jlterrain`
(JSON) and `.lterrain` (binary) copies of three examples that between them use every
part of the format: the Terrain, Vegetation and Colour tabs, portals, mask-driven
parameters, several outputs per node, export marks, tiled build settings and editor
state.

**Never edit or regenerate these files.** `crates/terrain-nodes/tests/format.rs`
checks that they:

- open without warnings, and every exported output still evaluates;
- hold the same project in both encodings;
- are written back exactly as they were (apart from `app_version`) while the
  format is still 1.

Adding to the format is allowed only in ways a 2026.1 file can't notice: a new field must
be optional (`#[serde(default)]`) and left out when it has its default value. Any other
change bumps `FORMAT_VERSION` in `crates/terrain-core/src/project.rs`, adds a migration
from 1, and adds a `v2/` folder next to this one; `v1/` stays and must keep opening.

Node parameters are frozen separately, by `tests/golden/node_schemas.json`
(see `tests/golden/README.md`).
