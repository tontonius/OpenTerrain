# Upstream: LibreTerrain

The engine crates in this workspace are forked from
[LibreTerrain](https://gitlab.com/libreterrain/libreterrain)
(© EllisonDigital, MIT OR Apache-2.0), at commit
`13728048040938fdb258f1124670fee879d77e9d` (2026.3.0, 2026-11-16).

| Here | Upstream | Changes at fork time |
|---|---|---|
| `crates/terrain-field` | `crates/terrain-field` | Cargo description |
| `crates/terrain-core` | `crates/terrain-core` | Cargo description |
| `crates/terrain-sim` | `crates/terrain-sim` | Cargo description |
| `crates/terrain-nodes` | `crates/terrain-nodes` | Cargo description; `app/examples` paths now `assets/examples`. Later: thermal outlier tolerance in `gpu_check.rs` (M1) |
| `shaders/` | `shaders/` | none at fork time. Later: `common/hash.glsl` without `uaddCarry` / `umulExtended`, for naga (M1) |
| `assets/examples/` | `app/examples/` | none |
| `tests/` | `tests/` | none |

Not taken: the Godot editor (`app/`, `crates/terrain-godot`), the MCP server
(`crates/terrain-mcp`), import helpers and packaging.

"LibreTerrain" and its logo are reserved by EllisonDigital, so this project
ships under its own name. Some user-facing strings in the engine (project
file errors, export `generator` fields) still say "LibreTerrain"; decide
whether to rename them before a release, keeping in mind that the project
file format itself is shared with upstream.

To pull upstream changes, diff the upstream crates against the commit above
and apply them here by hand.
