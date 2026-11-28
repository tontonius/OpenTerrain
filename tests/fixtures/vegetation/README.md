# Released vegetation compatibility fixtures

These files were recorded from clean release tags, before any 2026.3 vegetation changes:

| Fixture | Release commit |
| --- | --- |
| `v2026.1.0` | `51124a983d9b13e18d8b881f3313f841d582896e` |
| `v2026.2.0` | `d22fe5c52690df3b03dbab5541a842387260a15a` |

Each release has its own `.jlterrain` and `.lterrain` project, written by that release's serializers, plus a `.json` record of CPU results. The projects contain Trees, Shrubs, Grass, Debris, and Pack Masks, with connected Water, Snow, Allowed area, Occupied, and driven Coverage. Their files record explicit parameters and export marks. Parameters omitted from the files use that release's node defaults.

The JSON fingerprints cover every output at 65 and 129 samples per side, sorted point positions and attributes as raw `f32` bits, species names, CSV and JSON point export bytes, and tiled Pack Masks and Trees points. Tests run each release file format at one and four Rayon threads and check load/save/reload migration idempotence. FNV-1a 64-bit is used only as a compact exact-change detector; the fixture projects remain available for debugging any mismatch. The existing million-point performance test in `crates/terrain-nodes/tests/vegetation.rs` remains the performance baseline.

The `LT_RECORD_VEGETATION_RELEASE` path in `vegetation_release.rs` is for recording a *released tag only*. To reproduce a record, check out the corresponding commit in a separate worktree, copy that test file into `crates/terrain-nodes/tests/`, and run:

```sh
LT_RECORD_VEGETATION_RELEASE=v2026.1.0 cargo test -p terrain-nodes --test vegetation_release released_projects_keep_exact_cpu_outputs
```

Replace the tag name when recording 2026.2. The test writes to `tests/fixtures/vegetation/` inside that worktree. Never update these records to accommodate a behavior change in a later release; make the versioned legacy evaluation path reproduce them.
