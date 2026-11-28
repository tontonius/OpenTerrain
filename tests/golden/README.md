# Golden references

Since 2026.1, node outputs and parameters are frozen: a project opened in a later
version must give the same terrain. Two files pin this.

## `node_hashes.json`: outputs

Every node type is evaluated with default settings at 65² (inputs fed from a fixed
fBm, see `crates/terrain-nodes/tests/support/mod.rs`) and a hash of the result's bits
is stored with the node's `type_version`, e.g. `"v1:75aeb4dff8a2abef"`. `cargo test`
fails if any node's output changes.

A node's output may only change together with a higher `type_version`: blessing
refuses a new hash under the old version. Implement `NodeKind::migrate` so projects
saved with the old version keep their results where possible (for example by setting
a parameter that selects the old behaviour), then regenerate and explain the change
in the pull request:

```sh
LT_BLESS=1 cargo test -p terrain-nodes --test nodes golden
```

The basis noise functions also pin exact values in
`crates/terrain-nodes/src/noise/basis.rs` (`golden_values_never_change`).

## `node_schemas.json`: parameters and ports

For every node type: its `type_version`, input and output port keys and types, and
each parameter's key, kind, range, enum option keys, default and whether a mask can
drive it. Labels, descriptions, units and slider steps are not recorded and can change
freely.

- **Compatible additions** (a new node type, parameter, optional input, output or enum
  option, or a wider range) only need recording:
  `LT_BLESS=1 cargo test -p terrain-nodes --test schemas`.
- **Breaking changes** (removing or renaming anything, changing a default or kind,
  narrowing a range, removing an enum option, making an input required, removing a
  node type) are refused unless the node's `type_version` goes up and
  `NodeKind::migrate` upgrades old parameters. Node types are never removed or renamed.

The project file format itself is frozen by the fixtures in `tests/format/`.
