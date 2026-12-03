# Upstream: gpui-node-graph

Vendored from [ignition-is-go/gpui-node-graph](https://github.com/ignition-is-go/gpui-node-graph)
(© gpui-node-graph contributors, Apache-2.0, see `LICENSE`) at commit
`906c6cca092906dd271dbb47362f21ae9d48d8ef` (2026-09-16).

| Here | Upstream |
|---|---|
| `node-graph-core/` | `crates/node-graph-core/` |
| `gpui-node-graph/` | `crates/gpui-node-graph/` |
| `demo/` | `examples/demo/` |

Not taken: the audits, browser (Trunk/WebAssembly) packaging and CI.

## Changes

- Built on gpui-pre 0.3.14 (the GPUI line gpui-kit uses) instead of
  `gpui-unofficial` 1.16.1, with runtime Metal shaders.
- Removed the manual `IntoElement` impls for `NodeScaleElement` and
  `MeasuredElement`: gpui-pre already provides them through a blanket impl.
- `ScrollWheelEvent` / `on_scroll_wheel` renamed to `ScrollEvent` / `on_scroll`
  (deprecated names in gpui-pre).
- Single-key shortcuts (Backspace, R, F) are inactive while the catalog
  search or an in-node text field has focus (key context `text_entry`), so
  they no longer swallow typed characters.
- Navigation: trackpad scrolling pans; pinch, Cmd/Ctrl-scroll and mouse
  wheels zoom in proportion to the scroll amount (upstream zoomed a fixed
  step per event and had no scroll panning).
- Manifests no longer inherit from the upstream workspace.
- Host-configurable catalog: `catalog_width`, `catalog_descriptions`,
  `catalog_on_port_drop` (dragging from a port into empty space opens the
  catalog), and `show_catalog` to open it from a host control.
- Dropping a node on a wire: `wire_drop_insertion` and
  `with_wire_drop_filter` let the host approve wires. An approved drop emits
  `NodeDroppedOnConnection`, and the host commits the move and rewiring
  together.
- `with_catalog_matcher`: the host can score catalog search results; they are
  then ranked (categories by their best match, items by score) instead of
  substring-filtered in catalog order. OpenTerrain plugs in its node search.
- `RoutingChanged` is emitted when the user cycles the connection style (R),
  so the host can persist it.
- `shake_to_disconnect`: shaking a single dragged node sideways (three quick
  reversals) emits `NodeShaken`; the drag continues. `reconcile` keeps an
  in-progress node drag (and the dragged nodes' positions) instead of
  cancelling it, so the host can rewire mid-drag.
- `compact_node_types`: node types drawn as pills (title only, no header
  accent or port labels, ports centred on the edges, the snapshot's size).
  Dropping a wire anywhere on a pill connects to its compatible port.
- `host_port_menu`: a right-click on a port records it (`context_port`)
  and lets the click through, so the host can show its own context menu
  instead of the built-in anchor menu.
- `set_busy_node`: the host marks the node it is computing; it gets a moving
  shine and a progress line along its bottom edge.
- `context_node`: with `host_port_menu`, the node under the last right-click,
  for a host node menu. `set_node_badges`: short host labels drawn as pills
  in a node's header (OpenTerrain marks the terrain and exported nodes).

To pull upstream changes, diff upstream against the commit above and apply
them here by hand.
