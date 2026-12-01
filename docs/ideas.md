# UX ideas

A backlog of interaction and product ideas collected from brainstorming:
terrain tools, node-graph tools and adjacent creative software. Nothing here
is committed to. [ROADMAP.md](../ROADMAP.md) holds what is actually planned.

✅ marks ideas the editor already has, at least in a basic form.

## Principles

1. Let users express intent rather than implementation.
2. Make the graph powerful, but not mandatory for every interaction.
3. Show what an operation does before asking users to understand it.
4. Let users point at things instead of describing them numerically.
5. Make experimentation cheap, immediate and reversible.
6. Treat terrain properties as meaningful data, not anonymous pixels.
7. Make the application enjoyable even when there is nothing specific to
   create.

The application could be organised around three authoring domains on one
procedural engine: **Terrain** (what shape is it?), **Selections** (which
parts?) and **Materials** (made of what?), with a shared workspace for the
viewport, analysis, navigation, history and export.

## 1. Product architecture

- **Unified procedural graph:** one project model behind the node editor,
  visual tools, materials and agents.
- **Multiple authoring interfaces:** edit the same graph through nodes, direct
  manipulation, layer stacks or natural language.
- **Semantic terrain data:** sediment, wear and flow are terrain properties,
  not anonymous textures.
- **Named data layers:** several properties travel together through the graph
  (Houdini-style attributes).
- **Terrain provenance:** track which stage produced each property and whether
  it still matches the current terrain.
- **Headless API** ✅ (CLI): evaluate, create, modify and export without the
  UI.
- **Agent-native workflows:** agents edit the same graphs as humans; no AI
  black box.
- **Reusable subgraphs:** package operations as nodes with their own
  interfaces.
- **Hybrid representation:** heightfields alongside meshes and volumes (caves,
  overhangs).
- **Multiple output purposes:** games, 3D assets, heightmaps, material maps
  and standalone renders.

## 2. Node editor ergonomics

- **Portals:** named wireless connections, across the graph and tabs.
- **Chokepoints** ✅ (junctions): pass-through junctions, so you can swap the source of many
  downstream links at once.
- **Shake to disconnect** ✅: shake a node to lift it out of a chain and
  reconnect its neighbours.
- **Lazy mix:** a gesture between two nodes creates a Combine node.
- **Insert on wire** ✅: drop a node onto a wire.
- **Swap inputs:** a shortcut that reverses a Combine's inputs.
- **Linked clones:** duplicates whose parameters stay in sync.
- **Smart node replacement:** replace a node, keeping compatible links and
  settings.
- **Contextual node search** ✅: drag from a port to find compatible nodes.
- **Ghost connections:** suggest where a new node could connect.
- **Built-in modifiers:** invert, clamp, remap and blur on a node without
  extra nodes.
- **Expandable modifiers:** turn inline modifiers into nodes and back.
- **Quickmarks:** keyboard bookmarks for graph positions and zoom.
- **Semantic zoom:** nodes simplify into blocks and group labels as you zoom
  out.
- **Dependency selection:** select everything upstream or downstream of a
  node.
- **Scratchpad:** a separate area for experimental chains.
- **Wire preview:** hover a wire to see what flows through it.
- **Middle-click inspection:** resolution, value range, time and memory of a
  node.
- **Node bypass:** disable a node without disconnecting it.
- **Shortcodes:** type `er` for Erosion.
- **Smart paste:** paste an image or heightmap to create an import node.
- **Graph sharing:** copy nodes as text to paste into chat, issues and so on.
- **Code node:** write custom operations in the app.
- **Graph linting:** flag disconnected nodes, missing files and similar
  problems.

## 3. Accessibility and discoverability

The aim: let people learn procedural generation by making landscapes, rather
than requiring it before they can.

- **Visual node gallery:** browse nodes by thumbnails of their effect.
- **Before-and-after previews** of what an operation does.
- **Contextual live previews:** thumbnails using the user's own terrain as
  input.
- **What next?:** suggest sensible next operations.
- **Search by intent:** "make pointier" finds the right operations.
- **Starter landscapes:** simple, beautiful, annotated graphs to take apart.
- **Progressive complexity:** essential parameters first, advanced ones on
  demand.
- **Stack view:** show linear chains as a vertical layer stack.
- **Human-readable graph descriptions** in plain language.
- **Friendly port labels.**
- **Animated tooltips** demonstrating an operation.
- **Parameter illustrations** of what a parameter changes.
- **Missing-input assistance:** suggest ways to produce an unconnected input.
- **Interactive recipes:** small challenges that teach a concept.
- **Beautiful defaults:** every node looks good immediately.
- **Temporary audition:** try an operation without adding it.
- **Hover help panel:** a small panel in the lower left that explains
  whatever is under the pointer (a node, parameter, port or control) and its
  shortcuts, instead of tooltips and hint text in the sidebars.

## 4. Parameters and controls

- **Value ladder:** drag vertically to pick precision, then horizontally to
  change the value.
- **Inline maths and units:** `1200/3`, `2.5km`, `45deg` in number fields.
- **Favourite parameters:** star parameters from any node into one inspector.
- **Exposed parameters:** promote node parameters to project-level controls.
- **Custom control panels:** simplified interfaces for complex graphs
  (TouchDesigner's Perform Mode).
- **Paste as reference:** paste a parameter as a live link, not a value.
- **Parameter locking:** keep chosen parameters when randomising.
- **Visual presets:** browse presets by thumbnails of their result.
- **Preset audition:** hover a preset to preview it.
- **Reset indicators** ✅: highlight changed parameters, reset individually.
- **What changed?:** highlight parameters changed since the last save or
  snapshot.
- **Interactive histograms:** shape the distribution of elevation, slope and
  so on directly.
- **Progressive evaluation** ✅: low resolution while dragging, full on
  release.

## 5. Masking and selections

Instead of building masks with maths, select parts of the landscape.

- **Procedural selections** from elevation, slope, curvature, sediment, flow,
  noise and so on.
- **Selection inspector:** named, reusable selections outside the visible
  graph.
- **Boolean selections:** add, subtract, intersect, invert.
- **Property eyedropper:** sample a property from the terrain.
- **Procedural magic wand:** click to select similar terrain, with tolerance.
- **Interactive range selection** with histograms and range sliders.
- **Inline masks:** a "Where to apply" section on operations.
- **Extract selection:** promote an inline mask to a named selection or node.
- **Painted selections** on the terrain.
- **Freeze brush:** protect regions from later changes.
- **Mask underlay** ✅: a mask draped over the terrain it affects.
- **Simulation vs result masking:** restrict the simulation itself, or blend
  its result.

## 6. Colouring and materials

Colouring as assigning materials to terrain features, rather than combining
RGB textures.

- **Material layer stack** with familiar layer semantics.
- **Assign material to output:** right-click erosion's sediment output and
  assign sand.
- **Live material dependencies:** materials follow their selections.
- **Viewport material assignment:** click terrain, pick a property, assign a
  material.
- **Material library:** colour, roughness, textures and so on as presets.
- **Layer controls:** reorder, hide, blend and fade without Combine chains.
- **Material mask refinement:** range, falloff, contrast and coverage.
- **Hot-swappable materials** on the same selection.
- **Textured working viewport** ✅ (colour draping): shaded terrain, not just
  greyscale.

## 7. Direct terrain manipulation

Direct manipulation should create or edit procedural instructions underneath,
never edit destructively.

- **Viewport gizmos:** move peaks, change heights, resize generators.
- **Vector-based shaping:** mountains, plateaus and islands from editable
  shapes.
- **Variable-width splines:** rivers, valleys, roads and ridges with width,
  depth and falloff along them.
- **Procedural stamps:** paint with editable procedural features, not static
  heightmaps.
- **QuickShape:** tidy rough strokes into splines, polygons or circles.
- **History brush:** paint back towards an earlier state.
- **Brush presets.**
- **Spatial simulation controls:** paint where rain or erosion is stronger.
- **Spring-loaded tools:** hold a key for a tool, release to return.
- **Radial quick menu** around the cursor.

## 8. Viewport and navigation

- **Independent viewport selection** ✅: the node you edit and the node you
  view are separate.
- **Pinned viewport** ✅.
- **Viewer slots:** assign outputs to number keys.
- **Ground-level mode:** eye height, WASD.
- **Minimap** of camera position and view.
- **Spatial bookmarks:** named cameras with viewport settings.
- **Camera targets:** orbit a chosen peak.
- **Navigation history:** undo camera moves separately.
- **Unbounded exploration** beyond the export bounds, where possible.
- **Scale references:** people, trees, houses.
- **Vertical exaggeration** without changing the data.
- **Sun joystick:** drag the sun.
- **Reference view:** inspiration photos beside the viewport.
- **Lights out:** dim or hide the UI.
- **Second-screen mode:** detach the viewport.
- **Map themes:** saved lighting, overlay and display combinations.
- **Linked cursors** across 2D and 3D views.

## 9. Inspection, analysis and debugging

- **Diagnostic overlays:** elevation, slope, curvature, flow, sediment,
  contours, walkability.
- **Terrain inspector:** hover to read values.
- **Terrain ruler:** distances, height differences, gradients.
- **Cross-sections:** draw a line, see the profile.
- **Clipping plane** through the terrain.
- **Difference view:** what an operation changed (removed vs deposited).
- **A/B comparison:** side by side or a swipe divider.
- **Terrain linting:** seams, extreme slopes, odd ranges.
- **Performance heatmap:** colour nodes by cost.
- **Execution profiler:** time, resolution and memory per node.

## 10. Creative exploration and iteration

- **Variation explorer:** a grid of alternatives from a node or group.
- **Mutate:** reseed selected generators at once.
- **Selective randomisation:** lock good parameters, vary the rest.
- **Snapshot tray:** capture states as thumbnails, restore later.
- **Geological time scrubber:** scrub cached stages of an erosion run.
- **Hot swapping** of generators or operations.
- **Non-destructive playground.**
- **Reproducible screenshots:** save graph, camera and lighting with the
  image.
- **Animatable parameters.**

## 11. Performance and evaluation

- **Incremental evaluation** ✅ and **intelligent caching** ✅.
- **Bake nodes:** freeze expensive results.
- **Suspend evaluation** while making several changes.
- **Region of interest:** evaluate an area at higher resolution where the
  algorithm allows.
- **Progressive refinement** ✅ (preview, then full resolution).
- **Checkpointed simulations** for scrubbing and cheaper re-runs.
- **Real-time responsiveness** as a design requirement.

## 12. Export, rendering and extensibility

- **Export regions:** several areas exported independently.
- **Export recipes** for Unreal, Unity, Blender or custom pipelines.
- **Physical dimensions:** real-world units throughout.
- **Flexible data export:** heightfields, meshes, normals, masks, materials,
  terrain properties.
- **Cinematic rendering** in the app.
- **Atmosphere and lighting** ✅ (partly): scattering, shadows, surface detail.
- **Community node library** and **community landscape library.**
- **Command palette** (Cmd-K).

## Provisional priorities

Not an effort estimate.

- **Foundational:** unified graph and semantic data; responsive evaluation and
  caching; independent edit and preview; portals and chokepoints; reusable
  subgraphs; an attractive real-time viewport; headless API.
- **Differentiators:** procedural selections; material stack; assigning
  materials from node outputs; inline masks; contextual visual node gallery;
  intent-based discovery; direct spatial manipulation; variation explorer.
- **Small but delightful:** favourite parameters; wire previews; value ladder
  and inline maths; visual presets; spatial bookmarks; property eyedropper;
  shake to disconnect; snapshot tray; graph sharing; difference view;
  ground-level exploration; command palette.
- **Longer term:** geological time scrubber; region-of-interest evaluation;
  volumetric terrain; cinematic rendering; history brush; community library.
