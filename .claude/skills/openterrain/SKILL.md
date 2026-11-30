---
name: openterrain
description: Build, edit, check and preview OpenTerrain terrain projects (.jlterrain) from the command line. Use when asked to create or change a terrain, add or connect nodes, tune node parameters, check a project for mistakes, or measure and preview what a graph produces.
---

# Working with OpenTerrain projects

An OpenTerrain project is a node graph saved as JSON (`.jlterrain`). Nodes
generate, combine and erode heightfields. The `openterrain` CLI does
everything without the GUI: it can look up nodes, edit the graph, validate the
project, measure an output and render it.

## Setup

Build once from the repository root, then call the binary directly:

```bash
cargo build --release -p openterrain-cli
```

```bash
OT=target/release/openterrain
```

`$OT help` prints every command and flag, including what each `shot` option
means.

## The loop

1. **Find nodes**: `$OT nodes <word>` searches the catalogue.
   `$OT nodes <type>` shows a node's inputs, outputs and parameters, with
   ranges, defaults and units. Read it before you use a node. Never guess
   parameter names.
2. **Edit**: `new`, `add`, `connect`, `set`, `export`. These go through the
   engine's graph API, which checks types, ranges and cycles, keeps node ids
   right and saves the file in place.
3. **Validate**: `$OT validate <project>`. Exit code 0 means no errors. Fix
   every `error`; read the `warning`s.
4. **Measure**: `$OT stats <project>`. It gives height, slope and change
   numbers.
5. **Look**: `$OT render <project> out.png`, then open the PNG with the Read
   tool. Point `render` at any output: it writes the image that suits its type
   (see "Seeing outputs"). Use `shot` for a 3D view.
6. Adjust and repeat. To try a value without saving it, pass
   `--set NODE.PARAM=VALUE` to `render` or `stats`.

Don't hand-edit the JSON. If you must, run `validate` straight after: loading
is forgiving and silently clamps values, drops unknown parameters and bad
links, and turns unknown node types into empty placeholders. `validate` reports
each of those.

If `nodes` finds nothing for a concept, OpenTerrain probably lacks that node.
Say so and build the closest substitute from what exists; don't invent type
names.

## Commands

| Command | What it does |
|---|---|
| `nodes [WORD\|TYPE] [--category C] [--json]` | Searches the catalogue, or shows one type in full |
| `info P` | Shows the world, nodes, parameters that differ from defaults, links in and out, and exports |
| `new P [--size M] [--height MAX\|MIN,MAX] [--seed N] [--force]` | Creates an empty project |
| `world P [--size M] [--height MAX\|MIN,MAX] [--seed N]` | Shows the world, or changes its size, height range or seed |
| `add P TYPE [--from N[.PORT]] [--into N[.PORT]] [--set K=V ...] [--at X,Y]` | Adds a node and **prints its id** on stdout |
| `connect P FROM[.PORT] TO[.PORT]` | Connects two nodes, replacing whatever fed that input |
| `disconnect P NODE.PORT` | Frees an input |
| `set P NODE.PARAM=VALUE ...` | Sets parameters and reports values that were clamped |
| `remove P NODE ...` | Removes nodes, their links and their exports |
| `export P NODE[.PORT] [--format F] [--off]` | Marks an output (format by type: png16 for heights and masks, png8 for colour maps). `--off` alone unmarks every format. `render` and `stats` default to the first exported heightfield. |
| `validate P [--json]` | Lists errors, warnings and notes; exits 1 on errors |
| `stats P [--node N] [--port K] [--res N] [--diff N[.PORT]] [--json]` | Measures an output |
| `render P OUT.png [--res N] [--node N] [--port K] [--png16] [--hillshade]` | Writes an image of one output, chosen by its type |
| `shot P OUT.png [--res N] [--node N] [--height N.PORT] [--yaw D] [--pitch D] [--zoom F] ...` | Writes a 3D view |

Ports are chosen for you when you leave them out:
- `--from` and `connect` take the source's first output that fits.
- They connect it to the target's first free input of a compatible type.

Name the port when it matters:
- Combine's second input is `b`.
- Erosion outputs are `height`, `flow`, `wear` and `deposition`.

In `add`, `--set K=V` without a node id applies to the new node.

## Example: eroded mountain

```bash
P=output/peak.jlterrain
$OT new $P --size 8192 --height 2500 --seed 7
M=$($OT add $P terrain.mountain --set height_m=1600 --set radius_m=3000)
N=$($OT add $P noise.fbm --set feature_size_m=1500 --set height_m=300)
C=$($OT add $P combine.combine --from $M --set mode=add)
$OT connect $P $N $C.b
E=$($OT add $P simulate.multiscale --from $C)
$OT export $P $E.height
$OT validate $P
$OT stats $P --diff $C          # what erosion changed
$OT render $P output/peak.png   # then Read output/peak.png
```

To put a node into an existing chain, use `--from` and `--into` together:
`$OT add P adjust.terrace --from n_0003 --into n_0004.in`.

## Seeing outputs

`render` picks the image by output type:

| Output | Image |
|---|---|
| heightfield | Hillshade. `--png16` gives heights over the world's range, black to white. |
| mask (snow, lakes, rivers, flow, ...) | Its 0..1 values as grey: white is 1. |
| scalar field | Grey from its minimum to its maximum (the range is logged). |
| colour map | The colours themselves. |

`--hillshade` shades a mask or scalar field as relief instead.

`shot` draws the terrain in 3D (on the GPU; `--cpu` to avoid it):
- **Colour.** By default the terrain is neutral grey clay, for judging shape.
  - `--material natural` colours grass, rock and snow by height and slope.
    `--snow` sets its snow line: `2200m`, a 0..1 share of the height range,
    or `none`.
  - **Water draws itself.** Lakes, Rivers and Sea nodes upstream of what
    you shoot show their water, shaded by depth. The log says which nodes;
    `--no-water` hides it. Don't flatten the terrain to the water surface
    yourself (for example a Max with `water_surface`), or there's no depth
    left to draw.
  - Snow and other masks only show up through a colour map. Colour them
    with `colour.colourise`, stack them with `colour.layers`, then
    `shot --node <the layers node>`.
- **Which terrain a colour map is draped over.** The most downstream exported
  heightfield it is built from, or failing that the most downstream exported
  heightfield. The log says which one; `--height NODE.PORT` picks another.
  **Always export the finished terrain**, even when the colour map is what
  you are looking at.
- **Camera.** `--zoom` magnifies: 2 is twice as close and 0.5 twice as far.
  `--yaw` and `--pitch` are in degrees (defaults 46 and 29). `--sun` takes
  `AZIMUTH,ELEVATION`.
- **Image size.** `--res` is the terrain's resolution. The picture is
  1600×1000 unless you pass `--size WxH`.
- **Speed.** The default `--res` is 2048, which can take a minute with
  erosion. Iterate at `--res 1024`, and run long renders in the background.

## Placing rocks and other shapes

Two rock generators make rocks on flat ground:
- `surface.rock_noise` makes separate rocks with ground between them.
- `surface.rocky` makes a continuous shattered rock floor. Its `cracks` and
  `plates` outputs are for colouring, and `plates` also works as Insert's
  `ids`.

`surface.bomber` scatters copies of any shape across the world. There are
two ways to stamp:
- `stamp=shrink` fits the whole shape into each copy: a mountain, a crater.
- `stamp=cutout` takes patches at real scale: Rocky or other textures.

For rock outcrops on a terrain: `surface.rocky` → `surface.bomber`
(`stamp=cutout`, `bury=1`, `fade` around 0.5) → `combine.combine` mode Add
onto the terrain. Bomber's `mask` limits where copies land.

To set separate rocks (`surface.rock_noise`) or other sparse shapes onto a
terrain, use `combine.insert`, not Combine Add or Max:
- Add bends every rock to the slope under it, so rocks look draped.
- Insert stands each rock on one level, so it sits in the slope.

Large patches of ground texture, such as Bomber's Rocky patches, should
follow the terrain, so use Add for those.

Wire it like this:
- Connect the rocks' `height` to `shape` and their `rocks` output to `ids`.
- Connect a mask to `mask` to choose where rocks go.
- Insert's `rock` output masks the visible rocks, for colouring them.

`sink` buries the rocks deeper, and `flatten` with `falloff` cuts a seat for
each one.

## Islands and coasts

`terrain.island` gives a landmass silhouette as a flat plateau. Chaos makes
it ragged, and Shape (any mask) supplies your own outline. Build on it:
- Add noise or a mountain with its `mask` as the Combine mask, so relief
  stays on land.
- Erode it, then `simulate.sea` a little above Island's Base.
- Edge 0 gives sheer walls, which is fine under erosion. Edge in metres
  slopes the coast.

## Sediments (sand, scree, snow)

`simulate.sediments` pours `amount_m` of loose material over the terrain and
lets it settle at `angle_deg`. It runs off steep ground into aprons at the
feet of slopes and fills hollows, and the rock underneath never erodes. Use
it after erosion, and use its `sediment` mask (half bright where the layer is
`amount_m` thick) to colour sand or snow.
- Scale `amount_m` to the cell size and the relief. A few metres dusts the
  hollows; tens of metres buries small detail.
- Grain: `fine` rounds the aprons, `bulky` heaps in clumps and leaves more
  rock bare, `classic` settles plainly. `grainy` adds sample-scale texture.
- The `mask` input ("Where it falls") limits where material is poured.
- On the GPU it takes about a second up to 2048² and two at 4096². Above
  1025² it settles on a coarser grid, then refines at full resolution.

## Water

- `simulate.lakes` fills hollows to their spill level. `simulate.rivers`
  carves channels where enough area drains (Source area). `simulate.sea`
  floods from the world's edges and wears the coast into a beach and cliff.
- Each one outputs `height` (bed), `water_surface`, its water mask, and
  `depth`: 0 at the shore, 1 at Depth range (Lakes, Sea) or at the river's
  Depth (Rivers). Use `depth` for colouring water from shallow to deep.
- Rivers' `river` mask is soft. Threshold it around 0.05, not 0.5, or thin
  streams break into pieces.
- Rivers start only where enough area drains. On a lone peak they begin
  partway down; lower Source area to start them higher.

## Noise heights

Noise nodes (`noise.*`) map their noise onto `base_m` to `base_m + height_m`,
but noise seldom reaches its extremes. Expect most of the terrain to span
about half of `height_m`, centred on `base_m + height_m / 2`. Check the real
range with `stats`.

## Masks

- Mask nodes (`data.slope`, `data.height_mask`, `data.flow`, ...) output 0..1.
- **Combine masks with `data.mask_combine`**, not `combine.combine`. It
  offers multiply, screen, add, subtract, difference, min, max and blend on
  0..1 values, plus clamp and invert. `combine.combine` works in metres and
  outputs a terrain.
- Heightfields and masks convert into each other automatically, through the
  world's height range: a mask of 0..1 becomes heights from the range's
  minimum to its maximum, and back. So a noise in metres used as a mask only
  covers part of 0..1 (an fBm of 1000 m in a 0..2500 m world reaches about
  0.4). Check a mask's real range with `stats` before thresholding it.
- Colour maps only feed colour inputs, and point sets only feed point-set
  inputs.
- To limit where something applies, connect a mask into a node's optional
  `mask` input, for example `$OT connect P SLOPE COMBINE.mask`.
- Parameters marked *(drivable)* in `nodes TYPE` can take a mask:
  `$OT connect P MASK NODE.height_m`. This exposes the parameter as a port
  for you. The mask **scales** the value: black is 0 and white is the value
  that was set.

## Reading `stats`

- `range uses X%`: how much of the world's height range the terrain spans.
  - A few percent means the terrain is nearly flat at this scale.
  - `at the floor` is ground sitting exactly at the range's minimum, such as
    flat land around a mountain at 0 m. That is fine.
  - An `OUTSIDE the range` line means heights fall below or above the range
    and are flattened on export. Widen it with `world P --height MIN,MAX`, or
    lower the terrain.
- `slope`:
  - `flat(<2°)` is plains and valley floors.
  - `steep(>35°)` and `cliff(>55°)` are rock faces. Natural mountains have a
    little cliff, not most of the terrain.
- `--diff OTHER`: compares the output with another, normally an erosion node
  with its own input.
  - It reports how much changed: the mean and largest cut and fill, the share
    of cells cut or filled, and the volume removed and deposited.
  - A `changed` share close to 0 means the erosion has almost no effect.
- Masks report their mean and coverage (the share above 0.5 and above 0.05).
- `--json` gives the same numbers in a form to compare between runs.

## Speed and resolution

- `render` and `stats` run on the GPU by default. Pass `--cpu` for bit-exact
  results, but it can be hundreds of times slower for erosion.
- Erosion nodes don't depend on cell size, so a low-resolution preview shows
  the same terrain as the final one.
  - Iterate with `stats --res 256` or `512` and `render --res 1024`.
  - Go higher only for the final image.
- Results are cached within one command. `stats --diff` reuses the upstream
  work.

## Conventions

- Distances and heights are metres: parameters ending in `_m`.
- Positions are measured from the world's centre.
- Node ids are `n_XXXX` hex and are never reused. Capture them from `add`
  rather than predicting them.
- Write scratch projects and images under `output/`, which git ignores.
- Leave the sample projects in `assets/samples/` alone unless asked: they
  are the editor's starter files.
