# Bundled example

**Scottish Highlands** (*File → Open Example*, or the **Examples** panel) is a 12 × 12 km piece of
the western Highlands, built to show most of what LibreTerrain can do in one editable project:

- **Terrain:** rolling moorland that falls to the sea in the west, highland ridges inland and two rounded,
  glacier-worn massifs. The highest is scaled to Ben Nevis at 1,345 m and sits south-east of the Great Glen's
  south-west end. The **Great Glen** is a straight fault valley running south-west to north-east.
- **Erosion:** hydraulic erosion over 400,000 years of wet Highland weather, then thermal erosion for scree.
- **Water:** **Loch Ness** lies in a drawn basin on the Glen floor, with rivers, hill lochs, a sea loch
  where the Glen meets the coast, and snow on the highest tops.
- **Vegetation tab:** Caledonian pinewood in scattered remnant stands, birch along the wet glens, heather
  across the moor, and boulders on the scree.
- **Colour tab:** brown-purple heather moor, dark pinewoods, grey crags, dark peaty lochs and a blue sea,
  plus a splat map and normal map.

Comment boxes in the graph label each stage. Heights, water, snow, wetness, vegetation densities and points,
the colour map, splat weights and normal map are marked for a 2,049² build.

Species presets for the vegetation nodes (`species/*.yaml`) are listed in each Trees, Shrubs, Grass and
Debris / Rocks node's settings.

The test suite loads and builds every `.jlterrain` in this folder, so keep examples loadable with built-in
nodes.
