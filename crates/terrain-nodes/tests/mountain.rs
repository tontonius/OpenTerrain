//! Mountain version 2: old projects keep their look.

use std::collections::BTreeMap;

use terrain_core::seed::fnv1a64;
use terrain_core::{ParamValue, Project};

/// The version-1 node's `out` at 65² with default parameters, from
/// `tests/golden/node_hashes.json` before version 2.
const V1_HASH: u64 = 0x4f30_64be_29ac_d519;

#[test]
fn a_version_1_mountain_loads_as_classic_with_the_same_output() {
    let reg = terrain_nodes::registry();
    let kind = reg.get("terrain.mountain").unwrap();
    // A version-1 node as saved: only the parameters someone changed (here
    // none but its old Style choice, at its default).
    let mut params = BTreeMap::from([("style".to_string(), ParamValue::Text("alpine".into()))]);
    kind.migrate(1, &mut params).unwrap();
    assert_eq!(params.get("style"), Some(&ParamValue::Text("classic".into())));
    assert_eq!(params.get("classic_style"), Some(&ParamValue::Text("alpine".into())));

    let mut p = Project::default();
    let id = p.graph.add_node(&reg, "terrain.mountain", [0.0, 0.0]).unwrap();
    for (key, value) in params {
        p.graph.set_param(&reg, &id, &key, value).unwrap();
    }
    let spec = terrain_core::GridSpec::full_world(&p.world, 65).unwrap();
    let out = terrain_core::evaluate_node(&p.graph, &reg, &p.world, spec, &id, &Default::default()).unwrap();
    let bytes: Vec<u8> = out["out"].samples().iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(fnv1a64(&bytes), V1_HASH);
}
