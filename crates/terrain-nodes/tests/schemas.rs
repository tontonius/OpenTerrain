//! Node parameters and ports are frozen as of 2026.1. `tests/golden/node_schemas.json`
//! records, for every node type, what project files depend on: its
//! `type_version`, port keys and types, and parameter keys, kinds, ranges,
//! enum options, defaults and whether they can be driven by a mask. Labels,
//! descriptions, units and slider steps are free to change.
//!
//! Compatible additions (a new node type, parameter, optional input, output or
//! enum option, or a wider range) need only a re-bless:
//! `LT_BLESS=1 cargo test -p terrain-nodes --test schemas`.
//! Anything that could change what a saved project means needs a higher
//! `type_version` and a [`terrain_core::NodeKind::migrate`] that upgrades old
//! parameters; blessing refuses it otherwise.

mod support;

use std::collections::BTreeMap;

use serde_json::{Value, json};

use support::registry;

fn stored_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/node_schemas.json")
}

/// The part of a schema that project files depend on.
fn contract(schema: &terrain_core::NodeSchema) -> Value {
    let ports = |ports: &[terrain_core::PortDef]| -> Value {
        ports
            .iter()
            .map(|p| {
                let mut entry = json!({ "type": p.ty.key(), "optional": p.optional });
                if let Some(unit) = p.unit {
                    entry["unit"] = serde_json::to_value(unit).unwrap();
                }
                (p.key.clone(), entry)
            })
            .collect::<serde_json::Map<_, _>>()
            .into()
    };
    let params: serde_json::Map<String, Value> = schema
        .params
        .iter()
        .map(|p| {
            let mut v = serde_json::to_value(p).unwrap();
            let o = v.as_object_mut().unwrap();
            for k in ["key", "label", "unit", "description", "step", "scrub_scale"] {
                o.remove(k);
            }
            // Enum option keys are stored in projects; their labels are not.
            if let Some(options) = o.get_mut("options") {
                *options = options
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|pair| pair[0].clone())
                    .collect::<Vec<_>>()
                    .into();
            }
            (p.key.clone(), v)
        })
        .collect();
    let v = json!({
        "type_version": schema.type_version,
        "inputs": ports(&schema.inputs),
        "outputs": ports(&schema.outputs),
        "params": params,
    });
    // Through text, so stored and current numbers are parsed the same way.
    serde_json::from_str(&v.to_string()).unwrap()
}

/// Why `now` can't read projects saved with `was` under the same type_version.
fn breaking_changes(type_id: &str, was: &Value, now: &Value) -> Vec<String> {
    let mut out = Vec::new();
    let mut say = |s: String| out.push(format!("{type_id}: {s}"));
    for (dir, what) in [("inputs", "input"), ("outputs", "output")] {
        let (old, new) = (was[dir].as_object().unwrap(), now[dir].as_object().unwrap());
        for (k, o) in old {
            match new.get(k) {
                None => say(format!("{what} '{k}' removed")),
                Some(n) if n["type"] != o["type"] => say(format!("{what} '{k}' changed type")),
                Some(n) if n["unit"] != o["unit"] => say(format!("{what} '{k}' changed physical unit")),
                Some(n) if dir == "inputs" && n["optional"] == false && o["optional"] == true => {
                    say(format!("input '{k}' is no longer optional"))
                }
                _ => {}
            }
        }
        if dir == "inputs" {
            for (k, n) in new {
                if !old.contains_key(k) && n["optional"] == false {
                    say(format!(
                        "new input '{k}' is required, so old projects leave it unconnected"
                    ));
                }
            }
        }
    }
    let (old, new) = (
        was["params"].as_object().unwrap(),
        now["params"].as_object().unwrap(),
    );
    for (k, o) in old {
        let Some(n) = new.get(k) else {
            say(format!("parameter '{k}' removed"));
            continue;
        };
        if n["kind"] != o["kind"] {
            say(format!("parameter '{k}' changed kind"));
            continue;
        }
        if n["default"] != o["default"] {
            say(format!(
                "parameter '{k}' changed default (projects store only changed values)"
            ));
        }
        if o["drivable"] == true && n["drivable"] == false {
            say(format!("parameter '{k}' can no longer be driven by a mask"));
        }
        let num = |v: &Value, f: &str| v[f].as_f64();
        if let (Some(a), Some(b)) = (num(o, "min"), num(n, "min"))
            && b > a
        {
            say(format!("parameter '{k}' range narrowed (min {a} -> {b})"));
        }
        if let (Some(a), Some(b)) = (num(o, "max"), num(n, "max"))
            && b < a
        {
            say(format!("parameter '{k}' range narrowed (max {a} -> {b})"));
        }
        if let (Some(a), Some(b)) = (o["options"].as_array(), n["options"].as_array()) {
            for opt in a.iter().filter(|x| !b.contains(x)) {
                say(format!("parameter '{k}' option {opt} removed"));
            }
        }
    }
    out
}

#[test]
fn node_schemas_are_frozen() {
    let reg = registry();
    let current: BTreeMap<String, Value> = reg
        .schemas()
        .filter(|s| !s.type_id.starts_with("test."))
        .map(|s| (s.type_id.clone(), contract(s)))
        .collect();
    let stored: BTreeMap<String, Value> = serde_json::from_str(
        &std::fs::read_to_string(stored_path()).expect("tests/golden/node_schemas.json missing"),
    )
    .unwrap();

    let mut breaking = Vec::new();
    let mut changed = Vec::new();
    for (type_id, was) in &stored {
        let Some(now) = current.get(type_id) else {
            breaking.push(format!(
                "{type_id}: node type removed (project files store it; never remove or rename one)"
            ));
            continue;
        };
        let (v_was, v_now) = (
            was["type_version"].as_u64().unwrap(),
            now["type_version"].as_u64().unwrap(),
        );
        if v_now < v_was {
            breaking.push(format!("{type_id}: type_version went down ({v_was} -> {v_now})"));
        } else if v_now == v_was {
            breaking.extend(breaking_changes(type_id, was, now));
        }
        if now != was {
            changed.push(format!("{type_id} changed"));
        }
    }
    for type_id in current.keys().filter(|k| !stored.contains_key(*k)) {
        changed.push(format!("{type_id} is new"));
    }

    assert!(
        breaking.is_empty(),
        "node changes that would alter saved projects:\n  {}\nBump the node's type_version and implement \
         NodeKind::migrate so projects saved before keep their meaning, then re-bless.",
        breaking.join("\n  ")
    );
    if std::env::var_os("LT_BLESS").is_some() {
        std::fs::write(
            stored_path(),
            serde_json::to_string_pretty(&current).unwrap() + "\n",
        )
        .unwrap();
        return;
    }
    assert!(
        changed.is_empty(),
        "node schemas changed compatibly:\n  {}\nRe-run with LT_BLESS=1 to record them.",
        changed.join("\n  ")
    );
}

#[test]
fn breaking_changes_are_caught() {
    let was = json!({
        "type_version": 1,
        "inputs": { "in": { "type": "heightfield", "optional": false } },
        "outputs": { "out": { "type": "heightfield", "optional": false } },
        "params": {
            "a": { "kind": "float", "min": 0.0, "max": 10.0, "default": 1.0, "drivable": true },
            "mode": { "kind": "enum", "options": ["x", "y"], "default": "x", "drivable": false },
        },
    });
    assert!(breaking_changes("t", &was, &was).is_empty());
    let scalar = json!({
        "type_version": 1,
        "inputs": { "in": { "type": "scalar_field", "optional": false, "unit": "celsius" } },
        "outputs": { "out": { "type": "scalar_field", "optional": false, "unit": "celsius" } },
        "params": {},
    });
    let mut changed_unit = scalar.clone();
    changed_unit["outputs"]["out"]["unit"] = json!("metres");
    assert_eq!(breaking_changes("t", &scalar, &changed_unit).len(), 1);

    // Additions are compatible.
    let mut now = was.clone();
    now["inputs"]["mask"] = json!({ "type": "mask", "optional": true });
    now["outputs"]["flow"] = json!({ "type": "mask", "optional": false });
    now["params"]["b"] = json!({ "kind": "bool", "default": false, "drivable": false });
    now["params"]["a"]["max"] = json!(20.0);
    now["params"]["mode"]["options"] = json!(["x", "y", "z"]);
    assert!(breaking_changes("t", &was, &now).is_empty());

    let broken = |edit: &dyn Fn(&mut Value)| {
        let mut now = was.clone();
        edit(&mut now);
        breaking_changes("t", &was, &now)
    };
    assert_eq!(broken(&|v| v["params"]["a"]["default"] = json!(2.0)).len(), 1);
    assert_eq!(broken(&|v| v["params"]["a"]["min"] = json!(0.5)).len(), 1);
    assert_eq!(broken(&|v| v["params"]["a"]["drivable"] = json!(false)).len(), 1);
    assert_eq!(
        broken(&|v| v["params"]["mode"]["options"] = json!(["x"])).len(),
        1
    );
    assert_eq!(
        broken(&|v| {
            v["params"].as_object_mut().unwrap().remove("a");
        })
        .len(),
        1
    );
    assert_eq!(broken(&|v| v["params"]["a"]["kind"] = json!("int")).len(), 1);
    assert_eq!(
        broken(&|v| {
            v["outputs"].as_object_mut().unwrap().remove("out");
        })
        .len(),
        1
    );
    assert_eq!(
        broken(&|v| v["inputs"]["in"]["type"] = json!("color_map")).len(),
        1
    );
    assert_eq!(
        broken(&|v| v["inputs"]["b"] = json!({ "type": "mask", "optional": false })).len(),
        1
    );
}
