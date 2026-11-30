//! `openterrain nodes`: the node catalogue, for people and agents.
//!
//! Without a type it lists every node (optionally filtered); with one it shows
//! that node's ports and parameters in full. `--json` prints the schemas as the
//! engine declares them.

use terrain_core::{NodeSchema, ParamDef, ParamKind, PortDef};

use crate::show_value;

pub fn run(args: &[String]) -> Result<(), String> {
    let mut type_id = None;
    let mut search: Vec<String> = Vec::new();
    let mut category = None;
    let mut json = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--json" => json = true,
            "--search" => search.push(it.next().ok_or("--search needs a value")?.to_lowercase()),
            "--category" => category = Some(it.next().ok_or("--category needs a value")?.to_lowercase()),
            f if f.starts_with("--") => return Err(format!("unknown flag {f}")),
            t => type_id = Some(t.to_string()),
        }
    }

    let registry = terrain_nodes::registry();
    let mut schemas: Vec<&NodeSchema> = registry.schemas().collect();
    schemas.sort_by(|a, b| (&a.category, &a.type_id).cmp(&(&b.category, &b.type_id)));

    // A bare word that isn't a type id is a search: `nodes erosion`.
    if let Some(t) = type_id.take_if(|t| !t.contains('.') && registry.schema(t).is_none()) {
        search.push(t.to_lowercase());
    }
    if let Some(t) = type_id {
        let schema = registry.schema(&t).ok_or_else(|| {
            let close = suggest(&t, schemas.iter().map(|s| s.type_id.as_str()));
            format!("unknown node type {t:?}{close}")
        })?;
        if json {
            println!("{}", serde_json::to_string_pretty(schema).map_err(|e| e.to_string())?);
        } else {
            print_detail(schema);
        }
        return Ok(());
    }

    // Ranked as in the editor's add-node menu: best category first, best
    // match first within it.
    let query = search.join(" ");
    schemas.retain(|s| category.as_ref().is_none_or(|c| s.category.to_lowercase() == *c));
    let scored: Vec<(&str, Option<u32>)> = schemas
        .iter()
        .map(|s| {
            let keywords = terrain_core::search::keywords(s);
            let fields = terrain_core::search::Fields {
                label: &s.label,
                id: &s.type_id,
                category: &s.category,
                keywords: &keywords,
                description: &s.description,
            };
            (s.category.as_str(), terrain_core::search::score(&query, &fields))
        })
        .collect();
    let schemas: Vec<&NodeSchema> = terrain_core::search::order_grouped(&scored)
        .into_iter()
        .map(|i| schemas[i])
        .collect();

    if json {
        println!("{}", serde_json::to_string_pretty(&schemas).map_err(|e| e.to_string())?);
        return Ok(());
    }
    if schemas.is_empty() {
        return Err(format!(
            "no node matches {query:?}; try another word for what it should do, fewer words, or \
             `openterrain nodes` for the full list (OpenTerrain may not have such a node)"
        ));
    }
    let mut last = "";
    for s in schemas.iter() {
        if s.category != last {
            println!("{}:", if s.category.is_empty() { "Other" } else { &s.category });
            last = &s.category;
        }
        println!("  {:<28} {:<24} {}", s.type_id, s.label, first_sentence(&s.description));
    }
    eprintln!("{} node types; `openterrain nodes TYPE` for ports and parameters", schemas.len());
    Ok(())
}

fn print_detail(s: &NodeSchema) {
    println!("{} — {} ({})", s.type_id, s.label, s.category);
    if !s.description.is_empty() {
        println!("\n{}", s.description);
    }
    let ports = |title: &str, ports: &[PortDef]| {
        if ports.is_empty() {
            return;
        }
        println!("\n{title}:");
        for p in ports {
            let unit = p.unit.map(|u| format!(" [{u:?}]")).unwrap_or_default();
            let opt = if p.optional { ", optional" } else { "" };
            println!("  {:<16} {}{unit}{opt} — {}", p.key, p.ty.key(), p.label);
        }
    };
    ports("inputs", &s.inputs);
    ports("outputs", &s.outputs);
    if !s.params.is_empty() {
        println!("\nparameters:");
        for p in &s.params {
            print_param(p);
        }
    }
    if s.params.iter().any(|p| p.drivable) {
        println!("\n(drivable) parameters accept a mask: `openterrain connect PROJECT MASK_NODE NODE.PARAM`.");
    }
}

fn print_param(p: &ParamDef) {
    let unit = if p.unit.is_empty() { String::new() } else { format!(" {}", p.unit) };
    let kind = match &p.kind {
        ParamKind::Float { min, max, .. } => format!("float {min}..{max}{unit}"),
        ParamKind::Int { min, max } => format!("int {min}..{max}{unit}"),
        ParamKind::Bool => "bool".into(),
        ParamKind::Enum { options } => {
            let keys: Vec<&str> = options.iter().map(|(k, _)| k.as_str()).collect();
            format!("one of {}", keys.join(" | "))
        }
        ParamKind::Curve => "curve (JSON [[x,y],...] in 0..1)".into(),
        ParamKind::Gradient => "gradient (JSON [[t,r,g,b],...])".into(),
        ParamKind::File { .. } => "file path".into(),
        ParamKind::Text => "text".into(),
        ParamKind::Polygons => "polygons (JSON)".into(),
    };
    let drivable = if p.drivable { " (drivable)" } else { "" };
    println!("  {:<20} {kind}, default {}{drivable}", p.key, show_value(&p.default));
    let mut about = p.label.clone();
    if !p.description.is_empty() {
        about = format!("{about}: {}", p.description);
    }
    println!("  {:<20} {about}", "");
}

fn first_sentence(s: &str) -> &str {
    let s = s.trim();
    let b = s.as_bytes();
    for (i, _) in s.match_indices(". ") {
        let next_upper = b.get(i + 2).is_some_and(|c| c.is_ascii_uppercase());
        let abbrev = s[..i].ends_with("e.g") || s[..i].ends_with("i.e") || s[..i].ends_with("etc");
        if next_upper && !abbrev {
            return &s[..=i];
        }
    }
    s
}

/// ", did you mean: a, b?" for the names closest to `wanted`, or "".
pub(crate) fn suggest<'a>(wanted: &str, names: impl Iterator<Item = &'a str>) -> String {
    let w = wanted.to_lowercase();
    let tail = w.rsplit('.').next().unwrap_or(&w).to_string();
    let mut scored: Vec<(usize, &str)> = names
        .filter_map(|n| {
            let l = n.to_lowercase();
            let ltail = l.rsplit('.').next().unwrap_or(&l);
            let d = if tail.len() >= 3 && (ltail.contains(&tail) || (ltail.len() >= 3 && tail.contains(ltail))) {
                0
            } else {
                edit_distance(&w, &l).min(edit_distance(&tail, ltail))
            };
            (d <= (tail.len() / 3).max(2)).then_some((d, n))
        })
        .collect();
    scored.sort();
    let best: Vec<&str> = scored.iter().take(4).map(|(_, n)| *n).collect();
    if best.is_empty() {
        String::new()
    } else {
        format!("; did you mean: {}?", best.join(", "))
    }
}

fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            cur.push((prev[j] + usize::from(ca != *cb)).min(prev[j + 1] + 1).min(cur[j] + 1));
        }
        prev = cur;
    }
    prev[b.len()]
}
