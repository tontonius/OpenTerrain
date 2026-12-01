//! Graph edit commands: `new`, `add`, `connect`, `disconnect`, `set`,
//! `remove` and `export`.
//!
//! Each loads the project, changes it through the engine's graph API (which
//! checks types, ranges and cycles), and saves it in place. Node ids are
//! allocated by the graph, so `next_node_id` always stays right.

use std::path::Path;

use terrain_core::node::param_port_key;
use terrain_core::{NodeRegistry, PortDef, PortType, Project, World};

use crate::{apply_set, load, registry_for, show_value, split_port};

/// Horizontal gap between a node and the one `add` places after it.
const STEP_X: f32 = 260.0;

fn save(project: &Project, path: &str) -> Result<(), String> {
    project.save(Path::new(path)).map_err(|e| format!("{path}: {e}"))
}

/// Apply `--size`, `--height` and `--seed` to `world`; other flags are
/// returned for the caller.
fn world_flags(world: &mut World, flags: &[String]) -> Result<Vec<String>, String> {
    let mut rest = Vec::new();
    let mut it = flags.iter();
    while let Some(flag) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| format!("{flag} needs a value"));
        let num = |v: &str| v.trim().parse::<f64>().map_err(|_| format!("{flag}: not a number: {v}"));
        match flag.as_str() {
            "--size" => {
                let v = value()?;
                world.size_m = match v.split_once(',') {
                    Some((x, y)) => [num(x)?, num(y)?],
                    None => [num(&v)?; 2],
                };
            }
            "--height" => {
                let v = value()?;
                world.height_range_m = match v.split_once(',') {
                    Some((lo, hi)) => [num(lo)? as f32, num(hi)? as f32],
                    None => [0.0, num(&v)? as f32],
                };
            }
            "--seed" => world.seed = value()?.parse().map_err(|_| "--seed must be a whole number")?,
            _ => rest.push(flag.clone()),
        }
    }
    world.validate()?;
    Ok(rest)
}

fn describe_world(w: &World) -> String {
    format!(
        "{:.0} x {:.0} m, heights {:?} m, seed {}",
        w.size_m[0], w.size_m[1], w.height_range_m, w.seed
    )
}

pub fn new(path: &str, flags: &[String]) -> Result<(), String> {
    let mut world = World::default();
    let rest = world_flags(&mut world, flags)?;
    let force = match rest.as_slice() {
        [] => false,
        [f] if f == "--force" => true,
        [f, ..] => return Err(format!("unknown flag {f}")),
    };
    if Path::new(path).exists() && !force {
        return Err(format!("{path} exists; pass --force to replace it"));
    }
    let project = Project {
        world: world.clone(),
        ..Default::default()
    };
    save(&project, path)?;
    println!("created {path}: {}", describe_world(&world));
    Ok(())
}

/// Show the world, or change its size, height range or seed. Node
/// parameters in metres are not scaled with it.
pub fn world(path: &str, flags: &[String]) -> Result<(), String> {
    let mut p = load(path)?;
    let before = p.world.clone();
    let rest = world_flags(&mut p.world, flags)?;
    if let Some(f) = rest.first() {
        return Err(format!("unknown flag {f}"));
    }
    if p.world == before {
        println!("{}", describe_world(&p.world));
        return Ok(());
    }
    save(&p, path)?;
    println!("world {} (was {})", describe_world(&p.world), describe_world(&before));
    Ok(())
}

pub fn add(path: &str, type_id: &str, flags: &[String]) -> Result<(), String> {
    let mut from = None;
    let mut into = None;
    let mut sets = Vec::new();
    let mut at = None;
    let mut it = flags.iter();
    while let Some(flag) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--from" => from = Some(value()?),
            "--into" => into = Some(value()?),
            "--set" => sets.push(value()?),
            "--at" => {
                let v = value()?;
                let (x, y) = v.split_once(',').ok_or("--at is X,Y")?;
                at = Some([
                    x.trim().parse().map_err(|_| "--at is X,Y")?,
                    y.trim().parse().map_err(|_| "--at is X,Y")?,
                ]);
            }
            _ => return Err(format!("unknown flag {flag}")),
        }
    }

    let mut p = load(path)?;
    let base = terrain_nodes::registry();
    let registry = registry_for(&base, &p);
    if registry.schema(type_id).is_none() {
        let close = crate::nodes::suggest(type_id, registry.schemas().map(|s| s.type_id.as_str()));
        return Err(format!("unknown node type {type_id:?}{close} (see `openterrain nodes`)"));
    }

    let from = from.as_deref().map(split_port);
    let pos = at.unwrap_or_else(|| place(&p, from.as_ref().map(|(n, _)| n.as_str())));
    let id = p.graph.add_node(&registry, type_id, pos).map_err(|e| e.to_string())?;

    // Parameters reference the new node by its id; let `--set k=v` mean it.
    for s in &sets {
        let s = if s.split_once('=').is_some_and(|(k, _)| !k.contains('.')) {
            format!("{id}.{s}")
        } else {
            s.clone()
        };
        apply_set(&mut p, &s)?;
    }
    let mut report = Vec::new();
    if let Some((src, src_port)) = from {
        report.push(link(&mut p, &registry, &src, src_port, &id, None)?);
    }
    if let Some(into) = into {
        let (dst, dst_port) = split_port(&into);
        report.push(link(&mut p, &registry, &id, None, &dst, dst_port)?);
    }
    save(&p, path)?;
    println!("{id}");
    for r in report {
        eprintln!("connected {r}");
    }
    Ok(())
}

/// Right of `after`, or right of the rightmost node.
fn place(p: &Project, after: Option<&str>) -> [f32; 2] {
    if let Some(n) = after.and_then(|a| p.graph.node(a)) {
        // Below any node already sitting there.
        let mut pos = [n.pos[0] + STEP_X, n.pos[1]];
        while p.graph.nodes().any(|o| (o.pos[0] - pos[0]).abs() < 1.0 && (o.pos[1] - pos[1]).abs() < 1.0) {
            pos[1] += 140.0;
        }
        return pos;
    }
    let right = p.graph.nodes().map(|n| n.pos[0]).fold(None, |m: Option<f32>, x| Some(m.map_or(x, |m| m.max(x))));
    [right.map_or(0.0, |x| x + STEP_X), 0.0]
}

pub fn connect(path: &str, from: &str, to: &str) -> Result<(), String> {
    let mut p = load(path)?;
    let base = terrain_nodes::registry();
    let registry = registry_for(&base, &p);
    let (src, src_port) = split_port(from);
    let (dst, dst_port) = split_port(to);
    let r = link(&mut p, &registry, &src, src_port, &dst, dst_port)?;
    save(&p, path)?;
    println!("connected {r}");
    Ok(())
}

/// Connect `src.src_port` to `dst.dst_port`, choosing a port when one is left
/// out. A drivable parameter name as `dst_port` exposes it and connects to it.
fn link(
    p: &mut Project,
    registry: &NodeRegistry,
    src: &str,
    src_port: Option<String>,
    dst: &str,
    dst_port: Option<String>,
) -> Result<String, String> {
    let src_schema = schema_of(p, registry, src)?;
    let dst_type = p.graph.node(dst).ok_or_else(|| format!("no node {dst}"))?.type_id.clone();

    // A drivable parameter named directly (or as `p:key`): expose it first.
    let inputs = p.graph.input_ports(registry, dst).map_err(|e| e.to_string())?;
    if let Some(k) = dst_port.as_ref().filter(|k| !inputs.iter().any(|i| &i.key == *k)) {
        let key = k.strip_prefix("p:").unwrap_or(k);
        let is_param = registry.schema(&dst_type).and_then(|s| s.param(key)).is_some();
        if is_param {
            p.graph
                .set_exposed(registry, dst, key, true)
                .map_err(|e| format!("{dst}.{key}: {e}"))?;
        }
    }
    let inputs = p.graph.input_ports(registry, dst).map_err(|e| e.to_string())?;
    let dst_port = dst_port.map(|k| {
        if inputs.iter().any(|i| i.key == k) { k } else { param_port_key(&k) }
    });

    let src_port = match src_port {
        Some(k) => k,
        None => {
            let want: Option<PortType> = dst_port
                .as_ref()
                .and_then(|k| inputs.iter().find(|i| &i.key == k))
                .map(|i| i.ty);
            src_schema
                .outputs
                .iter()
                .find(|o| want.is_none_or(|t| o.ty.can_feed(t)))
                .map(|o| o.key.clone())
                .ok_or_else(|| format!("{src} has no output that can feed {dst}; outputs: {}", keys(&src_schema.outputs)))?
        }
    };
    let out_ty = src_schema
        .output(&src_port)
        .ok_or_else(|| format!("{src} has no output {src_port:?}; outputs: {}", keys(&src_schema.outputs)))?
        .ty;
    let dst_port = match dst_port {
        Some(k) => k,
        None => pick_input(p, dst, &inputs, out_ty)
            .ok_or_else(|| format!("{dst} has no free input that takes {}; inputs: {}", out_ty.key(), keys(&inputs)))?,
    };
    p.graph
        .connect(registry, src, &src_port, dst, &dst_port)
        .map_err(|e| match e {
            terrain_core::CoreError::PortNotFound { .. } => {
                format!("{dst} has no input {dst_port:?}; inputs: {}", keys(&inputs))
            }
            e => e.to_string(),
        })?;
    Ok(format!("{src}.{src_port} -> {dst}.{dst_port}"))
}

/// The input an unnamed connection should go to: the first free required
/// input, then the first free optional one, of a type `ty` can feed. Parameter
/// ports are only chosen by name.
fn pick_input(p: &Project, dst: &str, inputs: &[PortDef], ty: PortType) -> Option<String> {
    let fits = |i: &&PortDef| ty.can_feed(i.ty) && i.param.is_empty();
    let free = |i: &&PortDef| p.graph.link_into(dst, &i.key).is_none();
    inputs
        .iter()
        .filter(fits)
        .find(|i| free(i) && !i.optional)
        .or_else(|| inputs.iter().filter(fits).find(|i| free(i)))
        .map(|i| i.key.clone())
}

fn schema_of(p: &Project, registry: &NodeRegistry, id: &str) -> Result<terrain_core::NodeSchema, String> {
    let n = p.graph.node(id).ok_or_else(|| format!("no node {id}"))?;
    registry
        .schema(&n.type_id)
        .cloned()
        .ok_or_else(|| format!("{id} has unknown type {}", n.type_id))
}

fn keys(ports: &[PortDef]) -> String {
    if ports.is_empty() {
        return "none".into();
    }
    ports
        .iter()
        .map(|p| format!("{} ({})", p.key, p.ty.key()))
        .collect::<Vec<_>>()
        .join(", ")
}

pub fn disconnect(path: &str, target: &str) -> Result<(), String> {
    let mut p = load(path)?;
    let (node, port) = split_port(target);
    let port = port.ok_or("disconnect needs NODE.PORT (the input to free)")?;
    let link = p
        .graph
        .link_into(&node, &port)
        .cloned()
        .ok_or_else(|| format!("nothing is connected into {node}.{port}"))?;
    p.graph.disconnect(&node, &port);
    save(&p, path)?;
    println!("disconnected {}.{} -> {node}.{port}", link.from.0, link.from.1);
    Ok(())
}

pub fn set(path: &str, sets: &[String]) -> Result<(), String> {
    let mut p = load(path)?;
    let mut done = Vec::new();
    for s in sets {
        let (node, param, stored) = apply_set(&mut p, s)?;
        let asked = s.split_once('=').map(|(_, v)| v).unwrap_or("");
        let shown = show_value(&stored);
        let clamped = match stored.as_f64() {
            Some(v) => asked.trim().parse::<f64>().is_ok_and(|a| a != v),
            None => false,
        };
        done.push(if clamped {
            format!("{node}.{param} = {shown} (clamped from {asked})")
        } else {
            format!("{node}.{param} = {shown}")
        });
    }
    save(&p, path)?;
    for d in done {
        println!("{d}");
    }
    Ok(())
}

pub fn remove(path: &str, ids: &[String]) -> Result<(), String> {
    let mut p = load(path)?;
    for id in ids {
        p.remove_node(id).map_err(|e| e.to_string())?;
    }
    save(&p, path)?;
    println!("removed {}", ids.join(", "));
    Ok(())
}

pub fn export(path: &str, target: &str, flags: &[String]) -> Result<(), String> {
    let mut format: Option<String> = None;
    let mut on = true;
    let mut it = flags.iter();
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--format" => format = Some(it.next().cloned().ok_or("--format needs a value")?),
            "--off" => on = false,
            _ => return Err(format!("unknown flag {flag}")),
        }
    }
    let mut p = load(path)?;
    let base = terrain_nodes::registry();
    let registry = registry_for(&base, &p);
    let (node, port) = split_port(target);
    let schema = schema_of(&p, &registry, &node)?;
    let port = match port {
        Some(k) => k,
        None => schema
            .outputs
            .first()
            .map(|o| o.key.clone())
            .ok_or_else(|| format!("{node} has no outputs"))?,
    };
    let ty = schema
        .output(&port)
        .map(|o| o.ty)
        .ok_or_else(|| format!("{node} has no output {port:?}; outputs: {}", keys(&schema.outputs)))?;
    // `--off` without a format stops every export of this output.
    if !on && format.is_none() {
        let formats = p.export_formats(&node, &port);
        if formats.is_empty() {
            return Err(format!("{node}.{port} is not exported"));
        }
        for f in &formats {
            p.set_export(&node, &port, f, false).map_err(|e| e.to_string())?;
        }
        save(&p, path)?;
        println!("no longer exporting {node}.{port} ({})", formats.join(", "));
        return Ok(());
    }
    // By type: 16-bit grey for heights and masks, 8-bit colour for colour
    // maps, CSV for point sets.
    let format = format.unwrap_or_else(|| {
        match ty {
            PortType::ColorMap => "png8",
            PortType::PointSet => "csv",
            _ => "png16",
        }
        .to_string()
    });
    use terrain_core::export::ExportFormat;
    let parsed = ExportFormat::parse(&format).ok_or_else(|| format!("unknown export format {format:?}"))?;
    if !parsed.supports(ty) {
        return Err(format!("{format} can't hold a {} output", ty.key()));
    }
    p.set_export(&node, &port, &format, on).map_err(|e| e.to_string())?;
    save(&p, path)?;
    println!("{} {node}.{port} ({format})", if on { "exporting" } else { "no longer exporting" });
    Ok(())
}

/// Store a preview of the terrain in the project (or remove it with `--off`):
/// what the editor shows while the project opens and in its project lists.
pub fn preview(path: &str, flags: &[String]) -> Result<(), String> {
    let mut p = crate::load(path)?;
    let (mut node, mut res, mut gpu, mut off) = (None, 1024u32, true, false);
    let mut it = flags.iter();
    while let Some(flag) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--node" => node = Some(value()?),
            "--res" => res = value()?.parse().map_err(|_| "--res must be a number".to_string())?,
            "--cpu" => gpu = false,
            "--off" => off = true,
            other => return Err(format!("unknown flag {other}")),
        }
    }
    if off {
        p.preview = None;
        save(&p, path)?;
        println!("removed the preview from {path}");
        return Ok(());
    }
    let base = terrain_nodes::registry();
    let reg = crate::registry_for(&base, &p);
    // The node the editor shows, as the editor saves it.
    let node = node
        .or_else(|| p.ui.get("viewed_node").and_then(|v| v.as_str()).map(String::from))
        .filter(|id| p.graph.node(id).is_some())
        .or_else(|| p.graph.nodes().last().map(|n| n.id.clone()))
        .ok_or("the project has no nodes")?;
    let (height_node, port) = p
        .graph
        .base_heightfield(&reg, &node)
        .ok_or_else(|| format!("{node} shows no terrain"))?;
    let spec = terrain_core::GridSpec::full_world(&p.world, res).map_err(|e| e.to_string())?;
    let device = if gpu {
        crate::open_gpu().inspect_err(|e| eprintln!("warning: {e}; evaluating on the CPU")).ok()
    } else {
        None
    };
    let opts = terrain_core::EvalOptions { gpu: device.as_ref(), ..Default::default() };
    let outputs = terrain_core::evaluate_node(&p.graph, &reg, &p.world, spec, &height_node, &opts)
        .map_err(|e| e.to_string())?;
    let value = outputs.get(&port).ok_or_else(|| format!("{height_node} has no output {port}"))?;
    let preview = terrain_core::ProjectPreview::new(&node, value.grid()).map_err(|e| e.to_string())?;
    let size = preview.png.len();
    p.preview = Some(preview);
    save(&p, path)?;
    println!("stored a preview of {node} in {path} ({} KB)", size.div_ceil(1024));
    Ok(())
}
