//! The agent-facing commands, end to end through the real binary: build a
//! project with `new`/`add`/`connect`/`set`/`export`, check it with
//! `validate`, measure it with `stats`, and catch the mistakes `validate`
//! exists for. Runs on the CPU at low resolution, so it needs no GPU.

use std::path::PathBuf;
use std::process::{Command, Output};

fn ot(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_openterrain"))
        .args(args)
        .output()
        .expect("run openterrain")
}

/// Run, require success, and return stdout trimmed.
fn ok(args: &[&str]) -> String {
    let out = ot(args);
    assert!(
        out.status.success(),
        "openterrain {args:?} failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("openterrain-agent-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join(name);
    let _ = std::fs::remove_file(&p);
    p
}

fn json(args: &[&str]) -> serde_json::Value {
    serde_json::from_str(&ok(args)).expect("valid JSON")
}

#[test]
fn build_validate_and_measure() {
    let path = scratch("built.jlterrain");
    let p = path.to_str().unwrap();
    ok(&["new", p, "--size", "4096", "--height", "2000", "--seed", "3"]);
    let m = ok(&["add", p, "terrain.mountain", "--set", "height_m=1200", "--set", "radius_m=1500"]);
    let n = ok(&["add", p, "noise.fbm", "--set", "height_m=200"]);
    let c = ok(&["add", p, "combine.combine", "--from", &m]);
    assert_eq!((m.as_str(), n.as_str(), c.as_str()), ("n_0001", "n_0002", "n_0003"));
    ok(&["connect", p, &n, &format!("{c}.b")]);
    let s = ok(&["add", p, "data.slope", "--from", &m]);
    ok(&["connect", p, &s, &format!("{c}.mask")]);
    // Naming a drivable parameter exposes it as a port and connects to it.
    let linked = ok(&["connect", p, &s, &format!("{n}.height_m")]);
    assert!(linked.ends_with(&format!("{n}.p:height_m")), "{linked}");
    ok(&["export", p, &c]);

    // Out of range values are clamped and say so; bad options are refused.
    let set = ok(&["set", p, &format!("{c}.ratio=3")]);
    assert!(set.contains("clamped"), "{set}");
    assert!(!ot(&["set", p, &format!("{c}.mode=screen")]).status.success());
    // Refused edits leave the file as it was.
    assert!(!ot(&["connect", p, &c, &m]).status.success(), "cycle accepted");

    let v = json(&["validate", p, "--json"]);
    assert_eq!(v["ok"], true, "{v:#}");

    // Shrinking the height range below the terrain shows up as out of range;
    // flat ground at the floor does not.
    ok(&["world", p, "--height", "300"]);
    let st = json(&["stats", p, "--res", "32", "--cpu", "--json"]);
    assert!(st["above_range"].as_f64().unwrap() > 0.0, "{st:#}");
    assert_eq!(st["below_range"], 0.0);
    ok(&["world", p, "--height", "2000"]);
    let info = ok(&["info", p]);
    assert!(info.contains(&format!("out -> {c}.a")), "{info}");

    let st = json(&["stats", p, "--res", "64", "--cpu", "--diff", &m, "--json"]);
    assert_eq!(st["node"], c.as_str());
    assert_eq!(st["type"], "heightfield");
    let h = &st["height_m"];
    assert!(h["max"].as_f64().unwrap() > 500.0, "{st:#}");
    let fractions: f64 = st["histogram"].as_array().unwrap().iter().map(|b| b["fraction"].as_f64().unwrap()).sum();
    assert!((fractions - 1.0).abs() < 0.01, "histogram sums to {fractions}");
    assert!(st["slope_deg"]["max"].as_f64().unwrap() > 0.0);
    assert!(st["diff"]["changed_fraction"].as_f64().unwrap() > 0.0);
}

#[test]
fn validate_reports_what_loading_hides() {
    let path = scratch("broken.jlterrain");
    let p = path.to_str().unwrap();
    ok(&["new", p]);
    let m = ok(&["add", p, "terrain.mountain"]);
    let b = ok(&["add", p, "adjust.blur", "--from", &m]);
    ok(&["export", p, &b]);

    let mut doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let nodes = doc["nodes"].as_array_mut().unwrap();
    nodes[0]["params"]["hieght_m"] = 5.into();
    nodes[0]["params"]["height_m"] = 99999.into();
    nodes[1]["type"] = "adjust.blurr".into();
    std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap()).unwrap();

    let out = ot(&["validate", p, "--json"]);
    assert!(!out.status.success());
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let has = |level: &str, needle: &str| {
        v["issues"].as_array().unwrap().iter().any(|i| {
            i["level"] == level && i["message"].as_str().unwrap().contains(needle)
        })
    };
    assert!(has("error", "no parameter \"hieght_m\""), "{v:#}");
    assert!(has("warning", "clamped to 20000"), "{v:#}");
    assert!(has("error", "did you mean: adjust.blur"), "{v:#}");
}

#[test]
fn nodes_lists_and_describes() {
    let all = json(&["nodes", "--json"]);
    let all = all.as_array().unwrap();
    assert!(all.len() > 50);
    assert!(all.iter().all(|s| !s["description"].as_str().unwrap_or("").is_empty()), "a node has no description");

    let one = json(&["nodes", "terrain.mountain", "--json"]);
    assert_eq!(one["type_id"], "terrain.mountain");
    assert!(one["params"].as_array().unwrap().iter().any(|p| p["key"] == "height_m"));

    let found = ok(&["nodes", "erosion"]);
    assert!(found.contains("simulate.multiscale"), "{found}");
    // Names rank above descriptions: Snow comes first, not the Disturbance
    // nodes that mention snow.
    let snow = ok(&["nodes", "snow"]);
    let first = snow.lines().nth(1).unwrap_or("");
    assert!(first.contains("simulate.snow"), "{snow}");
    // Choice option names are searchable: every node with a multiply mode
    // comes before a near-miss name like Multiscale.
    let multiply = ok(&["nodes", "multiply"]);
    let pos = |id: &str| multiply.find(id).unwrap_or(usize::MAX);
    assert!(pos("data.mask_combine") < pos("simulate.multiscale"), "{multiply}");
    let miss = ot(&["nodes", "terrain.mountian"]);
    assert!(String::from_utf8_lossy(&miss.stderr).contains("did you mean: terrain.mountain"));
}

/// Width, height, channels and pixels of an 8-bit PNG.
fn read_png(path: &std::path::Path) -> (u32, u32, usize, Vec<u8>) {
    let decoder = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path).unwrap()));
    let mut reader = decoder.read_info().unwrap();
    let mut buf = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
    buf.truncate(info.buffer_size());
    (info.width, info.height, info.color_type.samples(), buf)
}

#[test]
fn render_shows_each_output_type_as_itself() {
    let path = scratch("types.jlterrain");
    let p = path.to_str().unwrap();
    ok(&["new", p, "--size", "4096", "--height", "2000"]);
    let m = ok(&["add", p, "terrain.mountain", "--set", "height_m=1500", "--set", "radius_m=1500"]);
    let s = ok(&["add", p, "data.slope", "--from", &m, "--set", "min_deg=10"]);
    let c = ok(&["add", p, "colour.colourise", "--from", &s]);

    // A mask is written as its values: white on slopes, black on the flat
    // ground around the mountain. (It used to come out as a flat hillshade.)
    let mask = scratch("mask.png");
    ok(&["render", p, mask.to_str().unwrap(), "--node", &s, "--res", "64", "--cpu"]);
    let (w, h, ch, px) = read_png(&mask);
    assert_eq!((w, h, ch), (64, 64, 1));
    assert_eq!(px[0], 0, "corner should be flat ground");
    assert!(px.iter().any(|&v| v > 200), "no white slopes");

    // A colour map is written as colours, not a crash.
    let colour = scratch("colour.png");
    ok(&["render", p, colour.to_str().unwrap(), "--node", &c, "--res", "64", "--cpu"]);
    let (_, _, ch, _) = read_png(&colour);
    assert_eq!(ch, 4);

    // Exporting picks the format by type, and with a colour map exported
    // first, render and stats still default to the exported heightfield.
    let exported = ok(&["export", p, &c]);
    assert!(exported.contains("(png8)"), "{exported}");
    ok(&["export", p, &m]);
    let st = json(&["stats", p, "--res", "16", "--cpu", "--json"]);
    assert_eq!(st["node"], m.as_str(), "{st:#}");
    let off = ok(&["export", p, &c, "--off"]);
    assert!(off.contains("no longer exporting"), "{off}");

    // stats refuses a colour map before evaluating, and names the outputs on a bad port.
    let out = ot(&["stats", p, "--node", &c, "--cpu"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && err.contains("is a colour map") && !err.contains("evaluated"), "{err}");
    let out = ot(&["stats", p, "--node", &m, "--port", "nope", "--cpu"]);
    assert!(String::from_utf8_lossy(&out.stderr).contains("outputs: out (heightfield)"));

    // --help anywhere prints the usage, including what shot's options mean.
    let help = ok(&["shot", "--help"]);
    assert!(help.contains("--zoom magnifies"), "{help}");
}

#[test]
fn lakes_report_water_depth() {
    let path = scratch("lake.jlterrain");
    let p = path.to_str().unwrap();
    ok(&["new", p, "--size", "2048", "--height", "0,400"]);
    let c = ok(&[
        "add", p, "terrain.crater", "--set", "radius_m=400", "--set", "depth_m=60", "--set", "base_m=100",
    ]);
    let l = ok(&["add", p, "simulate.lakes", "--from", &c, "--set", "depth_range_m=30", "--set", "detail_m=16"]);
    let lakes = json(&["stats", p, "--node", &l, "--port", "lakes", "--res", "128", "--cpu", "--json"]);
    let depth = json(&["stats", p, "--node", &l, "--port", "depth", "--res", "128", "--cpu", "--json"]);
    assert_eq!(depth["type"], "mask");
    // Depth is 0 on dry ground, so it covers no more than the lake; the
    // crater is deeper than Depth range in the middle, so it reaches 1 there.
    let wet = lakes["coverage_over_0.5"].as_f64().unwrap();
    assert!(wet > 0.02, "{lakes:#}");
    assert!(depth["coverage_over_0.05"].as_f64().unwrap() <= wet + 0.01, "{depth:#}");
    assert!(depth["value"]["max"].as_f64().unwrap() > 0.99, "{depth:#}");
}
