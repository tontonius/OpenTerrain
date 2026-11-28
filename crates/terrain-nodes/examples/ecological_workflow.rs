//! Generate the ecological example; optionally build all its marked outputs.
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let reg = terrain_nodes::registry();
    let p = terrain_nodes::workflow::ecological_valley(&reg).unwrap();
    let path = args
        .first()
        .map_or("assets/examples/ecological_valley.jlterrain", String::as_str);
    p.save(std::path::Path::new(path)).unwrap();
    if let Some(folder) = args.get(1) {
        let cache = terrain_core::EvalCache::default();
        let start = std::time::Instant::now();
        let files = terrain_core::export::build_marked(
            &p,
            &reg,
            513,
            &std::env::current_dir().unwrap().join(folder),
            &terrain_core::EvalOptions {
                cache: Some(&cache),
                ..Default::default()
            },
        )
        .unwrap();
        println!("{} files in {:.3}s", files.len(), start.elapsed().as_secs_f64());
    }
}
