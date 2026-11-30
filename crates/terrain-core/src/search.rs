//! Node search: ranks node types against what someone typed, for the
//! editor's add-node menu and `openterrain nodes`.
//!
//! Every word of the query must match somewhere. A word scores by where and
//! how well it matches: in the label best, then the type id and keywords, then
//! the category, and least in the description. Whole words beat prefixes beat
//! substrings, and a near-miss in a name ("mountian", "erode") still matches.
//! Descriptions only match whole words or word starts, so "snow" finds Snow
//! first and nodes that merely mention snow after it.

/// The searchable text of one item.
pub struct Fields<'a> {
    pub label: &'a str,
    /// e.g. `simulate.snow`.
    pub id: &'a str,
    pub category: &'a str,
    pub keywords: &'a [String],
    pub description: &'a str,
}

/// Extra words a node is found by: the option names of its choice parameters
/// (Combine's "multiply", Noise's "voronoi"), without repeats.
pub fn keywords(schema: &crate::node::NodeSchema) -> Vec<String> {
    let mut words: Vec<String> = Vec::new();
    for p in &schema.params {
        if let crate::params::ParamKind::Enum { options } = &p.kind {
            for (key, _) in options {
                if !words.contains(key) {
                    words.push(key.clone());
                }
            }
        }
    }
    words
}

/// How well `query` matches, higher is better, or `None` if some word of the
/// query matches nothing. An empty query matches everything with score 0.
pub fn score(query: &str, f: &Fields) -> Option<u32> {
    let words: Vec<String> = split(query);
    if words.is_empty() {
        return Some(0);
    }
    // The id's parts ("simulate", "snow") are names too.
    let id_words: Vec<String> = split(f.id);
    let mut total = 0;
    for w in &words {
        let best = [
            name_score(w, f.label) * 4,
            name_score(w, f.id).max(id_words.iter().map(|p| name_score(w, p)).max().unwrap_or(0)) * 3,
            f.keywords.iter().map(|k| name_score(w, k)).max().unwrap_or(0) * 3,
            name_score(w, f.category) * 2,
            text_score(w, f.description),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        if best == 0 {
            return None;
        }
        total += best;
    }
    Some(total)
}

/// Order matching items for a menu grouped by category: categories by their
/// best match, items within one by score, ties in catalogue order. `items`
/// are `(category, score)` in catalogue order, `None` for no match. Returns
/// indices into `items`.
pub fn order_grouped(items: &[(&str, Option<u32>)]) -> Vec<usize> {
    let mut best: Vec<(&str, u32)> = Vec::new();
    for (cat, s) in items {
        let Some(s) = s else { continue };
        match best.iter_mut().find(|(c, _)| c == cat) {
            Some((_, b)) => *b = (*b).max(*s),
            None => best.push((cat, *s)),
        }
    }
    let rank = |cat: &str| {
        let b = best.iter().find(|(c, _)| *c == cat).map_or(0, |(_, b)| *b);
        // Higher best score first; equal ones keep first-seen order.
        (std::cmp::Reverse(b), best.iter().position(|(c, _)| *c == cat).unwrap_or(usize::MAX))
    };
    let mut idx: Vec<usize> = (0..items.len()).filter(|&i| items[i].1.is_some()).collect();
    idx.sort_by_key(|&i| (rank(items[i].0), std::cmp::Reverse(items[i].1.unwrap_or(0)), i));
    idx
}

fn split(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(String::from)
        .collect()
}

/// A query word against a short name (label, id, category, keyword).
fn name_score(w: &str, name: &str) -> u32 {
    let name = name.to_lowercase();
    if name.is_empty() {
        return 0;
    }
    if name == w {
        return 100;
    }
    let parts = split(&name);
    if parts.iter().any(|p| p == w) {
        return 90;
    }
    if name.starts_with(w) {
        return 80;
    }
    if parts.iter().any(|p| p.starts_with(w)) {
        return 70;
    }
    if w.len() >= 2 && name.contains(w) {
        return 50;
    }
    // A typo or a different ending: "mountian", "erode" for "erosion".
    if w.len() >= 4 {
        let near = parts.iter().any(|p| {
            let limit = if w.len() >= 7 { 2 } else { 1 };
            // A shared stem: "erode"/"erosion", "hydro"/"hydraulic".
            let stem = (w.len() - 2).clamp(3, 4);
            osa_distance(w, p) <= limit || (p.len() >= 4 && common_prefix(w, p) >= stem)
        });
        if near {
            return 35;
        }
    }
    // Short abbreviations, letters in order: "dw" for Domain Warp. Longer
    // words would match too much ("blur" in "blend colours").
    if (2..=3).contains(&w.len()) && subsequence(w, &name) {
        return 20;
    }
    0
}

/// A query word against prose: whole words and word starts only.
fn text_score(w: &str, text: &str) -> u32 {
    if w.len() < 3 {
        return 0;
    }
    let words = split(text);
    if words.iter().any(|t| t == w) {
        return 15;
    }
    if words.iter().any(|t| t.starts_with(w)) {
        return 10;
    }
    0
}

fn common_prefix(a: &str, b: &str) -> usize {
    a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count()
}

fn subsequence(w: &str, s: &str) -> bool {
    let mut it = s.chars();
    w.chars().all(|c| it.any(|x| x == c))
}

/// Edit distance counting a swap of neighbours as one edit.
fn osa_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut d = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, cell) in d[0].iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            d[i][j] = (d[i - 1][j] + 1).min(d[i][j - 1] + 1).min(d[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                d[i][j] = d[i][j].min(d[i - 2][j - 2] + 1);
            }
        }
    }
    d[a.len()][b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item<'a>(label: &'a str, id: &'a str, cat: &'a str, desc: &'a str) -> Fields<'a> {
        Fields { label, id, category: cat, keywords: &[], description: desc }
    }

    #[test]
    fn names_beat_descriptions() {
        let snow = item("Snow", "simulate.snow", "Simulate", "Snow settles above the snow line.");
        let fire = item("Fire Disturbance", "simulate.fire", "Simulate", "Damage after fire, flood or snow.");
        assert!(score("snow", &snow) > score("snow", &fire));
        assert!(score("snow", &fire).is_some());
    }

    #[test]
    fn typos_and_stems_match_names() {
        let m = item("Mountain", "terrain.mountain", "Terrain", "A single mountain.");
        assert!(score("mountian", &m).is_some());
        let e = item("Hydraulic Erosion", "simulate.hydraulic", "Simulate", "Rivers carve valleys.");
        assert!(score("erode", &e).is_some());
        assert!(score("hydro erosion", &e).is_some());
        let w = item("Domain Warp", "noise.domain_warp", "Noise", "Swirling shapes.");
        assert!(score("dw", &w).is_some());
    }

    #[test]
    fn every_word_must_match() {
        let m = item("Mountain", "terrain.mountain", "Terrain", "A single mountain.");
        assert!(score("mountain zebra", &m).is_none());
        assert!(score("terrain mountain", &m).is_some());
    }

    #[test]
    fn grouped_order_puts_best_category_first() {
        let items = [("Simulate", Some(15)), ("Noise", None), ("Data", Some(40)), ("Simulate", Some(400))];
        assert_eq!(order_grouped(&items), vec![3, 0, 2]);
    }
}
