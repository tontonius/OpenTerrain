//! The SatMap browser: the library grouped by category, each map shown as
//! a swatch strip of the colour summary the node currently uses, so maps
//! are picked by their colours rather than by name.

use std::rc::Rc;

use gpui_kit::*;
use terrain_nodes::satmap::{SatMap, library};

use crate::ui::{self, Palette};

/// Called with the key of the map clicked.
pub type OnPick = Rc<dyn Fn(String, &mut Window, &mut App)>;

fn colour([r, g, b]: [f32; 3]) -> Hsla {
    Rgba { r, g, b, a: 1.0 }.into()
}

/// The node's current view of the library: its Colours-by and Style keys.
#[derive(Clone, Copy)]
pub struct View<'a> {
    pub mode: &'a str,
    pub style: &'a str,
}

/// The colours shown for `map`, as the node would use them. Elevation and
/// slope shows the elevation ramp (its slope-independent version), and is
/// always smooth.
fn strip<'m>(map: &'m SatMap, view: View) -> &'m [[f32; 3]] {
    let sampled = view.style != "smooth" && view.mode != "slope";
    match (view.mode, sampled) {
        ("brightness", true) => &map.brightness_sampled,
        ("brightness", false) => &map.brightness,
        (_, true) => &map.ramp_sampled,
        (_, false) => &map.ramp,
    }
}

/// A strip of `colours`, at most `max` cells wide (every n-th colour), so
/// the 256-pixel sampled strips stay cheap in a list of 20.
fn swatch(colours: &[[f32; 3]], height: f32, max: usize) -> Div {
    let mut row = div().flex().flex_1().min_w_0().h(px(height)).rounded_sm().overflow_hidden();
    for &c in colours.iter().step_by(colours.len().div_ceil(max).max(1)) {
        row = row.child(div().flex_1().h_full().bg(colour(c)));
    }
    row
}

/// The browser element for the map `current`.
pub fn browser(current: &str, view: View, p: Palette, on_pick: OnPick) -> AnyElement {
    let lib = library();
    let mut categories: Vec<&str> = Vec::new();
    for m in &lib.maps {
        if !categories.contains(&m.category.as_str()) {
            categories.push(&m.category);
        }
    }
    let selected = lib.get(current);
    let mut list = div().flex().flex_col().gap_2();
    for (ci, cat) in categories.iter().enumerate() {
        let mut group = div().flex().flex_col().gap_0p5().child(ui::section(cat, p));
        for (mi, m) in lib.maps.iter().enumerate().filter(|(_, m)| m.category == *cat) {
            let is_current = m.key == current;
            let key = m.key.clone();
            let pick = on_pick.clone();
            group = group.child(
                div()
                    .id(("satmap", ci * 1000 + mi))
                    .flex()
                    .items_center()
                    .gap_2()
                    .px_1()
                    .py_0p5()
                    .rounded_md()
                    .border_1()
                    .border_color(if is_current { rgb(p.accent) } else { rgba(0) })
                    .hover(|s| s.bg(rgb(p.border)))
                    .cursor_pointer()
                    .on_click(move |_, window, cx| pick(key.clone(), window, cx))
                    .child(swatch(strip(m, view), 12.0, 96))
                    .child(
                        div()
                            .w(px(120.0))
                            .flex_shrink_0()
                            .text_xs()
                            .truncate()
                            .text_color(if is_current { rgb(p.accent) } else { rgb(p.muted) })
                            .child(m.name.clone()),
                    ),
            );
        }
        list = list.child(group);
    }
    let header = div().flex().justify_between().text_sm().child("SatMap").child(
        div()
            .text_xs()
            .text_color(rgb(p.muted))
            .child(selected.map_or("unknown map".to_string(), |m| m.name.clone())),
    );
    let mut col = div().flex().flex_col().gap_2().child(header);
    if let Some(m) = selected {
        col = col.child(swatch(strip(m, view), 22.0, 256)).child(
            div().text_xs().text_color(rgb(p.muted)).child(format!(
                "{:.0}–{:.0} m · {}",
                m.elevation_m[0], m.elevation_m[1], m.source
            )),
        );
    }
    col.child(list)
        .child(div().text_xs().text_color(rgb(p.muted)).child("Contains modified Copernicus Sentinel-2 and Copernicus DEM data."))
        .into_any_element()
}
