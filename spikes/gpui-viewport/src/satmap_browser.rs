//! Swatch browser for the SatMap node.

use std::rc::Rc;

use gpui_kit::component::IconName;
use gpui_kit::component::button::ButtonVariants as _;
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenuItem};
use gpui_kit::component::popover::Popover;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::*;
use rand::seq::IteratorRandom as _;
use terrain_nodes::satmap::{SatMap, library};

use crate::ui::{self, Palette};

const SWATCH_COLUMNS: usize = 3;

/// Called with the key of the map clicked.
pub type OnPick = Rc<dyn Fn(String, &mut Window, &mut App)>;

fn colour([r, g, b]: [f32; 3]) -> Hsla {
    Rgba { r, g, b, a: 1.0 }.into()
}

/// The ramp used for the node's current Colours-by and Style settings.
#[derive(Clone, Copy)]
pub struct View {
    brightness: bool,
    sampled: bool,
}

impl View {
    pub fn new(mode: &str, style: &str) -> Self {
        Self {
            brightness: mode == "brightness",
            sampled: style != "smooth" && mode != "slope",
        }
    }

    /// For elevation and slope, show the smooth, slope-independent ramp.
    pub fn strip(self, map: &SatMap) -> &[[f32; 3]] {
        match (self.brightness, self.sampled) {
            (true, true) => &map.brightness_sampled,
            (true, false) => &map.brightness,
            (false, true) => &map.ramp_sampled,
            (false, false) => &map.ramp,
        }
    }
}

fn swatch(colours: &[[f32; 3]], height: f32) -> Div {
    let mut row = div()
        .flex()
        .w_full()
        .h(px(height))
        .flex_shrink_0()
        .rounded_sm()
        .overflow_hidden();
    for &color in colours.iter().step_by(colours.len().div_ceil(96).max(1)) {
        row = row.child(div().flex_1().h_full().bg(colour(color)));
    }
    row
}

#[derive(Default)]
struct BrowserState {
    category: Option<&'static str>,
    details: bool,
    scroll: ScrollHandle,
}

impl BrowserState {
    fn start(&mut self, current: Option<&'static SatMap>) {
        self.category = None;
        self.details = false;
        self.scroll = ScrollHandle::new();
        if let Some(current) = current
            && let Some(index) = maps(None).position(|map| map.key == current.key)
        {
            self.scroll.scroll_to_item(index / SWATCH_COLUMNS);
        }
    }
}

fn maps(category: Option<&str>) -> impl Iterator<Item = &'static SatMap> {
    library()
        .maps
        .iter()
        .filter(move |map| category.is_none_or(|category| map.category == category))
}

/// Pick from the whole library, avoiding the current palette when possible.
pub fn random_map(current: Option<&str>) -> Option<&'static SatMap> {
    let mut rng = rand::rng();
    maps(None)
        .filter(|map| Some(map.key.as_str()) != current)
        .choose(&mut rng)
        .or_else(|| maps(None).next())
}

pub fn browser(
    node_id: &str,
    current: &str,
    view: View,
    p: Palette,
    on_pick: OnPick,
    window: &mut Window,
    cx: &mut App,
) -> AnyElement {
    let state = window.use_keyed_state(
        SharedString::from(format!("satmap-state-{node_id}")),
        cx,
        |_, _| BrowserState::default(),
    );
    let selected = library().get(current);
    let name = selected.map_or("Unknown palette", |map| map.name.as_str());
    let trigger = ui::button("satmap-palette")
        .w_full()
        .ghost()
        .accessibility_label(format!("Palette: {name}"))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .text_left()
                .text_xs()
                .truncate()
                .child(name.to_owned()),
        )
        .icon(IconName::ChevronDown);

    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(ui::section("Palette", p))
        .child(
            div()
                .flex()
                .items_center()
                .gap_1()
                .child(
                    div().flex_1().min_w_0().child(
                        Popover::new(SharedString::from(format!("satmap-browser-{node_id}")))
                            .anchor(Anchor::TopRight)
                            .trigger_style(StyleRefinement::default().w_full())
                            .trigger(trigger)
                            .on_open_change({
                                let state = state.clone();
                                move |open, _, cx| {
                                    if *open {
                                        state.update(cx, |state, cx| {
                                            state.start(selected);
                                            cx.notify();
                                        });
                                    }
                                }
                            })
                            .content({
                                let on_pick = on_pick.clone();
                                move |_, window, cx| contents(&state, selected, view, p, &on_pick, window, cx)
                            }),
                    ),
                )
                .child(
                    ui::button("satmap-shuffle")
                        .ghost()
                        .label("Shuffle")
                        .accessibility_label("Choose a random palette")
                        .tooltip("Choose a random palette")
                        .on_click(move |_, window, cx| {
                            if let Some(map) = random_map(selected.map(|map| map.key.as_str())) {
                                on_pick(map.key.clone(), window, cx);
                            }
                        }),
                ),
        )
        .into_any_element()
}

fn contents(
    state: &Entity<BrowserState>,
    selected: Option<&SatMap>,
    view: View,
    p: Palette,
    on_pick: &OnPick,
    window: &Window,
    cx: &App,
) -> Div {
    let options = state.read(cx);
    let category = options.category;
    let mut categories = Vec::new();
    for map in maps(None) {
        let name = map.category.as_str();
        if !categories.contains(&name) {
            categories.push(name);
        }
    }
    let filter = ui::button("satmap-category")
        .ghost()
        .label(category.unwrap_or("All categories"))
        .icon(IconName::ChevronDown)
        .accessibility_label(format!(
            "Filter palettes: {}",
            category.unwrap_or("All categories")
        ))
        .dropdown_menu({
            let state = state.clone();
            move |mut menu, _, _| {
                for choice in std::iter::once(None).chain(categories.iter().copied().map(Some)) {
                    let state = state.clone();
                    menu = menu.item(
                        PopupMenuItem::new(choice.unwrap_or("All categories"))
                            .checked(choice == category)
                            .on_click(move |_, _, cx| {
                                state.update(cx, |state, cx| {
                                    state.category = choice;
                                    state.scroll.set_offset(gpui_kit::point(px(0.0), px(0.0)));
                                    cx.notify();
                                });
                            }),
                    );
                }
                menu
            }
        });
    let visible_maps: Vec<_> = maps(category).collect();

    div()
        .flex()
        .flex_col()
        .w(px(332.0))
        .max_h((window.viewport_size().height - px(40.0)).min(px(475.0)))
        .gap_2()
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(ui::section("SatMap palettes", p))
                .child(filter),
        )
        .child(
            div()
                .id("satmap-swatches")
                .flex()
                .flex_col()
                .flex_1()
                .min_h_0()
                .gap_1()
                .pr_2()
                .overflow_y_scroll()
                .track_scroll(&options.scroll)
                .children(visible_maps.chunks(SWATCH_COLUMNS).map(|row| {
                    div()
                        .grid()
                        .grid_cols(SWATCH_COLUMNS as u16)
                        .gap_1()
                        .flex_shrink_0()
                        .children(row.iter().map(|&map| {
                            let current = selected.is_some_and(|selected| selected.key == map.key);
                            palette_tile(map, current, view, p, on_pick.clone())
                        }))
                }))
                .vertical_scrollbar(&options.scroll),
        )
        .children(selected.map(|map| {
            let state = state.clone();
            div()
                .flex()
                .flex_col()
                .gap_1()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_1()
                        .child(
                            div()
                                .min_w_0()
                                .flex_1()
                                .text_xs()
                                .font_weight(FontWeight::MEDIUM)
                                .child(map.name.clone()),
                        )
                        .child(
                            ui::button("satmap-source-details")
                                .ghost()
                                .label("Source details")
                                .icon(if options.details {
                                    IconName::ChevronDown
                                } else {
                                    IconName::ChevronRight
                                })
                                .aria_expanded(options.details)
                                .on_click(move |_, _, cx| {
                                    state.update(cx, |state, cx| {
                                        state.details = !state.details;
                                        cx.notify();
                                    });
                                }),
                        ),
                )
                .children(options.details.then(|| {
                    div()
                        .text_xs()
                        .text_color(rgb(p.muted))
                        .whitespace_normal()
                        .child(format!(
                            "{} · {:.0}–{:.0} m · {}",
                            map.category, map.elevation_m[0], map.elevation_m[1], map.source
                        ))
                        .child(div().mt_1().child(library().attribution.clone()))
                }))
        }))
}

fn palette_tile(
    map: &'static SatMap,
    current: bool,
    view: View,
    p: Palette,
    on_pick: OnPick,
) -> impl IntoElement {
    let button = ui::button(SharedString::from(format!("satmap-option-{}", map.key)))
        .ghost()
        .w_full()
        .h(px(36.0))
        .min_w_0()
        .p_0p5()
        .border_1()
        .border_color(if current {
            rgb(p.accent)
        } else {
            rgb(p.popup_border)
        })
        .accessibility_label(map.name.clone())
        .tooltip(map.name.clone())
        .child(
            div()
                .relative()
                .w_full()
                .min_w_0()
                .child(swatch(view.strip(map), 28.0))
                .children(current.then(|| {
                    div()
                        .absolute()
                        .top_1()
                        .right_1()
                        .flex()
                        .items_center()
                        .justify_center()
                        .size(px(16.0))
                        .rounded_sm()
                        .bg(rgb(p.popup))
                        .child(
                            gpui_kit::component::Icon::new(IconName::Check)
                                .size(px(12.0))
                                .text_color(rgb(p.text)),
                        )
                })),
        );
    ui::choice(button, current).on_click(move |_, window, cx| {
        if !current {
            on_pick(map.key.clone(), window, cx);
        }
    })
}
