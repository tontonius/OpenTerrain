//! Shared appearance for the native editor controls.

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::dialog::{Dialog, DialogEntrance};
use gpui_kit::component::{ActiveTheme as _, Selectable, Sizable, Theme, ThemeMode, WindowExt as _};
use gpui_kit::*;
use gpui_node_graph::NodeGraphTheme;
use gpui_node_graph::style::Color;

use crate::preferences::ThemePreference;

#[derive(Clone, Copy)]
pub struct Palette {
    pub panel: u32,
    pub canvas: u32,
    pub workspace: u32,
    pub border: u32,
    pub popup: u32,
    pub popup_border: u32,
    pub text: u32,
    pub muted: u32,
    pub accent: u32,
    pub switch_on: u32,
    pub error: u32,
    pub scrub_track: u32,
    pub scrub_track_pressed: u32,
    pub scrub_fill: u32,
    pub scrub_value: u32,
    popup_hover: u32,
    control: u32,
    pub hover: u32,
    pub selected: u32,
    selected_text: u32,
    primary_text: u32,
    primary_hover: u32,
    primary_active: u32,
}

// Keep the panel, graph and editing surfaces on nearby neutral levels.
const DARK: Palette = Palette {
    panel: 0x2d2d2d,
    canvas: 0x242424,
    workspace: 0x191919,
    border: 0x414141,
    popup: 0x363636,
    popup_border: 0x515151,
    text: 0xe9e9e9,
    muted: 0xb1b1b1,
    accent: 0xd0d0d0,
    switch_on: 0x287bdc,
    error: 0xff9992,
    scrub_track: 0x494949,
    scrub_track_pressed: 0x3f3f3f,
    scrub_fill: 0x3e5e87,
    scrub_value: 0xdadada,
    popup_hover: 0x484848,
    control: 0x353535,
    hover: 0x3c3c3c,
    selected: 0x4a4a4a,
    selected_text: 0xe9e9e9,
    primary_text: 0x252525,
    primary_hover: 0xe1e1e1,
    primary_active: 0xbdbdbd,
};

const LIGHT: Palette = Palette {
    panel: 0xfafafa,
    canvas: 0xf0f0f0,
    workspace: 0xe7e7e7,
    border: 0xe0e0e0,
    popup: 0xffffff,
    popup_border: 0xe0e0e0,
    text: 0x171717,
    muted: 0x626262,
    accent: 0x262626,
    switch_on: 0x262626,
    error: 0x9f332e,
    scrub_track: 0xe5e5e5,
    scrub_track_pressed: 0xcdcdcd,
    scrub_fill: 0xa8c6f2,
    scrub_value: 0x353535,
    popup_hover: 0xebebeb,
    control: 0xf5f5f5,
    hover: 0xebebeb,
    selected: 0xe5e5e5,
    selected_text: 0x171717,
    primary_text: 0xfafafa,
    primary_hover: 0x373737,
    primary_active: 0x161616,
};

pub fn palette(cx: &App) -> Palette {
    if cx.theme().is_dark() { DARK } else { LIGHT }
}

fn appearance_mode(appearance: ThemePreference, window: &Window) -> ThemeMode {
    match appearance {
        ThemePreference::System => ThemeMode::from(window.appearance()),
        ThemePreference::Light => ThemeMode::Light,
        ThemePreference::Dark => ThemeMode::Dark,
    }
}

pub fn set_native_appearance(appearance: ThemePreference, cx: &App) {
    let appearance = match appearance {
        ThemePreference::System => None,
        ThemePreference::Light => Some(WindowAppearance::Light),
        ThemePreference::Dark => Some(WindowAppearance::Dark),
    };
    cx.set_window_appearance(appearance);
}

pub fn sync_appearance(appearance: ThemePreference, window: &Window, cx: &mut App) {
    if cx.theme().mode != appearance_mode(appearance, window) {
        apply_appearance(appearance, window, cx);
    }
}

pub fn apply_appearance(appearance: ThemePreference, window: &Window, cx: &mut App) {
    let mode = appearance_mode(appearance, window);
    if cx.theme().mode != mode {
        Theme::change(mode, None, cx);
    }
    let p = palette(cx);
    Theme::update(cx, |theme| {
        theme.radius = px(6.0);
        let colors = &mut theme.colors;
        colors.background = rgb(p.panel).into();
        colors.foreground = rgb(p.text).into();
        colors.popover = rgb(p.popup).into();
        colors.popover_foreground = rgb(p.text).into();
        colors.accent = rgb(p.popup_hover).into();
        colors.accent_foreground = rgb(p.text).into();
        colors.muted_foreground = rgb(p.muted).into();
        colors.border = rgb(p.border).into();
        colors.tab_bar = rgb(p.panel).into();
        colors.tab_active = rgb(p.selected).into();
        colors.tab_active_foreground = rgb(p.text).into();
        colors.tab_foreground = rgb(p.muted).into();
        colors.input = rgb(p.border).into();
        colors.ring = rgb(p.accent).into();
        colors.button = rgb(p.control).into();
        colors.button_foreground = rgb(p.text).into();
        colors.button_hover = rgb(p.hover).into();
        colors.button_active = rgb(p.selected).into();
        colors.button_primary = rgb(p.accent).into();
        colors.button_primary_foreground = rgb(p.primary_text).into();
        colors.button_primary_hover = rgb(p.primary_hover).into();
        colors.button_primary_active = rgb(p.primary_active).into();
        colors.secondary_foreground = rgb(p.muted).into();
        colors.secondary_hover = rgb(p.hover).into();
        colors.secondary_active = rgb(p.selected).into();
        if mode.is_dark() {
            colors.switch = rgb(0x484848).into();
            colors.switch_thumb = rgb(0xffffff).into();
        }
        colors.button_secondary_foreground = rgb(p.selected_text).into();
        colors.button_secondary_active = rgb(p.selected).into();
    });

    let mut graph = if mode.is_dark() { NodeGraphTheme::dark() } else { NodeGraphTheme::light() };
    graph.editor.background = Color::rgb(p.canvas);
    graph.node.background = Color::rgb(p.control);
    graph.node.border.color = Color::rgb(p.border);
    graph.node.header_background = Color::rgb(p.hover);
    graph.node.header_border_bottom.color = Color::rgb(p.border);
    graph.node.header_color = Color::rgb(p.text);
    graph.anchor.label_color = Color::rgb(p.muted);
    graph.anchor.dot_size = 10.0;
    graph.anchor.label_compatible_color = Color::rgb(p.text);
    graph.node.outline_selected.color = Color::rgb(p.accent);
    for shadow in &mut graph.node.shadow_selected {
        shadow.color.rgb = p.accent;
    }
    graph.connection.stroke_selected = Color::rgb(p.accent);
    graph.menu.background = Color::rgb(p.popup);
    graph.menu.input_background = Color::rgb(p.control);
    graph.menu.input_border.color = Color::rgb(p.popup_border);
    graph.menu.item_color = Color::rgb(p.text);
    graph.menu.border.color = Color::rgb(p.popup_border);
    graph.menu.divider.color = Color::rgb(p.popup_border);
    graph.menu.hover_background = Color::rgb(p.popup_hover);
    gpui_node_graph::set_node_graph_theme(cx, graph);
}

pub fn open_modal(
    window: &mut Window,
    cx: &mut App,
    build: impl Fn(Dialog, &mut Window, &mut App) -> Dialog + 'static,
) {
    window.open_dialog(cx, move |dialog, window, cx| {
        let p = palette(cx);
        build(
            dialog.centered().entrance(DialogEntrance::None).bg(rgb(p.popup)).border_color(rgb(p.popup_border)),
            window,
            cx,
        )
    });
}

pub fn button(id: impl Into<ElementId>) -> Button {
    Button::new(id).small()
}

pub fn choice(button: Button, selected: bool) -> Button {
    if selected { button.secondary().selected(true) } else { button }
}

pub fn segmented(p: Palette) -> Div {
    div()
        .flex()
        .items_center()
        .gap_0p5()
        .p_0p5()
        .rounded(px(8.0))
        .border_1()
        .border_color(rgb(p.border))
        .bg(rgb(p.canvas))
}

pub fn section(title: &str, p: Palette) -> Div {
    div().text_xs().font_weight(FontWeight::SEMIBOLD).text_color(rgb(p.muted)).child(title.to_string())
}

pub fn divider(p: Palette) -> Div {
    div().w_full().h(px(1.0)).flex_shrink_0().bg(rgb(p.border))
}
