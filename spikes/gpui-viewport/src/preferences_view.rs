//! Native settings dialog and its category navigation.

use std::collections::HashMap;

use gpui_kit::component::button::ButtonVariants as _;
use gpui_kit::component::switch::Switch;
use gpui_kit::component::{IconName, WindowExt as _};
use gpui_kit::*;

use crate::preferences::{
    EvaluationDevice, PickerWidth, PreferenceStore, Preferences, Resolution, SettingsPage, TerrainLook,
    ThemePreference, WireStyle,
};
use crate::mask_view::MaskRamp;
use crate::ui::{self, Palette};

actions!(openterrain, [OpenPreferences]);

impl SettingsPage {
    const ALL: [Self; 4] = [Self::Appearance, Self::Viewport, Self::Graph, Self::Evaluation];

    fn label(self) -> &'static str {
        match self {
            Self::Appearance => "Appearance",
            Self::Viewport => "Viewport",
            Self::Graph => "Node Graph",
            Self::Evaluation => "Evaluation",
        }
    }

    fn icon(self) -> IconName {
        match self {
            Self::Appearance => IconName::Palette,
            Self::Viewport => IconName::Eye,
            Self::Graph => IconName::Network,
            Self::Evaluation => IconName::Cpu,
        }
    }
}

pub fn open(view: Entity<PreferencesView>, window: &mut Window, cx: &mut App) {
    if window.has_active_dialog(cx) {
        return;
    }
    ui::open_modal(window, cx, move |dialog, _, _| {
        dialog
            .w(px(1040.0))
            .p_0()
            .overflow_hidden()
            .overlay_closable(true)
            .title(div().px_5().h(px(46.0)).flex().items_center().child("Settings"))
            .content({
                let view = view.clone();
                move |content, _, _| content.child(view.clone())
            })
    });
}

pub struct PreferencesView {
    store: Entity<PreferenceStore>,
    page: SettingsPage,
    scroll: HashMap<SettingsPage, ScrollHandle>,
}

impl PreferencesView {
    pub fn new(store: Entity<PreferenceStore>, cx: &mut Context<Self>) -> Self {
        let page = store.read(cx).values.settings_page;
        cx.observe(&store, |_, _, cx| cx.notify()).detach();
        Self { store, page, scroll: HashMap::new() }
    }

    fn toggle(
        &self,
        id: &'static str,
        label: &'static str,
        checked: bool,
        edit: impl Fn(&mut Preferences, bool) + Copy + 'static,
        p: Palette,
        cx: &Context<Self>,
    ) -> Switch {
        Switch::new(id).accessibility_label(label).color(rgb(p.accent)).checked(checked).on_change(
            cx.listener(move |this, checked: &bool, _, cx| {
                this.change(|preferences| edit(preferences, *checked), cx);
            }),
        )
    }

    fn change(&self, edit: impl FnOnce(&mut Preferences), cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            store.change(edit);
            cx.notify();
        });
    }

    fn choices<T: Copy + Eq + 'static>(
        &self,
        id: &'static str,
        options: impl IntoIterator<Item = (T, SharedString)>,
        selected: Option<T>,
        edit: impl Fn(&mut PreferenceStore, T) + Copy + 'static,
        p: Palette,
        cx: &Context<Self>,
    ) -> Div {
        ui::segmented(p).children(options.into_iter().enumerate().map(|(i, (value, label))| {
            let button =
                ui::button((id, i)).ghost().label(label).on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |store, cx| {
                        edit(store, value);
                        cx.notify();
                    });
                }));
            ui::choice(button, selected == Some(value))
        }))
    }

    fn appearance(&self, values: Preferences, p: Palette, cx: &Context<Self>) -> Div {
        let theme = self.choices(
            "theme",
            [
                (ThemePreference::System, "System".into()),
                (ThemePreference::Light, "Light".into()),
                (ThemePreference::Dark, "Dark".into()),
            ],
            Some(values.appearance.theme),
            |store, theme| {
                store.change(|preferences| preferences.appearance.theme = theme);
            },
            p,
            cx,
        );
        let shortcuts = Switch::new("show-shortcuts")
            .accessibility_label("Editor shortcut hints")
            .color(rgb(p.accent))
            .checked(values.appearance.shortcut_hints)
            .on_change(cx.listener(|this, checked: &bool, _, cx| {
                this.change(|preferences| preferences.appearance.shortcut_hints = *checked, cx);
            }));
        div().child(row("Theme", "Set the editor palette or follow macOS appearance.", theme, p)).child(row(
            "Editor shortcut hints",
            "Show viewport and graph controls in the project sidebar.",
            shortcuts,
            p,
        ))
    }

    fn viewport(&self, values: Preferences, p: Palette, cx: &Context<Self>) -> Div {
        let statistics = Switch::new("viewport-statistics")
            .accessibility_label("Viewport statistics")
            .color(rgb(p.accent))
            .checked(values.viewport.statistics)
            .on_change(cx.listener(|this, checked: &bool, _, cx| {
                this.change(|preferences| preferences.viewport.statistics = *checked, cx);
            }));
        let shadows = Switch::new("startup-shadows")
            .accessibility_label("Shadows on startup")
            .color(rgb(p.accent))
            .checked(values.viewport.startup_shadows)
            .on_change(cx.listener(|this, checked: &bool, _, cx| {
                this.change(|preferences| preferences.viewport.startup_shadows = *checked, cx);
            }));
        let look = self.choices(
            "terrain-look",
            [(TerrainLook::Clay, "Clay".into()), (TerrainLook::Natural, "Natural".into())],
            Some(values.viewport.terrain_look),
            |store, look| {
                store.change(|preferences| preferences.viewport.terrain_look = look);
            },
            p,
            cx,
        );
        let mask_ramp = self.choices(
            "mask-ramp",
            [(MaskRamp::Heat, "Heat".into()), (MaskRamp::Greyscale, "Greyscale".into())],
            Some(values.viewport.mask_ramp),
            |store, ramp| {
                store.change(|preferences| preferences.viewport.mask_ramp = ramp);
            },
            p,
            cx,
        );
        div()
            .child(row(
                "Terrain look",
                "Colouring of terrain without a colour map: neutral clay to judge the shape, or \
                 grass, rock and snow.",
                look,
                p,
            ))
            .child(row(
                "Mask colours",
                "Colours masks are draped in: Heat keeps values distinct from the terrain's \
                 shading; Greyscale runs black to white.",
                mask_ramp,
                p,
            ))
            .child(row(
                "Light masks",
                "Shade masks like a material. Off shows their colours flat, so they read as values.",
                self.toggle(
                    "mask-lit",
                    "Light masks",
                    values.viewport.mask_lit,
                    |preferences, checked| preferences.viewport.mask_lit = checked,
                    p,
                    cx,
                ),
                p,
            ))
            .child(row(
                "Cavity shading",
                "Darken hollows, gullies and the foot of ledges.",
                self.toggle(
                    "cavity-shading",
                    "Cavity shading",
                    values.viewport.cavity_shading,
                    |preferences, checked| preferences.viewport.cavity_shading = checked,
                    p,
                    cx,
                ),
                p,
            ))
            .child(row(
                "Follow node selection",
                "Preview the selected node whenever the viewport is unpinned.",
                self.toggle(
                    "follow-node-selection",
                    "Follow node selection",
                    values.viewport.follow_selection,
                    |preferences, checked| preferences.viewport.follow_selection = checked,
                    p,
                    cx,
                ),
                p,
            ))
            .child(row(
                "Viewport statistics",
                "Show render timings and evaluation status over the terrain.",
                statistics,
                p,
            ))
            .child(row(
                "Shadows on startup",
                "Set the initial state of the sidebar’s Shadows toggle.",
                shadows,
                p,
            ))
    }

    fn graph(&self, values: Preferences, p: Palette, cx: &Context<Self>) -> Div {
        let wire_style = self.choices(
            "wire-style",
            [
                (WireStyle::Curved, "Curved".into()),
                (WireStyle::AutoRoute, "Auto-route".into()),
                (WireStyle::RightAngle, "Right angle".into()),
            ],
            Some(values.graph.wire_style),
            |store, style| {
                store.change(|preferences| preferences.graph.wire_style = style);
            },
            p,
            cx,
        );
        let width = self.choices(
            "picker-width",
            [(PickerWidth::Compact, "Compact".into()), (PickerWidth::Wide, "Wide".into())],
            Some(values.graph.picker_width),
            |store, width| {
                store.change(|preferences| preferences.graph.picker_width = width);
            },
            p,
            cx,
        );
        div()
            .child(row(
                "Connection style",
                "Auto-route avoids nodes. Press R in the graph to cycle styles.",
                wire_style,
                p,
            ))
            .child(row("Add Node width", "Choose the width of the node picker.", width, p))
            .child(row(
                "Colour ports and wires by type",
                "Match each wire to its source port. Hover a socket to see its type and units.",
                self.toggle(
                    "tint-port-types",
                    "Colour ports and wires by type",
                    values.graph.tint_port_types,
                    |preferences, checked| preferences.graph.tint_port_types = checked,
                    p,
                    cx,
                ),
                p,
            ))
            .child(row(
                "Node descriptions",
                "Show descriptions under node names in the picker.",
                self.toggle(
                    "picker-descriptions",
                    "Node descriptions",
                    values.graph.picker_descriptions,
                    |preferences, checked| preferences.graph.picker_descriptions = checked,
                    p,
                    cx,
                ),
                p,
            ))
            .child(row(
                "Insert nodes on wires",
                "Drop a compatible node onto a wire to connect it on both sides.",
                self.toggle(
                    "insert-on-wire",
                    "Insert nodes on wires",
                    values.graph.insert_on_wire,
                    |preferences, checked| preferences.graph.insert_on_wire = checked,
                    p,
                    cx,
                ),
                p,
            ))
            .child(row(
                "Open Add Node from a port",
                "Drag from a port into empty graph space to find compatible nodes.",
                self.toggle(
                    "picker-on-port-drop",
                    "Open Add Node from a port",
                    values.graph.picker_on_port_drop,
                    |preferences, checked| preferences.graph.picker_on_port_drop = checked,
                    p,
                    cx,
                ),
                p,
            ))
    }

    fn evaluation(&self, store: &PreferenceStore, p: Palette, cx: &Context<Self>) -> Div {
        let active_resolution = store.resolution();
        let resolution = self.choices(
            "evaluation-resolution",
            Resolution::ALL.map(|resolution| (resolution, format!("{}²", resolution.side()).into())),
            Resolution::ALL.into_iter().find(|resolution| resolution.side() == active_resolution),
            PreferenceStore::set_resolution,
            p,
            cx,
        );
        let device = self.choices(
            "evaluation-device",
            [(EvaluationDevice::Cpu, "CPU".into()), (EvaluationDevice::Gpu, "GPU".into())],
            Some(store.device()),
            PreferenceStore::set_device,
            p,
            cx,
        );
        div()
            .child(row(
                "Resolution",
                "Set the size of the heightfield used for terrain evaluation.",
                resolution,
                p,
            ))
            .child(row("Compute device", "Choose where terrain nodes run.", device, p))
    }
}

impl Render for PreferencesView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = ui::palette(cx);
        let store = self.store.read(cx);
        let values = store.values;
        let error = store.error.clone();
        let size = window.viewport_size();
        let compact = size.width < px(740.0);
        let mut nav =
            div().flex().flex_shrink_0().gap_1().p_3().bg(rgb(p.canvas)).border_color(rgb(p.border));
        nav = if compact { nav.flex_wrap().border_b_1() } else { nav.flex_col().w(px(200.0)).border_r_1() };
        for (i, page) in SettingsPage::ALL.into_iter().enumerate() {
            let label = page.label();
            let mut item = ui::button(("settings-category", i)).ghost().h(px(34.0)).icon(page.icon());
            if compact {
                item = item.label(label);
            } else {
                item = item.w_full().accessibility_label(label).child(div().flex_1().child(label));
            }
            nav = nav.child(ui::choice(item, self.page == page).on_click(cx.listener(
                move |this, _, _, cx| {
                    this.page = page;
                    this.change(|values| values.settings_page = page, cx);
                    cx.notify();
                },
            )));
        }
        let controls = match self.page {
            SettingsPage::Appearance => self.appearance(values, p, cx),
            SettingsPage::Viewport => self.viewport(values, p, cx),
            SettingsPage::Graph => self.graph(values, p, cx),
            SettingsPage::Evaluation => self.evaluation(store, p, cx),
        };
        let body = div()
            .id(self.page.label())
            .flex_1()
            .min_w_0()
            .min_h_0()
            .overflow_y_scroll()
            .track_scroll(self.scroll.entry(self.page).or_default())
            .px_5()
            .py_4()
            .child(div().text_lg().font_weight(FontWeight::SEMIBOLD).pb_2().child(self.page.label()))
            .child(controls)
            .children(error.map(|message| div().pt_4().text_sm().text_color(rgb(p.error)).child(message)));
        let content = div()
            .flex()
            .h(px(620.0).min((size.height - px(112.0)).max(px(0.0))))
            .border_t_1()
            .border_color(rgb(p.border))
            .text_color(rgb(p.text))
            .child(nav)
            .child(body);
        if compact { content.flex_col() } else { content }
    }
}

fn row(label: &'static str, detail: &'static str, control: impl IntoElement, p: Palette) -> Div {
    div()
        .flex()
        .flex_wrap()
        .items_center()
        .gap_3()
        .py_4()
        .border_b_1()
        .border_color(rgb(p.border))
        .child(
            div()
                .flex_1()
                .min_w(px(150.0))
                .child(div().text_sm().font_weight(FontWeight::MEDIUM).child(label))
                .child(div().mt_1().text_xs().text_color(rgb(p.muted)).child(detail)),
        )
        .child(control)
}
