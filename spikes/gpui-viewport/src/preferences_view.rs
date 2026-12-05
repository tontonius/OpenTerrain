//! Native settings dialog and its category navigation.

use std::collections::HashMap;
use std::sync::Arc;
use terrain_core::EvalCache;

use gpui_kit::assets::IconName;
use gpui_kit::component::WindowExt as _;
use gpui_kit::component::button::ButtonVariants as _;
use gpui_kit::component::kbd::Kbd;
use gpui_kit::component::switch::Switch;
use gpui_kit::*;

use crate::preferences::{
    EvaluationDevice, PickerWidth, PreferenceStore, Preferences, Resolution, SettingsPage, TerrainLook,
    ThemePreference, WireStyle,
};
use crate::mask_view::MaskRamp;
use crate::ui::{self, Palette};

actions!(openterrain, [OpenPreferences]);

impl SettingsPage {
    const ALL: [Self; 6] =
        [Self::Appearance, Self::Viewport, Self::Graph, Self::Evaluation, Self::Cache, Self::KeyboardShortcuts];

    fn label(self) -> &'static str {
        match self {
            Self::Appearance => "Appearance",
            Self::Viewport => "Viewport",
            Self::Graph => "Node Graph",
            Self::Evaluation => "Evaluation",
            Self::Cache => "Cache",
            Self::KeyboardShortcuts => "Keyboard Shortcuts",
        }
    }

    fn icon(self) -> IconName {
        match self {
            Self::Appearance => IconName::Palette,
            Self::Viewport => IconName::Eye,
            Self::Graph => IconName::Network,
            Self::Evaluation => IconName::Cpu,
            Self::Cache => IconName::FolderOpen,
            Self::KeyboardShortcuts => IconName::Keyboard,
        }
    }
}

pub fn open(view: Entity<PreferencesView>, window: &mut Window, cx: &mut App) {
    if window.has_active_dialog(cx) {
        return;
    }
    view.update(cx, |_, cx| cx.notify());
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
    cache: Arc<EvalCache>,
    cache_error: Option<String>,
}

impl PreferencesView {
    pub fn new(store: Entity<PreferenceStore>, cache: Arc<EvalCache>, cache_error: Option<String>, cx: &mut Context<Self>) -> Self {
        let page = store.read(cx).values.settings_page;
        cx.observe(&store, |_, _, cx| cx.notify()).detach();
        Self { store, page, scroll: HashMap::new(), cache, cache_error }
    }

    fn change_cache(&mut self, edit: impl FnOnce(&mut crate::preferences::CachePreferences), cx: &mut Context<Self>) {
        let saved = self.store.update(cx, |store, cx| {
            let saved = store.change(|values| edit(&mut values.cache));
            cx.notify();
            saved
        });
        if saved {
            self.cache_error = crate::store::configure(&self.cache, self.store.read(cx).values.cache)
                .err().map(|error| format!("Could not configure cache: {error:#}"));
        }
        cx.notify();
    }

    fn cache_page(&self, values: Preferences, p: Palette, cx: &Context<Self>) -> Div {
        let stats = self.cache.stats();
        let disk_bytes = if values.cache.disk_enabled { stats.disk_bytes } else { crate::store::retained_bytes() };
        let memory = ui::segmented(p).children([1, 3, 6, 12].into_iter().map(|gb| {
            ui::choice(ui::button(("cache-memory", gb as usize)).ghost().label(format!("{gb} GB"))
                .on_click(cx.listener(move |this, _, _, cx| this.change_cache(|cache| cache.memory_gb = gb, cx))),
                values.cache.memory_gb == gb)
        }));
        let disk = ui::segmented(p).children([5, 20, 50, 100].into_iter().map(|gb| {
            ui::choice(ui::button(("cache-disk", gb as usize)).ghost().label(format!("{gb} GB"))
                .on_click(cx.listener(move |this, _, _, cx| this.change_cache(|cache| cache.disk_gb = gb, cx))),
                values.cache.disk_gb == gb)
        }));
        let enabled = Switch::new("cache-enabled").accessibility_label("Disk cache")
            .color(rgb(p.switch_on)).checked(values.cache.disk_enabled)
            .on_change(cx.listener(|this, checked: &bool, _, cx| this.change_cache(|cache| cache.disk_enabled = *checked, cx)));
        let clear = ui::button("clear-cache").label("Clear cache").on_click(cx.listener(|_this, _, window, cx| {
            let answer = window.prompt(PromptLevel::Warning, "Clear the cache?", Some("Cached results will be removed and terrain may need to be recomputed."), &["Clear cache", "Cancel"], cx);
            cx.spawn_in(window, async move |this, cx| {
                if matches!(answer.await, Ok(0)) {
                    let _ = this.update(cx, |this, cx| {
                        let disk_enabled = this.store.read(cx).values.cache.disk_enabled;
                        this.cache_error = crate::store::clear(&this.cache, disk_enabled).err().map(|error| format!("Could not clear cache: {error:#}"));
                        cx.notify();
                    });
                }
            }).detach();
        }));
        let path = crate::store::location();
        let location = path.as_ref().map(|path| path.display().to_string()).unwrap_or_else(|| "Unavailable".into());
        let reveal = ui::button("reveal-cache").ghost().label("Reveal in Finder").on_click(cx.listener(move |this, _, _, cx| {
            if let Some(path) = &path {
                match std::fs::create_dir_all(path) {
                    Ok(()) => cx.reveal_path(path),
                    Err(error) => { this.cache_error = Some(format!("Could not open cache location: {error}")); cx.notify(); }
                }
            }
        }));
        div()
            .child(row("Memory limit", "Maximum RAM used for cached results.", memory, p))
            .child(row("Disk cache", "Keep results on disk between sessions.", enabled, p))
            .child(row("Disk limit", "Older cached results are removed as needed.", disk, p))
            .child(row("Usage", format!("Memory: {} / {} GB · Disk: {} / {} GB", format_bytes(stats.bytes as u64), values.cache.memory_gb, format_bytes(disk_bytes), values.cache.disk_gb), clear, p))
            .child(row("Cache location", location, reveal, p))
            .children(self.cache_error.clone().map(|message| div().pt_4().text_sm().text_color(rgb(p.error)).child(message)))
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
        Switch::new(id).accessibility_label(label).color(rgb(p.switch_on)).checked(checked).on_change(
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
        // `appearance.shortcut_hints` stays in the file for compatibility;
        // the hints move to a hover help panel later.
        div().child(row("Theme", "Set the editor palette or follow macOS appearance.", theme, p))
    }

    fn viewport(&self, values: Preferences, p: Palette, cx: &Context<Self>) -> Div {
        let statistics = Switch::new("viewport-statistics")
            .accessibility_label("Viewport statistics")
            .color(rgb(p.switch_on))
            .checked(values.viewport.statistics)
            .on_change(cx.listener(|this, checked: &bool, _, cx| {
                this.change(|preferences| preferences.viewport.statistics = *checked, cx);
            }));
        let shadows = Switch::new("startup-shadows")
            .accessibility_label("Shadows on startup")
            .color(rgb(p.switch_on))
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
                "Darken hollows, gullies, valleys and the foot of ledges (cavity and sky occlusion).",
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
                "Water reflections",
                "Water mirrors the terrain around it, not just the sky. Turn off if the viewport \
                 is slow with a lot of water on screen.",
                self.toggle(
                    "water-reflections",
                    "Water reflections",
                    values.viewport.reflections,
                    |preferences, checked| preferences.viewport.reflections = checked,
                    p,
                    cx,
                ),
                p,
            ))
            .child(row(
                "Valley fog",
                "Fog settles in the low ground. Its density and height are in the viewport's \
                 shading options.",
                self.toggle(
                    "valley-fog",
                    "Valley fog",
                    values.viewport.valley_fog,
                    |preferences, checked| preferences.viewport.valley_fog = checked,
                    p,
                    cx,
                ),
                p,
            ))
            .child(row(
                "Light shafts",
                "Haze and fog in the terrain's shadow stay dark, so sunlight falls in shafts. \
                 The most costly effect: turn off first if the viewport is slow.",
                self.toggle(
                    "light-shafts",
                    "Light shafts",
                    values.viewport.light_shafts,
                    |preferences, checked| preferences.viewport.light_shafts = checked,
                    p,
                    cx,
                ),
                p,
            ))
            .child(row(
                "Auto exposure",
                "Set the exposure from the sun and sky light, so noon and dusk both read well. The Exposure slider then corrects it.",
                self.toggle(
                    "auto-exposure",
                    "Auto exposure",
                    values.viewport.auto_exposure,
                    |preferences, checked| preferences.viewport.auto_exposure = checked,
                    p,
                    cx,
                ),
                p,
            ))
            .child(row(
                "Bloom",
                "Soft glare around the sun, glints and other bright light, as a camera lens gives.",
                self.toggle(
                    "bloom",
                    "Bloom",
                    values.viewport.bloom,
                    |preferences, checked| preferences.viewport.bloom = checked,
                    p,
                    cx,
                ),
                p,
            ))
            .child(row(
                "Sun disc",
                "Draw the sun itself in the sky. Its glow stays: that comes from the air.",
                self.toggle(
                    "sun-disc",
                    "Sun disc",
                    values.viewport.sun_disc,
                    |preferences, checked| preferences.viewport.sun_disc = checked,
                    p,
                    cx,
                ),
                p,
            ))
            .child(row(
                "Filmic tonemapping",
                "Bright light rolls off smoothly to white, keeping the shading in sunlit snow (AgX). Off: the punchier ACES curve, which clips bright light.",
                self.toggle(
                    "filmic",
                    "Filmic tonemapping",
                    values.viewport.filmic,
                    |preferences, checked| preferences.viewport.filmic = checked,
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
                "Shake to disconnect",
                "Shake a node while dragging it to lift it out of its chain; its neighbours reconnect.",
                self.toggle(
                    "shake-to-disconnect",
                    "Shake to disconnect",
                    values.graph.shake_to_disconnect,
                    |preferences, checked| preferences.graph.shake_to_disconnect = checked,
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
            SettingsPage::Cache => self.cache_page(values, p, cx),
            SettingsPage::KeyboardShortcuts => keyboard_shortcuts(p),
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

fn keyboard_shortcuts(p: Palette) -> Div {
    let mut graph_commands = Vec::<(_, Vec<&str>)>::new();
    for shortcut in gpui_node_graph::default_shortcuts() {
        if let Some((_, keys)) = graph_commands.iter_mut().find(|(command, _)| *command == shortcut.command) {
            keys.push(shortcut.sequence);
        } else {
            graph_commands.push((shortcut.command, vec![shortcut.sequence]));
        }
    }

    div()
        .child(ui::section("General", p).mt_3())
        .child(shortcut_row("Open settings", [crate::SETTINGS_KEY], p))
        .child(ui::section("Node Graph", p).mt_5())
        .child(shortcut_row("Open Add Node", crate::ADD_NODE_KEYS, p))
        .children(graph_commands.into_iter().map(|(command, keys)| shortcut_row(command.label(), keys, p)))
        .child(ui::section("Add Node", p).mt_5())
        .child(shortcut_row("Move through results", ["up", "down"], p))
        .child(shortcut_row("Add highlighted node", ["enter"], p))
        .child(shortcut_row("Close picker", ["escape"], p))
        .child(shortcut_row("Select search text", ["cmd-a"], p))
        .child(shortcut_row("Delete to start of search text", ["cmd-backspace"], p))
        .child(shortcut_row("Move to start or end of search text", ["cmd-left", "cmd-right"], p))
        .child(shortcut_row("Copy, cut, and paste search text", ["cmd-c", "cmd-x", "cmd-v"], p))
        .child(shortcut_row("Undo and redo search edits", ["cmd-z", "cmd-shift-z"], p))
}

fn shortcut_row(label: &'static str, keys: impl IntoIterator<Item = &'static str>, p: Palette) -> Div {
    div()
        .flex()
        .flex_wrap()
        .items_center()
        .justify_between()
        .gap_2()
        .py_2()
        .border_b_1()
        .border_color(rgb(p.border))
        .child(div().text_sm().child(label))
        .child(div().flex().flex_wrap().gap_2().children(
            keys.into_iter().map(|key| Kbd::new(Keystroke::parse(key).expect("valid shortcut")).outline()),
        ))
}

fn format_bytes(bytes: u64) -> String {
    if bytes < (1 << 30) { format!("{:.1} MB", bytes as f64 / (1 << 20) as f64) }
    else { format!("{:.1} GB", bytes as f64 / (1_u64 << 30) as f64) }
}

fn row(label: &'static str, detail: impl Into<SharedString>, control: impl IntoElement, p: Palette) -> Div {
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
                .child(div().mt_1().text_xs().text_color(rgb(p.muted)).child(detail.into())),
        )
        .child(control)
}
