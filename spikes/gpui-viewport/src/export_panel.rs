//! The Export panel: what the project exports and where.
//!
//! At the top, the terrain (the node whose heightfield is the finished
//! terrain), the build size and the folder. Below, one row per export:
//! `[source ▾] [format ▾] [⋯] [−]`, where ⋯ opens the row's file name and
//! details. Then a preview of the files and the engines' import values, and
//! the Export button (⌘E). The editor owns the rows (the project's
//! `exports`); this panel only shows them and sends edits.

use std::rc::Rc;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::dock::{BasePanel, Panel, PanelEvent};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenu, PopupMenuItem};
use gpui_kit::component::popover::Popover;
use gpui_kit::component::{Disableable as _, Icon, Sizable as _};
use gpui_kit::*;
use terrain_core::export::{ExportFormat, ExportPreset};
use terrain_core::node::PortType;

use crate::Editor;
use crate::export::{Choice, ExportStatus, SIZES, format_label, short_path};
use crate::ui::{self, Palette};

/// What a pick in an output menu does: (editor, node, port).
type OnOutput = Rc<dyn Fn(&mut Editor, &str, &str, &mut Context<Editor>)>;

pub struct ExportPanel {
    editor: WeakEntity<Editor>,
    focus: FocusHandle,
    _observe: Subscription,
    /// The file-name field of the row whose ⋯ popover is open.
    name_input: Option<(usize, Entity<InputState>)>,
    preview_open: bool,
}

impl ExportPanel {
    pub fn new(editor: &Entity<Editor>, cx: &mut Context<Self>) -> Self {
        Self {
            editor: editor.downgrade(),
            focus: cx.focus_handle(),
            _observe: cx.observe(editor, |_, _, cx| cx.notify()),
            name_input: None,
            preview_open: true,
        }
    }

    /// The ⋯ popover of row `index` opened: make its file-name field.
    fn open_row(&mut self, index: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(editor) = self.editor.upgrade() else { return };
        let (name, placeholder) = {
            let e = editor.read(cx);
            let Some(spec) = e.project.exports.get(index) else { return };
            (spec.name.clone().unwrap_or_default(), e.automatic_name(spec))
        };
        let input = cx.new(|cx| InputState::new(window, cx).default_value(name).placeholder(placeholder));
        let weak = self.editor.clone();
        cx.subscribe(&input, move |_, input, event: &InputEvent, cx| {
            if matches!(event, InputEvent::Change) {
                let value = input.read(cx).value().trim().to_string();
                let _ = weak.update(cx, |e, cx| {
                    e.edit_export(index, "name", |spec| spec.name = (!value.is_empty()).then_some(value), cx);
                });
            }
        })
        .detach();
        self.name_input = Some((index, input));
        cx.notify();
    }
}

impl EventEmitter<PanelEvent> for ExportPanel {}

impl Focusable for ExportPanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for ExportPanel {
    fn panel_name(&self) -> &'static str {
        "Export"
    }

    fn closable(&self, _: &App) -> bool {
        true
    }
}

impl Panel for ExportPanel {
    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().text_xs().child("Export")
    }

    fn inner_padding(&self, _: &App) -> bool {
        false
    }
}

/// Run `f` on the editor from a click handler.
fn on_editor(
    editor: &WeakEntity<Editor>,
    f: impl Fn(&mut Editor, &mut Window, &mut Context<Editor>) + 'static,
) -> impl Fn(&ClickEvent, &mut Window, &mut App) + 'static {
    let editor = editor.clone();
    move |_, window, cx| {
        let _ = editor.update(cx, |e, cx| f(e, window, cx));
    }
}

/// A label in the panel's left column.
fn field_label(text: &str, p: Palette) -> Div {
    div().w(px(56.0)).flex_shrink_0().text_xs().text_color(rgb(p.muted)).child(text.to_string())
}

/// A dropdown button that fills its slot, its text cut short when narrow.
fn select(id: impl Into<ElementId>, text: String) -> Button {
    ui::button(id)
        .outline()
        .w_full()
        .child(div().flex_1().min_w_0().text_left().text_xs().truncate().child(text))
        .child(Icon::new(IconName::ChevronDown).size_3().flex_shrink_0())
}

/// Every node output, by node, for a source or "add" menu. The terrain's
/// heightfield and the selected node's outputs come first.
fn output_menu(
    mut menu: PopupMenu,
    editor: &Entity<Editor>,
    on_pick: OnOutput,
    window: &mut Window,
    cx: &mut Context<PopupMenu>,
) -> PopupMenu {
    let item = |label: String, node: String, port: String| {
        let (editor, on_pick) = (editor.downgrade(), on_pick.clone());
        PopupMenuItem::new(label).on_click(move |_, _, cx| {
            let _ = editor.update(cx, |e, cx| on_pick(e, &node, &port, cx));
        })
    };
    let (terrain, selected, nodes) = {
        let e = editor.read(cx);
        let terrain = e
            .terrain_node()
            .and_then(|id| Some((e.project.heightfield_output(&e.registry, &id)?, e.node_title(&id), id)));
        let selected = e.selected.clone().map(|id| (e.node_title(&id), e.outputs_of(&id), id));
        let mut nodes: Vec<(String, String, Vec<(String, String, PortType)>)> = e
            .project
            .graph
            .nodes()
            .map(|n| (format!("{} ({})", e.node_title(&n.id), n.id), n.id.clone(), e.outputs_of(&n.id)))
            .filter(|(_, _, outputs)| !outputs.is_empty())
            .collect();
        nodes.sort_by_cached_key(|(label, ..)| label.to_lowercase());
        (terrain, selected, nodes)
    };
    if let Some((port, title, id)) = terrain {
        menu = menu.item(item(format!("Terrain height · {title}"), id, port));
    }
    if let Some((title, outputs, id)) = selected {
        for (port, label, _) in outputs {
            menu = menu.item(item(format!("Selected · {title} · {label}"), id.clone(), port));
        }
    }
    if !menu.is_empty() {
        menu = menu.separator();
    }
    let editor = editor.downgrade();
    menu.submenu("All outputs", window, cx, move |mut sub, window, cx| {
        sub = sub.scrollable(true).max_h(px(420.0));
        for (label, id, outputs) in &nodes {
            if let [(port, ..)] = outputs.as_slice() {
                let (editor, on_pick, id, port) = (editor.clone(), on_pick.clone(), id.clone(), port.clone());
                sub = sub.item(PopupMenuItem::new(label.clone()).on_click(move |_, _, cx| {
                    let _ = editor.update(cx, |e, cx| on_pick(e, &id, &port, cx));
                }));
                continue;
            }
            let (editor, on_pick, id, outputs) = (editor.clone(), on_pick.clone(), id.clone(), outputs.clone());
            sub = sub.submenu(label.clone(), window, cx, move |mut ports, _, _| {
                for (port, port_label, _) in &outputs {
                    let (editor, on_pick, id, port) = (editor.clone(), on_pick.clone(), id.clone(), port.clone());
                    ports = ports.item(PopupMenuItem::new(port_label.clone()).on_click(move |_, _, cx| {
                        let _ = editor.update(cx, |e, cx| on_pick(e, &id, &port, cx));
                    }));
                }
                ports
            });
        }
        sub
    })
}

impl Render for ExportPanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = ui::palette(cx);
        let Some(editor) = self.editor.upgrade() else { return div().into_any_element() };
        let weak = self.editor.clone();
        let e = editor.read(cx);

        let mut body = div()
            .id("export-panel")
            .size_full()
            .flex()
            .flex_col()
            .gap_3()
            .px_3()
            .py_3()
            .overflow_y_scroll()
            .text_color(rgb(p.text));

        // ---- terrain, size, folder ------------------------------------
        let terrain = e.terrain_node();
        let marked = e.project.terrain.is_some();
        let terrain_text = terrain.as_ref().map_or_else(|| "No heightfield yet".into(), |id| e.node_label(id));
        let terrain_menu = {
            let editor = editor.clone();
            select("export-terrain", terrain_text).dropdown_menu(move |mut menu, _, cx| {
                let (nodes, marked) = {
                    let e = editor.read(cx);
                    let mut nodes: Vec<(String, String)> =
                        e.heightfield_nodes().into_iter().map(|id| (e.node_label(&id), id)).collect();
                    nodes.sort_by_cached_key(|(label, _)| label.to_lowercase());
                    (nodes, e.project.terrain.clone())
                };
                let weak = editor.downgrade();
                menu = menu.item(PopupMenuItem::new("Automatic (end of the chain)").checked(marked.is_none()).on_click(
                    move |_, _, cx| {
                        let _ = weak.update(cx, |e, cx| e.set_terrain(None, cx));
                    },
                ));
                menu = menu.separator().scrollable(true).max_h(px(420.0));
                for (label, id) in nodes {
                    let weak = editor.downgrade();
                    let checked = marked.as_deref() == Some(id.as_str());
                    menu = menu.item(PopupMenuItem::new(label).checked(checked).on_click(move |_, _, cx| {
                        let _ = weak.update(cx, |e, cx| e.set_terrain(Some(&id), cx));
                    }));
                }
                menu
            })
        };
        let res = e.project.build.resolution;
        let size_menu = {
            let weak = weak.clone();
            select("export-size", format!("{res} × {res}")).dropdown_menu(move |mut menu, _, _| {
                for (group, sizes) in SIZES {
                    menu = menu.label(*group);
                    for &size in *sizes {
                        let weak = weak.clone();
                        menu = menu.item(PopupMenuItem::new(format!("{size} × {size}")).checked(size == res).on_click(
                            move |_, _, cx| {
                                let _ = weak.update(cx, |e, cx| e.set_build_resolution(size, cx));
                            },
                        ));
                    }
                }
                menu
            })
        };
        let folder_text = match e.export_folder() {
            Some(folder) => short_path(&folder),
            None => format!("{} (save the project first)", e.project.build.folder),
        };
        let folder_button = ui::button("export-folder")
            .outline()
            .w_full()
            .child(div().flex_1().min_w_0().text_left().text_xs().truncate().child(folder_text))
            .icon(IconName::FolderOpen)
            .tooltip("Choose the folder exports are written to")
            .on_click(on_editor(&weak, |e, window, cx| e.choose_export_folder(false, window, cx)));
        let row = |label: &str, control: AnyElement| {
            div().flex().items_center().gap_2().child(field_label(label, p)).child(div().flex_1().min_w_0().child(control))
        };
        body = body
            .child(row("Terrain", terrain_menu.into_any_element()))
            .children((!marked && terrain.is_some()).then(|| {
                div()
                    .pl(px(64.0))
                    .text_xs()
                    .text_color(rgb(p.muted))
                    .child("Picked automatically: the end of the main chain. Choose one to pin it.")
            }))
            .child(row("Size", size_menu.into_any_element()))
            .child(row("Folder", folder_button.into_any_element()))
            .child(ui::divider(p));

        // ---- rows -------------------------------------------------------
        let rows: Vec<_> = e.project.exports.iter().cloned().enumerate().collect();
        let mut list = div().flex().flex_col().gap_1p5();
        if rows.is_empty() {
            list = list.child(
                div()
                    .text_xs()
                    .text_color(rgb(p.muted))
                    .child("Nothing is exported yet. Add the terrain height with +, or right-click a node in the graph."),
            );
        }
        for (i, spec) in &rows {
            let i = *i;
            let ty = e.output_type(&spec.node, &spec.port);
            let source = {
                let editor = editor.clone();
                select(("export-source", i), e.output_label(&spec.node, &spec.port)).dropdown_menu(
                    move |menu, window, cx| {
                        let on_pick: OnOutput = Rc::new(move |e, node, port, cx| e.set_export_source(i, node, port, cx));
                        output_menu(menu, &editor, on_pick, window, cx)
                    },
                )
            };
            let choice = Choice::of(spec);
            let format = {
                let weak = weak.clone();
                let groups = ty.map(Choice::menu).unwrap_or_default();
                select(("export-format", i), choice.map_or_else(|| spec.format.clone(), |c| c.label().into()))
                    .dropdown_menu(move |mut menu, _, _| {
                        for (n, (group, choices)) in groups.iter().enumerate() {
                            if n > 0 {
                                menu = menu.separator();
                            }
                            menu = menu.label(*group);
                            for &c in choices {
                                let weak = weak.clone();
                                menu = menu.item(PopupMenuItem::new(c.label()).checked(Some(c) == choice).on_click(
                                    move |_, _, cx| {
                                        let _ = weak.update(cx, |e, cx| e.set_export_choice(i, c, cx));
                                    },
                                ));
                            }
                        }
                        menu
                    })
            };
            let more = {
                let panel = cx.entity().downgrade();
                let content_panel = panel.clone();
                let editor = editor.downgrade();
                Popover::new(("export-more", i))
                    .anchor(Anchor::TopRight)
                    .trigger(ui::button(("export-more-button", i)).ghost().icon(IconName::Ellipsis).tooltip("File name and details"))
                    .on_open_change(move |open, window, cx| {
                        if *open {
                            let _ = panel.update(cx, |panel, cx| panel.open_row(i, window, cx));
                        }
                    })
                    .content(move |_, _, cx| {
                        let input = content_panel
                            .upgrade()
                            .and_then(|panel| panel.read(cx).name_input.clone())
                            .filter(|(row, _)| *row == i)
                            .map(|(_, input)| input);
                        match editor.upgrade() {
                            Some(editor) => row_details(&editor.read(cx), i, input, ui::palette(cx)).into_any_element(),
                            None => div().into_any_element(),
                        }
                    })
            };
            let remove = ui::button(("export-remove", i))
                .ghost()
                .icon(IconName::Minus)
                .tooltip("Remove this export")
                .on_click(on_editor(&weak, move |e, _, cx| e.remove_export(i, cx)));
            list = list.child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(div().flex_1().min_w_0().child(source))
                    .child(div().w(px(118.0)).flex_shrink_0().child(format))
                    .child(more)
                    .child(remove),
            );
        }
        let add = {
            let editor = editor.clone();
            ui::button("export-add")
                .ghost()
                .icon(IconName::Plus)
                .label("Add export")
                .dropdown_menu_with_anchor(Anchor::TopRight, move |menu, window, cx| {
                    let on_pick: OnOutput = Rc::new(|e, node, port, cx| e.add_export(node, port, cx));
                    output_menu(menu, &editor, on_pick, window, cx)
                })
        };
        body = body.child(
            div()
                .flex()
                .flex_col()
                .gap_2()
                .child(div().flex().items_center().justify_between().child(ui::section("Exports", p)).child(add))
                .child(list),
        );

        // A preset that doesn't fit the size: offer the nearest that does.
        for preset in ExportPreset::ALL {
            let used = e.project.exports.iter().any(|s| s.preset.as_deref() == Some(preset.key()));
            if !used || preset.fits(res) {
                continue;
            }
            let nearest = preset.nearest(res);
            body = body.child(
                div()
                    .flex()
                    .flex_col()
                    .items_start()
                    .gap_2()
                    .p_2()
                    .rounded(px(6.0))
                    .border_1()
                    .border_color(rgb(p.border))
                    .bg(rgb(p.canvas))
                    .child(div().text_xs().child(format!(
                        "{} imports {nearest} × {nearest} as it is; {res} would be resampled.",
                        preset.label()
                    )))
                    .child(
                        ui::button(SharedString::from(format!("export-fix-size-{}", preset.key())))
                            .label(format!("Use {nearest}"))
                            .on_click(on_editor(&weak, move |e, _, cx| e.set_build_resolution(nearest, cx))),
                    ),
            );
        }

        // ---- preview -----------------------------------------------------
        if !rows.is_empty() {
            let open = self.preview_open;
            let header = div()
                .id("export-preview-toggle")
                .flex()
                .items_center()
                .gap_1()
                .cursor_pointer()
                .child(gpui_kit::component::Icon::new(if open { IconName::ChevronDown } else { IconName::ChevronRight }).size_3().text_color(rgb(p.muted)))
                .child(ui::section("Preview", p))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.preview_open = !this.preview_open;
                    cx.notify();
                }));
            let mut preview = div().flex().flex_col().gap_2().child(header);
            if open {
                let tiles = e.project.build.file_tiles.as_ref();
                let files = div().flex().flex_col().gap_0p5().children(rows.iter().map(|(_, spec)| {
                    let mut name = e.export_file_name(spec);
                    if let Some(t) = tiles {
                        name = format!("{name} (tiles of {})", t.size);
                    }
                    div().text_xs().text_color(rgb(p.muted)).truncate().child(name)
                }));
                preview = preview.child(files);
                if e.project.exports.iter().any(|s| {
                    e.output_type(&s.node, &s.port) == Some(PortType::Heightfield)
                        && matches!(ExportFormat::parse(&s.format), Some(ExportFormat::Png16 | ExportFormat::R16))
                }) {
                    let [lo, hi] = e.project.world.height_range_m;
                    preview = preview.child(div().text_xs().text_color(rgb(p.muted)).child(format!(
                        "16-bit heights span {lo:.0} to {hi:.0} m: {}.",
                        e.height_step()
                    )));
                }
                for (preset, values) in e.import_values() {
                    let mut table = div()
                        .flex()
                        .flex_col()
                        .gap_0p5()
                        .p_2()
                        .rounded(px(6.0))
                        .bg(rgb(p.canvas))
                        .child(div().text_xs().font_weight(FontWeight::SEMIBOLD).child(format!("{} import settings", preset.label())));
                    for (n, (label, value)) in values.into_iter().enumerate() {
                        let copied = value.clone();
                        table = table.child(
                            div()
                                .flex()
                                .items_center()
                                .gap_2()
                                .child(div().flex_1().text_xs().text_color(rgb(p.muted)).child(label))
                                .child(div().text_xs().child(value))
                                .child(
                                    ui::button(SharedString::from(format!("copy-{}-{n}", preset.key())))
                                        .ghost()
                                        .xsmall()
                                        .icon(IconName::Copy)
                                        .tooltip("Copy")
                                        .on_click(move |_, _, cx| cx.write_to_clipboard(ClipboardItem::new_string(copied.clone()))),
                                ),
                        );
                    }
                    preview = preview.child(table);
                }
            }
            body = body.child(ui::divider(p)).child(preview);
        }

        // ---- export button and status ------------------------------------
        let count = rows.len();
        let running = e.export_run.as_ref();
        let label = match count {
            0 | 1 => "Export".to_string(),
            n => format!("Export {n} files"),
        };
        let mut footer = div().flex().flex_col().gap_2().child(ui::divider(p)).child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    ui::button("export-run")
                        .primary()
                        .label(label)
                        .disabled(running.is_some() || count == 0)
                        .tooltip("Export everything (⌘E)")
                        .on_click(on_editor(&weak, |e, window, cx| e.export_all(window, cx))),
                )
                .child(div().text_xs().text_color(rgb(p.muted)).child("⌘E")),
        );
        if let Some(run) = running {
            let progress = run.progress();
            let doing = run.activity().map(|id| e.node_title(&id)).unwrap_or_else(|| "Writing files".into());
            let fill = linear_gradient(
                90.0,
                linear_color_stop(rgb(p.scrub_fill), progress),
                linear_color_stop(rgb(p.scrub_track), progress),
            );
            footer = footer.child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .h(px(22.0))
                            .px_2()
                            .flex()
                            .items_center()
                            .rounded_full()
                            .bg(fill)
                            .text_xs()
                            .truncate()
                            .child(format!("{} · {doing} · {:.0}%", run.what, progress * 100.0)),
                    )
                    .child(
                        ui::button("export-cancel")
                            .ghost()
                            .label("Cancel")
                            .on_click(on_editor(&weak, |e, _, cx| e.cancel_export(cx))),
                    ),
            );
        } else {
            match &e.export_status {
                Some(ExportStatus::Done { files, folder, took }) => {
                    let images = files.iter().filter(|f| f.file_name().is_some_and(|n| n != "build.json")).count();
                    let time = if took.as_secs_f32() < 1.0 {
                        format!("{} ms", took.as_millis())
                    } else {
                        format!("{:.1} s", took.as_secs_f32())
                    };
                    let reveal = files.iter().find(|f| f.file_name().is_some_and(|n| n != "build.json")).cloned();
                    let folder = folder.clone();
                    footer = footer.child(
                        div()
                            .flex()
                            .flex_col()
                            .items_start()
                            .gap_1()
                            .child(div().text_xs().text_color(rgb(p.muted)).child(format!(
                                "Wrote {images} file{} to {} in {time}.",
                                if images == 1 { "" } else { "s" },
                                short_path(&folder)
                            )))
                            .child(ui::button("export-reveal").ghost().label("Show in Finder").on_click(move |_, _, cx| {
                                cx.reveal_path(reveal.as_deref().unwrap_or(&folder));
                            })),
                    );
                }
                Some(ExportStatus::Failed(error)) => {
                    footer = footer.child(div().text_xs().text_color(rgb(p.error)).child(error.clone()));
                }
                None => {}
            }
        }
        body.child(footer).into_any_element()
    }
}

/// The ⋯ popover of row `index`: the file name, and what the file holds.
fn row_details(e: &Editor, index: usize, input: Option<Entity<InputState>>, p: Palette) -> Div {
    let mut details = div().w(px(280.0)).flex().flex_col().gap_2().p_1().text_color(rgb(p.text));
    let Some(spec) = e.project.exports.get(index) else { return details };
    let ty = e.output_type(&spec.node, &spec.port);
    let format = ExportFormat::parse(&spec.format);
    details = details.child(div().text_sm().font_weight(FontWeight::SEMIBOLD).child(e.output_label(&spec.node, &spec.port)));
    details = details.child(
        div()
            .flex()
            .flex_col()
            .gap_1()
            .child(ui::section("File name", p))
            .children(input.map(|input| Input::new(&input).small()))
            .child(div().text_xs().text_color(rgb(p.muted)).child(format!("Writes {}", e.export_file_name(spec)))),
    );
    let what = match (format, ty) {
        (Some(ExportFormat::Exr32), Some(PortType::Heightfield)) => "Heights in metres, 32-bit float.".to_string(),
        (Some(ExportFormat::Png16 | ExportFormat::R16), Some(PortType::Heightfield)) => {
            let [lo, hi] = e.project.world.height_range_m;
            format!("0 is {lo:.0} m and 65535 is {hi:.0} m: {}.", e.height_step())
        }
        (Some(ExportFormat::Png8), Some(PortType::Heightfield)) => {
            "8-bit heights: 256 steps, for previews rather than engines.".into()
        }
        (Some(f), Some(PortType::Mask)) => format!("Mask values 0 to 1 as {}.", format_label(f)),
        (Some(f), Some(PortType::ColorMap)) => format!("Colours (sRGB) as {}.", format_label(f)),
        (Some(f), Some(PortType::PointSet)) => format!("One row per point as {}.", format_label(f)),
        (Some(f), _) => format!("{}.", format_label(f)),
        (None, _) => format!("Unknown format {}.", spec.format),
    };
    details = details.child(div().text_xs().text_color(rgb(p.muted)).child(what));
    if format == Some(ExportFormat::R16) {
        details = details.child(
            div().text_xs().text_color(rgb(p.muted)).child("Raw 16-bit little-endian samples, row 0 first, no header."),
        );
    }
    if let Some(preset) = spec.preset.as_deref().and_then(ExportPreset::parse) {
        let sizes: Vec<String> = preset.sizes().iter().map(u32::to_string).collect();
        details = details.child(div().text_xs().text_color(rgb(p.muted)).child(format!(
            "{} sizes that import without resampling: {}.",
            preset.label(),
            sizes.join(", ")
        )));
    }
    details
}
