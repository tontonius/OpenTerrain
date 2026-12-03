//! Searchable node catalog in the editor dock.

use std::{collections::BTreeMap, sync::Arc};

use gpui_kit::component::button::ButtonVariants as _;
use gpui_kit::component::dock::{BasePanel, Panel, PanelEvent};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::component::{Icon, IconName, Sizable as _};
use gpui_kit::*;
use gpui_node_graph::NodeCatalogItem;
use terrain_core::{NodeRegistry, custom};

use crate::{Editor, catalog_preview, graph_view, ui};

pub struct CatalogPanel {
    editor: WeakEntity<Editor>,
    search: Entity<InputState>,
    scroll: ScrollHandle,
    groups: BTreeMap<String, Vec<NodeCatalogItem<graph_view::Kind>>>,
    previews: BTreeMap<String, Arc<Image>>,
    preview_registry: Option<Arc<NodeRegistry>>,
}

impl CatalogPanel {
    pub fn new(
        editor: &Entity<Editor>,
        registry: Arc<NodeRegistry>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let search = cx.new(|cx| InputState::new(window, cx).placeholder("Search nodes…"));
        cx.subscribe(&search, |this, _, event, cx| {
            if matches!(event, InputEvent::Change) {
                this.scroll.set_offset(point(px(0.0), px(0.0)));
                cx.notify();
            }
        })
        .detach();

        let mut groups = BTreeMap::<_, Vec<_>>::new();
        for item in registry
            .schemas()
            .filter(|s| !s.type_id.starts_with("test."))
            .map(graph_view::catalog_item)
        {
            groups.entry(item.category.clone()).or_default().push(item);
        }
        for items in groups.values_mut() {
            items.sort_by_cached_key(|item| item.label.to_lowercase());
        }
        Self {
            editor: editor.downgrade(),
            search,
            scroll: ScrollHandle::new(),
            groups,
            previews: BTreeMap::new(),
            preview_registry: Some(registry),
        }
    }

    pub fn sync_custom_nodes(&mut self, registry: &NodeRegistry, cx: &mut Context<Self>) {
        let mut items: Vec<_> = registry
            .schemas()
            .filter(|schema| custom::is_custom(&schema.type_id))
            .map(graph_view::catalog_item)
            .collect();
        items.sort_by_cached_key(|item| item.label.to_lowercase());
        if self
            .groups
            .get(custom::CATEGORY)
            .map(Vec::as_slice)
            .unwrap_or_default()
            == items
        {
            return;
        }
        if items.is_empty() {
            self.groups.remove(custom::CATEGORY);
        } else {
            self.groups.insert(custom::CATEGORY.into(), items);
        }
        cx.notify();
    }

    fn load_previews(&mut self, cx: &mut Context<Self>) {
        let Some(registry) = self.preview_registry.take() else {
            return;
        };
        let mut pending: Vec<_> = self.groups.values().flatten().cloned().collect();
        let executor = cx.background_executor().clone();
        cx.spawn(async move |panel, cx| {
            let setup = executor
                .spawn(async {
                    // Node kernels use Rayon. Keep the small preview grids on a
                    // limited pool so they do not compete with the main terrain build.
                    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().ok()?;
                    let samples = pool.install(catalog_preview::Samples::new);
                    Some((Arc::new(pool), Arc::new(samples)))
                })
                .await;
            let Some((pool, samples)) = setup else { return };
            let mut last_query = SharedString::default();
            while !pending.is_empty() {
                let Ok(query) = panel.update(cx, |panel, cx| panel.search.read(cx).value()) else {
                    break;
                };
                if query != last_query {
                    pending.sort_by_cached_key(|item| {
                        std::cmp::Reverse(graph_view::catalog_score(query.trim(), item))
                    });
                    last_query = query;
                }
                let batch: Vec<_> = pending
                    .drain(..pending.len().min(4))
                    .map(|item| item.id)
                    .collect();
                let (registry, pool, samples) = (registry.clone(), pool.clone(), samples.clone());
                let images = executor
                    .spawn(async move {
                        pool.install(|| {
                            batch
                                .into_iter()
                                .filter_map(|id| {
                                    let image = samples.preview(registry.get(&id)?.as_ref())?;
                                    Some((id, image))
                                })
                                .collect::<Vec<_>>()
                        })
                    })
                    .await;
                if !images.is_empty() {
                    let _ = panel.update(cx, |panel, cx| {
                        panel.previews.extend(images);
                        cx.notify();
                    });
                }
            }
        })
        .detach();
    }

    fn row(
        &self,
        item: &NodeCatalogItem<graph_view::Kind>,
        p: ui::Palette,
        cx: &Context<Self>,
    ) -> impl IntoElement {
        let glyph = graph_view::category_icon(&item.category);
        let accent = rgb(graph_view::category_color(&item.category));
        let preview = div()
            .w(px(80.0))
            .h(px(56.0))
            .flex_shrink_0()
            .rounded(px(5.0))
            .bg(rgb(p.canvas))
            .flex()
            .items_center()
            .justify_center()
            .overflow_hidden()
            .child(match self.previews.get(&item.id) {
                Some(image) => img(image.clone())
                    .size_full()
                    .object_fit(ObjectFit::Contain)
                    .into_any_element(),
                None => Icon::new(glyph)
                    .size(px(19.0))
                    .text_color(accent)
                    .into_any_element(),
            });
        let id = item.id.clone();
        let label = format!("Add {}", item.label);
        let placeable = !id.starts_with("portal.") && !custom::is_custom(&id);
        let description = item.description.clone();
        div()
            .id(SharedString::from(format!("catalog-row-{id}")))
            .tooltip(move |window, cx| {
                Tooltip::new(description.clone())
                    .max_w(px(320.0))
                    .build(window, cx)
            })
            .flex()
            .items_center()
            .gap_2()
            .p_1()
            .border_b_1()
            .border_color(rgb(p.border))
            .child(preview)
            .child(
                div()
                    .min_w_0()
                    .flex_1()
                    .flex()
                    .flex_col()
                    .gap_0p5()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(item.label.clone()),
                    )
                    .child(
                        div()
                            .text_size(px(11.0))
                            .line_height(px(14.0))
                            .line_clamp(2)
                            .text_ellipsis()
                            .text_color(rgb(p.muted))
                            .child(item.description.clone()),
                    ),
            )
            .children(placeable.then(|| {
                ui::button(SharedString::from(format!("catalog-add-{}", item.id)))
                    .ghost()
                    .xsmall()
                    .icon(IconName::Plus)
                    .accessibility_label(label.clone())
                    .tooltip(label)
                    .on_click(cx.listener(move |panel, _, window, cx| {
                        let Some(editor) = panel.editor.upgrade() else {
                            return;
                        };
                        let editor = editor.read(cx);
                        let (panels, dock, graph) = (
                            editor.panels.clone(),
                            editor.dock.clone(),
                            editor.graph_view.clone(),
                        );
                        panels.show(&dock, "NodeGraph", window, cx);
                        graph.update(cx, |graph, cx| graph.add_catalog_item(&id, window, cx));
                    }))
            }))
    }
}

impl EventEmitter<PanelEvent> for CatalogPanel {}

impl Focusable for CatalogPanel {
    fn focus_handle(&self, cx: &App) -> FocusHandle {
        self.search.read(cx).focus_handle(cx)
    }
}

impl BasePanel for CatalogPanel {
    fn panel_name(&self) -> &'static str {
        "Catalog"
    }

    fn closable(&self, _: &App) -> bool {
        true
    }
}

impl Panel for CatalogPanel {
    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().text_xs().child("Catalog")
    }

    fn inner_padding(&self, _: &App) -> bool {
        false
    }
}

impl Render for CatalogPanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.load_previews(cx);
        let p = ui::palette(cx);
        let query = self.search.read(cx).value();
        let (mut list, mut any) = (div().flex().flex_col().gap_3(), false);

        for (category, items) in &self.groups {
            let mut matching: Vec<_> = items
                .iter()
                .filter_map(|item| graph_view::catalog_score(query.trim(), item).map(|score| (score, item)))
                .collect();
            if matching.is_empty() {
                continue;
            }
            any = true;
            matching.sort_by_key(|(score, _)| std::cmp::Reverse(*score));
            let heading = div()
                .flex()
                .items_center()
                .gap_2()
                .px_1()
                .py_1()
                .text_xs()
                .font_weight(FontWeight::SEMIBOLD)
                .child(
                    Icon::new(graph_view::category_icon(category))
                        .size(px(14.0))
                        .text_color(rgb(graph_view::category_color(category))),
                )
                .child(category.clone());
            list = list.child(
                div()
                    .child(heading)
                    .children(matching.into_iter().map(|(_, item)| self.row(item, p, cx))),
            );
        }
        if !any {
            list = list.child(
                div()
                    .p_3()
                    .text_xs()
                    .text_color(rgb(p.muted))
                    .child("No matching nodes."),
            );
        }

        div()
            .size_full()
            .min_h_0()
            .flex()
            .flex_col()
            .text_color(rgb(p.text))
            .child(
                div()
                    .flex_shrink_0()
                    .p_2()
                    .border_b_1()
                    .border_color(rgb(p.border))
                    .child(
                        Input::new(&self.search)
                            .small()
                            .cleanable(true)
                            .prefix(Icon::new(IconName::Search).size(px(14.0))),
                    ),
            )
            .child(
                div()
                    .id("catalog-list")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .track_scroll(&self.scroll)
                    .p_2()
                    .child(list),
            )
    }
}
