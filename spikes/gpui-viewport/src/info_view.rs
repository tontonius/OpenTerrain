//! Contextual help shared by hovered controls and the Info View panel.
use gpui_kit::component::dock::{BasePanel, Panel, PanelEvent};
use gpui_kit::*;
use crate::ui;

pub struct InfoView {
    focus: FocusHandle,
    content: Option<(String, String)>,
}

impl InfoView {
    pub fn new(cx: &mut Context<Self>) -> Self {
        Self { focus: cx.focus_handle(), content: None }
    }

    pub fn show(&mut self, title: String, description: String, cx: &mut Context<Self>) {
        let content = Some((title, description));
        if self.content != content {
            self.content = content;
            cx.notify();
        }
    }
}

impl EventEmitter<PanelEvent> for InfoView {}
impl Focusable for InfoView {
    fn focus_handle(&self, _: &App) -> FocusHandle { self.focus.clone() }
}
impl BasePanel for InfoView {
    fn panel_name(&self) -> &'static str { "Info View" }
    fn closable(&self, _: &App) -> bool { true }
}
impl Panel for InfoView {
    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().text_xs().child("Info View")
    }
    fn inner_padding(&self, _: &App) -> bool { false }
}
impl Render for InfoView {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = ui::palette(cx);
        let (title, description) = self.content.as_ref().map_or(
            ("Info View", "Hover over a node's name or a setting in the Inspector to learn more."),
            |(title, description)| (title.as_str(), description.as_str()),
        );
        div().id("info-view").size_full().overflow_y_scroll().flex().flex_col().gap_2().p_4().text_color(rgb(p.text))
            .child(div().text_sm().font_weight(FontWeight::SEMIBOLD).child(title.to_owned()))
            .child(div().text_sm().text_color(rgb(p.muted)).child(description.to_owned()))
    }
}
