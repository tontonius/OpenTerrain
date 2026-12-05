//! Viewport shading toolbar: small icon toggles in the preview's header, and
//! a popover over the viewport with the camera, sun, terrain, water and
//! haze settings.

use gpui_kit::component::Icon;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::switch::Switch;
use gpui_kit::*;

use crate::preferences::TerrainLook;
use crate::ui::{self, Palette};
use crate::{Editor, JobKind};

const SHADOWS: &[u8] = include_bytes!("../assets/icons/shadows.svg");
const OCCLUSION: &[u8] = include_bytes!("../assets/icons/occlusion.svg");
const WATER: &[u8] = include_bytes!("../assets/icons/water.svg");
const REFLECTIONS: &[u8] = include_bytes!("../assets/icons/reflections.svg");
const CLAY: &[u8] = include_bytes!("../assets/icons/clay.svg");
const NATURAL: &[u8] = include_bytes!("../assets/icons/natural.svg");
const SPIN: &[u8] = include_bytes!("../assets/icons/spin.svg");
const SHADING: &[u8] = include_bytes!("../assets/icons/shading.svg");

fn icon_button(id: &'static str, svg: &[u8], on: bool, tip: &'static str) -> Button {
    ui::choice(ui::button(id).ghost().icon(Icon::default().data(svg)).accessibility_label(tip).tooltip(tip), on)
}

fn separator(p: Palette) -> Div {
    div().w(px(1.0)).h(px(16.0)).mx_0p5().bg(rgb(p.border))
}

impl Editor {
    /// The toolbar, for the preview's header.
    pub fn render_viewport_toolbar(&self, p: Palette, cx: &Context<Self>) -> Div {
        let viewport = self.preferences.read(cx).values.viewport;
        let natural = viewport.terrain_look == TerrainLook::Natural;
        let set_look = |look: TerrainLook| {
            cx.listener(move |this: &mut Self, _, _, cx| {
                this.preferences.update(cx, |store, cx| {
                    store.change(|preferences| preferences.viewport.terrain_look = look);
                    cx.notify();
                });
                cx.notify();
            })
        };

        ui::segmented(p)
            .child(icon_button("vt-shadows", SHADOWS, self.shadows, "Shadows").on_click(cx.listener(
                |this, _, _, cx| {
                    this.shadows = !this.shadows;
                    cx.notify();
                },
            )))
            .child(
                icon_button("vt-occlusion", OCCLUSION, viewport.cavity_shading, "Sky occlusion").on_click(
                    cx.listener(|this, _, _, cx| {
                        this.preferences.update(cx, |store, cx| {
                            store.change(|preferences| {
                                preferences.viewport.cavity_shading = !preferences.viewport.cavity_shading
                            });
                            cx.notify();
                        });
                        cx.notify();
                    }),
                ),
            )
            .child(separator(p))
            .child(icon_button("vt-water", WATER, self.water, "Water").on_click(cx.listener(|this, _, _, cx| {
                this.water = !this.water;
                // The water sources are upstream, so this comes back from
                // the cache.
                this.evaluate(JobKind::Full, cx);
                cx.notify();
            })))
            .child(icon_button("vt-reflections", REFLECTIONS, viewport.reflections, "Reflections").on_click(
                cx.listener(|this, _, _, cx| {
                    this.preferences.update(cx, |store, cx| {
                        store.change(|preferences| preferences.viewport.reflections = !preferences.viewport.reflections);
                        cx.notify();
                    });
                    cx.notify();
                }),
            ))
            .child(separator(p))
            .child(icon_button("vt-clay", CLAY, !natural, "Clay").on_click(set_look(TerrainLook::Clay)))
            .child(icon_button("vt-natural", NATURAL, natural, "Natural").on_click(set_look(TerrainLook::Natural)))
            .child(separator(p))
            .child(icon_button("vt-spin", SPIN, self.spinning, "Spin").on_click(cx.listener(|this, _, _, cx| {
                this.spinning = !this.spinning;
                cx.notify();
            })))
            .child(icon_button("vt-shading", SHADING, self.shading_open, "Shading options").on_click(cx.listener(
                |this, _, _, cx| {
                    this.shading_open = !this.shading_open;
                    cx.notify();
                },
            )))
    }

    /// The shading popover, over the top right of the viewport when open.
    pub fn render_shading_popover(&self, p: Palette, cx: &Context<Self>) -> Option<impl IntoElement> {
        if !self.shading_open {
            return None;
        }
        let section = |title: &str| div().pt_1().child(ui::section(title, p));
        let popover = div()
            .id("shading-popover")
            .absolute()
            .top_2()
            .right_2()
            .w(px(280.0))
            .max_h(px(560.0))
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .rounded(px(10.0))
            .border_1()
            .border_color(rgb(p.popup_border))
            .bg(rgb(p.popup))
            .text_color(rgb(p.text))
            .occlude()
            .child(section("Camera"))
            .child(self.lens.clone())
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .text_sm()
                    .child(div().min_w_0().child("Auto exposure"))
                    .child(
                        Switch::new("auto-exposure")
                            .accessibility_label("Auto exposure")
                            .color(rgb(p.switch_on))
                            .checked(self.preferences.read(cx).values.viewport.auto_exposure)
                            .on_change(cx.listener(|this, checked: &bool, _, cx| {
                                let checked = *checked;
                                this.preferences.update(cx, |store, cx| {
                                    store.change(|preferences| preferences.viewport.auto_exposure = checked);
                                    cx.notify();
                                });
                                cx.notify();
                            })),
                    ),
            )
            .child(self.exposure.clone())
            .child(section("Sun"))
            .child(self.sun_azimuth.clone())
            .child(self.sun_elevation.clone())
            .child(section("Terrain"))
            .child(self.exaggeration.clone())
            .child(self.sky_occlusion.clone())
            .child(self.bounce.clone())
            .child(section("Water"))
            .child(self.ripples.clone())
            .child(self.render_water_appearance(p, cx))
            .child(section("Atmosphere"))
            .child(self.haze.clone())
            .child(self.fog.clone())
            .child(self.fog_height.clone());
        Some(popover)
    }
}
