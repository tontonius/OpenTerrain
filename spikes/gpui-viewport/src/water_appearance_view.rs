use gpui_kit::component::IconName;
use gpui_kit::component::button::ButtonVariants as _;
use gpui_kit::component::color_picker::{ColorPickerEvent, ColorPickerState, ColorSelect};
use gpui_kit::*;
use terrain_core::{EditState, WaterAppearance, grid::srgb_to_linear};

use crate::Editor;
use crate::number_field::{NumberEdit, NumberField, NumberRange};
use crate::ui::{self, Palette};

pub struct WaterAppearanceControls {
    expanded: bool,
    customize: bool,
    shallow: Entity<ColorPickerState>,
    deep: Entity<ColorPickerState>,
    transition: Entity<NumberField>,
    displayed: WaterAppearance,
}

impl WaterAppearanceControls {
    pub fn new(window: &mut Window, cx: &mut Context<Editor>) -> Self {
        let classic = WaterAppearance::default();
        let shallow = cx.new(|cx| ColorPickerState::new(window, cx).default_value(srgb(classic.shallow)));
        let deep = cx.new(|cx| ColorPickerState::new(window, cx).default_value(srgb(classic.deep)));
        let transition = cx.new(|cx| {
            NumberField::new(
                "Colour transition depth",
                "m",
                NumberRange::new(
                    f64::from(WaterAppearance::MIN_TRANSITION_M),
                    f64::from(WaterAppearance::MAX_TRANSITION_M),
                    0.1,
                ),
                f64::from(classic.transition_m),
                f64::from(classic.transition_m),
                cx,
            )
        });
        for (picker, is_shallow, key) in [
            (&shallow, true, "water-shallow-colour"),
            (&deep, false, "water-deep-colour"),
        ] {
            cx.subscribe(picker, move |editor, _, event: &ColorPickerEvent, cx| {
                let ColorPickerEvent::Change(Some(colour)) = event else {
                    return;
                };
                let mut appearance = editor.project.water_appearance;
                let tint = linear(Rgba::from(*colour));
                if is_shallow {
                    appearance.shallow = tint;
                    editor.water_controls.displayed.shallow = tint;
                } else {
                    appearance.deep = tint;
                    editor.water_controls.displayed.deep = tint;
                }
                editor.set_water_appearance(appearance, Some(key), cx);
            })
            .detach();
        }
        cx.subscribe(&transition, |editor, _, edit: &NumberEdit, cx| {
            let mut appearance = editor.project.water_appearance;
            appearance.transition_m = edit.value as f32;
            editor.water_controls.displayed.transition_m = appearance.transition_m;
            editor.set_water_appearance(appearance, Some("water-transition-depth"), cx);
        })
        .detach();
        Self {
            expanded: false,
            customize: false,
            shallow,
            deep,
            transition,
            displayed: classic,
        }
    }

    pub fn sync(&mut self, appearance: WaterAppearance, window: &mut Window, cx: &mut App) {
        if self.displayed.shallow != appearance.shallow {
            self.shallow.update(cx, |state, cx| {
                state.set_value(srgb(appearance.shallow), window, cx)
            });
        }
        if self.displayed.deep != appearance.deep {
            self.deep
                .update(cx, |state, cx| state.set_value(srgb(appearance.deep), window, cx));
        }
        if self.displayed.transition_m != appearance.transition_m {
            self.transition.update(cx, |field, cx| {
                field.set_value(f64::from(appearance.transition_m), cx)
            });
        }
        self.displayed = appearance;
    }
}

impl Editor {
    fn set_water_appearance(
        &mut self,
        appearance: WaterAppearance,
        merge: Option<&str>,
        cx: &mut Context<Self>,
    ) {
        if self.project.water_appearance != appearance {
            let before = EditState::of(&self.project);
            self.project.water_appearance = appearance;
            self.record("Water appearance", merge, before);
            cx.notify();
        }
    }

    pub fn render_water_appearance(&self, p: Palette, cx: &Context<Self>) -> Div {
        let appearance = self.project.water_appearance;
        let presets = [
            ("Classic", WaterAppearance::default()),
            ("Tropical", preset(0x65dccc, 0x067892, 20.0)),
            ("Glacial", preset(0xa2d5e2, 0x347991, 12.0)),
            ("Murky", preset(0x9f9f65, 0x4e5534, 6.0)),
        ];
        let selected = presets
            .iter()
            .find(|(_, preset)| *preset == appearance)
            .map_or("Custom", |(label, _)| *label);
        div()
            .child(
                ui::button("water-appearance")
                    .ghost()
                    .w_full()
                    .accessibility_label("Water Appearance")
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_left()
                            .truncate()
                            .child("Water Appearance"),
                    )
                    .child(swatch(appearance))
                    .icon(if self.water_controls.expanded {
                        IconName::ChevronDown
                    } else {
                        IconName::ChevronRight
                    })
                    .on_click(cx.listener(|editor, _, _, cx| {
                        editor.water_controls.expanded = !editor.water_controls.expanded;
                        cx.notify();
                    })),
            )
            .children(self.water_controls.expanded.then(|| {
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .p_2()
                    .rounded_md()
                    .border_1()
                    .border_color(rgb(p.border))
                    .children(presets.into_iter().enumerate().map(|(index, (label, preset))| {
                        ui::choice(
                            ui::button(("water-preset", index))
                                .ghost()
                                .w_full()
                                .accessibility_label(label)
                                .child(div().flex_1().text_left().child(label))
                                .child(swatch(preset)),
                            selected == label,
                        )
                        .on_click(
                            cx.listener(move |editor, _, _, cx| {
                                editor.set_water_appearance(preset, None, cx)
                            }),
                        )
                    }))
                    .child(
                        ui::choice(
                            ui::button("customize-water").ghost().w_full().label("Customize"),
                            self.water_controls.customize,
                        )
                        .on_click(cx.listener(|editor, _, _, cx| {
                            editor.water_controls.customize = !editor.water_controls.customize;
                            cx.notify();
                        })),
                    )
                    .children(self.water_controls.customize.then(|| {
                        div()
                            .flex()
                            .flex_col()
                            .gap_2()
                            .pt_2()
                            .child(colour_field("Shallow colour", &self.water_controls.shallow))
                            .child(colour_field("Deep colour", &self.water_controls.deep))
                            .child(self.water_controls.transition.clone())
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(p.muted))
                                    .child("Higher values carry the shallow colour farther into deep water."),
                            )
                    }))
            }))
    }
}

fn colour_field(label: &'static str, state: &Entity<ColorPickerState>) -> Div {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(div().text_xs().child(label))
        .child(ColorSelect::new(state).accessibility_label(label).w_full())
}

fn preset(shallow: u32, deep: u32, transition_m: f32) -> WaterAppearance {
    WaterAppearance {
        shallow: linear(rgb(shallow)),
        deep: linear(rgb(deep)),
        transition_m,
    }
}

fn linear(colour: Rgba) -> [f32; 3] {
    [colour.r, colour.g, colour.b].map(srgb_to_linear)
}

fn srgb(colour: [f32; 3]) -> Rgba {
    let [r, g, b] = colour.map(|v| {
        if v <= 0.0031308 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }
    });
    Rgba { r, g, b, a: 1.0 }
}

fn swatch(appearance: WaterAppearance) -> Div {
    div()
        .w(px(36.0))
        .h(px(10.0))
        .flex_shrink_0()
        .rounded_sm()
        .bg(linear_gradient(
            90.0,
            linear_color_stop(srgb(appearance.shallow), 0.0),
            linear_color_stop(srgb(appearance.deep), 1.0),
        ))
}
