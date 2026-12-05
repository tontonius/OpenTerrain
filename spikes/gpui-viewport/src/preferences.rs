//! App-wide preferences. Project and session state belong to the editor.

use std::fs;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemePreference {
    System,
    Light,
    #[default]
    Dark,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Resolution {
    #[serde(rename = "1024")]
    R1024,
    #[default]
    #[serde(rename = "2048")]
    R2048,
    #[serde(rename = "4096")]
    R4096,
}

impl Resolution {
    pub const ALL: [Self; 3] = [Self::R1024, Self::R2048, Self::R4096];

    pub fn side(self) -> u32 {
        match self {
            Self::R1024 => 1024,
            Self::R2048 => 2048,
            Self::R4096 => 4096,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationDevice {
    Cpu,
    #[default]
    Gpu,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct EvaluationPreferences {
    pub resolution: Resolution,
    pub device: EvaluationDevice,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CachePreferences {
    pub memory_gb: u32,
    pub disk_enabled: bool,
    pub disk_gb: u32,
}

impl Default for CachePreferences {
    fn default() -> Self {
        Self { memory_gb: 3, disk_enabled: true, disk_gb: 20 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ViewportPreferences {
    pub statistics: bool,
    pub startup_shadows: bool,
    pub follow_selection: bool,
    /// How terrain without a colour map is coloured.
    pub terrain_look: TerrainLook,
    /// Darken hollows and the foot of ledges.
    pub cavity_shading: bool,
    /// Water mirrors the terrain (costly: a ray march per water pixel).
    pub reflections: bool,
    /// Fog settles in the valleys.
    pub valley_fog: bool,
    /// Sunlight through haze and fog, shadowed by the terrain (costly: a ray
    /// march per pixel).
    pub light_shafts: bool,
    /// Set the exposure from the sun and sky light.
    pub auto_exposure: bool,
    /// Soft glare around the sun and other bright light.
    pub bloom: bool,
    /// Draw the sun's disc in the sky.
    pub sun_disc: bool,
    /// Filmic tonemapping (AgX); off for the punchier ACES fit, which clips
    /// bright light.
    pub filmic: bool,
    /// Colours masks are shown with.
    pub mask_ramp: crate::mask_view::MaskRamp,
    /// Light masks like a material instead of showing their colours flat.
    pub mask_lit: bool,
}

impl Default for ViewportPreferences {
    fn default() -> Self {
        Self {
            statistics: true,
            startup_shadows: true,
            follow_selection: true,
            terrain_look: TerrainLook::default(),
            cavity_shading: true,
            reflections: true,
            valley_fog: true,
            light_shafts: true,
            auto_exposure: true,
            bloom: true,
            sun_disc: true,
            filmic: true,
            mask_ramp: crate::mask_view::MaskRamp::default(),
            mask_lit: false,
        }
    }
}

/// How terrain without a colour map is coloured in the viewport.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerrainLook {
    /// Neutral grey, to judge the shape.
    #[default]
    Clay,
    /// Grass, rock and snow, or banded rock from erosion masks.
    Natural,
}

impl TerrainLook {
    pub fn material(self) -> viewport::Material {
        match self {
            Self::Clay => viewport::Material::Clay,
            Self::Natural => viewport::Material::Natural,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PickerWidth {
    Compact,
    #[default]
    Wide,
}

impl PickerWidth {
    pub fn pixels(self) -> f32 {
        match self {
            Self::Compact => 280.0,
            Self::Wide => 380.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphPreferences {
    pub wire_style: WireStyle,
    pub tint_port_types: bool,
    pub insert_on_wire: bool,
    pub shake_to_disconnect: bool,
    pub picker_on_port_drop: bool,
    pub picker_descriptions: bool,
    pub picker_width: PickerWidth,
}

impl Default for GraphPreferences {
    fn default() -> Self {
        Self {
            wire_style: WireStyle::default(),
            tint_port_types: true,
            insert_on_wire: true,
            shake_to_disconnect: true,
            picker_on_port_drop: true,
            picker_descriptions: false,
            picker_width: PickerWidth::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireStyle {
    #[default]
    Curved,
    AutoRoute,
    RightAngle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppearancePreferences {
    pub theme: ThemePreference,
    pub shortcut_hints: bool,
}

impl Default for AppearancePreferences {
    fn default() -> Self {
        Self { theme: ThemePreference::default(), shortcut_hints: true }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SettingsPage {
    Viewport,
    #[serde(rename = "node_graph")]
    Graph,
    Evaluation,
    Cache,
    KeyboardShortcuts,
    #[default]
    #[serde(other)]
    Appearance,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Preferences {
    pub appearance: AppearancePreferences,
    pub viewport: ViewportPreferences,
    pub graph: GraphPreferences,
    pub evaluation: EvaluationPreferences,
    pub cache: CachePreferences,
    pub settings_page: SettingsPage,
}

pub struct PreferenceStore {
    path: Option<PathBuf>,
    pub values: Preferences,
    pub error: Option<String>,
    // Launch overrides stay session-local until their setting is changed.
    resolution_override: Option<u32>,
    device_override: Option<EvaluationDevice>,
}

impl PreferenceStore {
    pub fn load() -> Self {
        let path = std::env::home_dir()
            .map(|home| home.join("Library/Application Support/OpenTerrain/preferences.json"));
        let (values, error) = match path.as_deref().map(read).transpose() {
            Ok(values) => (values.unwrap_or_default(), None),
            Err(error) => (Preferences::default(), Some(format!("Could not load preferences. {error:#}"))),
        };
        Self {
            path,
            values,
            error,
            resolution_override: std::env::var("OT_RES").ok().and_then(|value| value.parse().ok()),
            device_override: std::env::var_os("OT_CPU").map(|_| EvaluationDevice::Cpu),
        }
    }

    pub fn resolution(&self) -> u32 {
        self.resolution_override.unwrap_or_else(|| self.values.evaluation.resolution.side())
    }

    pub fn device(&self) -> EvaluationDevice {
        self.device_override.unwrap_or(self.values.evaluation.device)
    }

    pub fn set_resolution(&mut self, resolution: Resolution) {
        if self.change(|values| values.evaluation.resolution = resolution) {
            self.resolution_override = None;
        }
    }

    pub fn set_device(&mut self, device: EvaluationDevice) {
        if self.change(|values| values.evaluation.device = device) {
            self.device_override = None;
        }
    }

    pub fn change(&mut self, edit: impl FnOnce(&mut Preferences)) -> bool {
        let mut updated = self.values;
        edit(&mut updated);
        if updated == self.values {
            return true;
        }
        let result = self
            .path
            .as_deref()
            .context("Your home folder is unavailable.")
            .and_then(|path| write(path, &updated));
        match result {
            Ok(()) => {
                self.values = updated;
                self.error = None;
                true
            }
            Err(error) => {
                self.error = Some(format!("Could not save preferences. {error:#}"));
                false
            }
        }
    }
}

fn read(path: &Path) -> Result<Preferences> {
    match fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).context("The preferences file could not be parsed."),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Preferences::default()),
        Err(error) => Err(error).context("The preferences file could not be read."),
    }
}

fn write(path: &Path, values: &Preferences) -> Result<()> {
    let folder = path.parent().context("The preferences folder is unavailable.")?;
    fs::create_dir_all(folder)?;
    let mut file = tempfile::NamedTempFile::new_in(folder)?;
    serde_json::to_writer_pretty(&mut file, values)?;
    file.write_all(b"\n")?;
    file.as_file().sync_all()?;
    file.persist(path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_preferences_use_defaults_for_new_settings() {
        let values: Preferences = serde_json::from_str(
            r#"{"appearance":{"theme":"light"},"viewport":{"statistics":false},"future_key":true}"#,
        )
        .unwrap();
        assert_eq!(values.appearance.theme, ThemePreference::Light);
        assert!(values.appearance.shortcut_hints);
        assert!(!values.viewport.statistics);
        assert!(values.viewport.startup_shadows);
        assert!(values.viewport.follow_selection);
        assert_eq!(values.graph, GraphPreferences::default());
        assert_eq!(values.graph.wire_style, WireStyle::Curved);
        assert_eq!(values.evaluation, EvaluationPreferences::default());
        assert_eq!(values.cache, CachePreferences::default());
        assert_eq!(values.settings_page, SettingsPage::Appearance);
    }

    #[test]
    fn saves_and_reloads_preferences_and_keeps_state_on_write_failure() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("OpenTerrain/preferences.json");
        let mut store = PreferenceStore {
            path: Some(path.clone()),
            values: read(&path).unwrap(),
            error: None,
            resolution_override: Some(1536),
            device_override: Some(EvaluationDevice::Cpu),
        };
        assert_eq!(store.values, Preferences::default());

        store.change(|values| values.appearance.theme = ThemePreference::System);
        store.change(|values| values.graph.wire_style = WireStyle::AutoRoute);
        store.change(|values| values.settings_page = SettingsPage::Graph);
        store.change(|values| { values.cache.memory_gb = 6; values.cache.disk_enabled = false; values.cache.disk_gb = 50; });
        assert_eq!(store.resolution(), 1536);
        assert_eq!(store.device(), EvaluationDevice::Cpu);

        store.set_resolution(Resolution::R4096);
        assert_eq!(store.resolution(), 4096);
        assert_eq!(store.device(), EvaluationDevice::Cpu);
        // Select the saved device to take precedence over a launch override.
        store.set_device(EvaluationDevice::Gpu);
        assert_eq!(store.device(), EvaluationDevice::Gpu);
        assert_eq!(read(&path).unwrap(), store.values);
        assert_eq!(store.values.evaluation.resolution.side(), 4096);
        assert_eq!(store.values.appearance.theme, ThemePreference::System);

        store.path = Some(path.join("unwritable.json"));
        store.change(|values| values.viewport.statistics = false);
        assert!(store.values.viewport.statistics);
        assert!(store.error.is_some());
    }
}
