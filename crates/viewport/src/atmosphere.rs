//! The physical atmosphere's lookup tables (see `atmosphere.wgsl`): small
//! textures the terrain and sky shaders read for sunlight, sky colour, haze
//! and the light the sky casts.

use glam::Vec3;

/// Table sizes: transmittance, multiple scattering, sky view, irradiance.
const TRANSMITTANCE: (u32, u32) = (256, 64);
const MULTI: (u32, u32) = (32, 32);
const SKY_VIEW: (u32, u32) = (192, 108);
const IRRADIANCE: (u32, u32) = (32, 16);
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    sun_dir: [f32; 4],
    camera: [f32; 4],
}

struct Pass {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    size: (u32, u32),
}

impl Pass {
    fn run(&self, encoder: &mut wgpu::CommandEncoder, label: &str) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(self.size.0.div_ceil(8), self.size.1.div_ceil(8), 1);
    }
}

pub(crate) struct Atmosphere {
    pub transmittance: wgpu::TextureView,
    pub multi: wgpu::TextureView,
    pub sky_view: wgpu::TextureView,
    /// The aerosols' single scattering in the sky view, without its phase.
    pub sky_mie: wgpu::TextureView,
    pub irradiance: wgpu::TextureView,
    params: wgpu::Buffer,
    transmittance_pass: Pass,
    multi_pass: Pass,
    sky_view_pass: Pass,
    irradiance_pass: Pass,
    /// The aerosol density the first two tables were made for.
    made_for: Option<f32>,
    /// The parameters the last two were made for.
    view_for: Option<Params>,
}

impl Atmosphere {
    pub fn new(device: &wgpu::Device, sampler: &wgpu::Sampler) -> Self {
        let source = format!("{}\n{}", include_str!("atmosphere_common.wgsl"), include_str!("atmosphere.wgsl"));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("atmosphere"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let texture = |label, (w, h): (u32, u32)| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let transmittance = texture("atmosphere transmittance", TRANSMITTANCE);
        let multi = texture("atmosphere multiple scattering", MULTI);
        let sky_view = texture("atmosphere sky view", SKY_VIEW);
        let sky_mie = texture("atmosphere sky aerosols", SKY_VIEW);
        let irradiance = texture("atmosphere irradiance", IRRADIANCE);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("atmosphere params"),
            size: size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Each entry point's layout holds only the bindings it uses.
        let pass = |entry: &str, size, bindings: &[(u32, wgpu::BindingResource)]| {
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            let entries: Vec<wgpu::BindGroupEntry> = bindings
                .iter()
                .map(|(binding, resource)| wgpu::BindGroupEntry { binding: *binding, resource: resource.clone() })
                .collect();
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(entry),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            Pass { pipeline, bind_group, size }
        };
        let view = wgpu::BindingResource::TextureView;
        let uniform = params.as_entire_binding();
        let sampler = wgpu::BindingResource::Sampler(sampler);
        let transmittance_pass =
            pass("transmittance_cs", TRANSMITTANCE, &[(0, uniform.clone()), (1, view(&transmittance))]);
        let multi_pass = pass(
            "multi_cs",
            MULTI,
            &[(0, uniform.clone()), (2, view(&multi)), (5, view(&transmittance)), (8, sampler.clone())],
        );
        let sky_view_pass = pass(
            "sky_view_cs",
            SKY_VIEW,
            &[
                (0, uniform.clone()),
                (3, view(&sky_view)),
                (9, view(&sky_mie)),
                (5, view(&transmittance)),
                (6, view(&multi)),
                (8, sampler.clone()),
            ],
        );
        let irradiance_pass =
            pass(
                "irradiance_cs",
                IRRADIANCE,
                &[(0, uniform), (4, view(&irradiance)), (7, view(&sky_view)), (8, sampler), (10, view(&sky_mie))],
            );
        Self {
            transmittance,
            multi,
            sky_view,
            sky_mie,
            irradiance,
            params,
            transmittance_pass,
            multi_pass,
            sky_view_pass,
            irradiance_pass,
            made_for: None,
            view_for: None,
        }
    }

    /// Bring the tables up to date for the sun towards `sun`, a camera
    /// `camera_m` metres up and an aerosol density of `aerosols` (1 normal).
    pub fn update(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        sun: Vec3,
        camera_m: f32,
        aerosols: f32,
    ) {
        let params = Params {
            sun_dir: sun.extend(0.0).to_array(),
            // The sky barely changes over a few metres of camera height.
            camera: [(camera_m.max(0.0) / 10.0).round() * 0.01, aerosols, 0.0, 0.0],
        };
        if self.view_for == Some(params) {
            return;
        }
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        if self.made_for != Some(aerosols) {
            self.transmittance_pass.run(encoder, "atmosphere transmittance");
            self.multi_pass.run(encoder, "atmosphere multiple scattering");
            self.made_for = Some(aerosols);
        }
        self.sky_view_pass.run(encoder, "atmosphere sky view");
        self.irradiance_pass.run(encoder, "atmosphere irradiance");
        self.view_for = Some(params);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16(bits: u16) -> f32 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exp = ((bits >> 10) & 0x1f) as i32;
        let frac = (bits & 0x3ff) as f32;
        sign * match exp {
            0 => frac * 2f32.powi(-24),
            31 => f32::INFINITY,
            _ => (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
        }
    }

    /// The tables for the sun at `elevation_deg`, read back: (texture, its
    /// width) for irradiance.
    fn irradiance(elevation_deg: f32, aerosols: f32) -> Option<(Vec<[f32; 3]>, u32)> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).ok()?;
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let mut atmosphere = Atmosphere::new(&device, &sampler);
        let el = elevation_deg.to_radians();
        let mut encoder = device.create_command_encoder(&Default::default());
        atmosphere.update(&queue, &mut encoder, Vec3::new(el.cos(), el.sin(), 0.0), 0.0, aerosols);
        let (w, h) = IRRADIANCE;
        let row = (w * 8).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * h) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            atmosphere.irradiance.texture().as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        let data = buffer.slice(..).get_mapped_range().ok()?;
        let mut out = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let o = (y * row + x * 8) as usize;
                let c = |i: usize| f16(u16::from_le_bytes([data[o + i * 2], data[o + i * 2 + 1]]));
                out.push([c(0), c(1), c(2)]);
            }
        }
        Some((out, w))
    }

    #[test]
    fn sky_light_at_noon_is_a_fraction_of_the_sun_and_blue() {
        let Some((irr, w)) = irradiance(45.0, 1.0) else {
            eprintln!("no GPU: skipped");
            return;
        };
        // Top row: normals near straight up.
        let up = irr[(IRRADIANCE.1 - 1) as usize * w as usize + w as usize / 2];
        // Sunlight on level ground, per unit, is about sin(45°) × ~0.8.
        let sun = 45f32.to_radians().sin() * 0.8;
        eprintln!("sky irradiance up {up:?}, sun on level ground about {sun}");
        assert!(up[2] > up[0], "the sky light is blue");
        let luminance = 0.2126 * up[0] + 0.7152 * up[1] + 0.0722 * up[2];
        assert!((0.05..0.3).contains(&(luminance / sun)), "sky to sun {}", luminance / sun);
    }
}
