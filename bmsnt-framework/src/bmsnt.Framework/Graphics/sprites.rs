//! Sprite batcher: one instanced draw for the whole UI.
//!
//! - Instanced quads (no vertex buffer: corners from vertex_index) sampled
//!   from a small baked atlas (white patch + anti-aliased rounded corners).
//! - "Gradient" mode computes a vertical color mix per pixel with dithering
//!   in the fragment shader (no CPU gradient strips).
//! - Instance data lives in a host-visible ring buffer: one slot per frame
//!   in flight, same scheme as the text vertex ring in renderer.rs.

use anyhow::{anyhow, Result};
use std::ffi::c_void;
use std::ptr;

use ash::vk;

use super::vulkan::device::GfxContext;
use super::vulkan::device::Retained;
use super::vulkan::renderer::{check_region_index, unmap_if_present};

/// per-frame instance limit
pub const MAX_INSTANCES: usize = 4096;
/// 20 f32 per instance (5 vec4 attributes)
const INSTANCE_F32: usize = 20;
const INSTANCE_BYTES: usize = INSTANCE_F32 * 4;
const ATLAS_SIZE: u32 = 512;

/// atlas rects of pre-baked rounded-corner sprites: (x0, y0, x1, y1, radius);
/// boxes are 64x64, stretchable (corners distort on big aspect deltas — fine
/// for now, 9-slice comes with the widget stage)
const ROUNDED_SPRITES: [(f32, f32, f32, f32, u32); 3] = [
    (16.0, 0.0, 80.0, 64.0, 6),
    (96.0, 0.0, 160.0, 64.0, 12),
    (176.0, 0.0, 240.0, 64.0, 24),
];
/// white patch uv: inset by half a texel so LINEAR filtering never mixes
/// with the transparent border of the atlas
const WHITE_UV: [f32; 4] = [
    0.5 / ATLAS_SIZE as f32,
    0.5 / ATLAS_SIZE as f32,
    3.5 / ATLAS_SIZE as f32,
    3.5 / ATLAS_SIZE as f32,
];

/// one contiguous run of instances sharing a scissor rect (framebuffer px);
/// sections let the test browser clip the "game window" separately from UI
struct Section {
    first_instance: u32,
    count: u32,
    sc: [f32; 4], // x, y, w, h in framebuffer pixels
}

/// CPU-side instance list; uploaded per ring slot.
pub struct SpriteBatcher {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    desc_layout: vk::DescriptorSetLayout,
    desc_pool: vk::DescriptorPool,
    /// one descriptor set per swapchain image: set i binds the atlas +
    /// sampler and the time UBO region of image i (offset i * TIME_STRIDE)
    desc_sets: Vec<vk::DescriptorSet>,
    /// per-image frame-time uniform (16 B per image, HOST_VISIBLE, mapped)
    time_buf: vk::Buffer,
    time_mem: vk::DeviceMemory,
    time_map: *mut u8,
    time_regions: usize,
    atlas_img: vk::Image,
    atlas_mem: vk::DeviceMemory,
    atlas_view: vk::ImageView,
    sampler: vk::Sampler,
    inst_buf: vk::Buffer,
    inst_mem: vk::DeviceMemory,
    inst_map: *mut u8,
    /// number of per-image regions the instance allocation covers
    inst_regions: usize,
    /// allocation size in bytes (bounds-check base for region ranges)
    inst_buf_bytes: u64,
    instances: Vec<f32>,
    /// current scissor for pushed instances
    cur_section: Option<[f32; 4]>,
    sections: Vec<Section>,
}

/// Bytes of one per-image instance region.
const INSTANCE_REGION_BYTES: u64 = (MAX_INSTANCES * INSTANCE_BYTES) as u64;

/// Per-image time UBO region stride; 256 B keeps descriptor offsets aligned
/// with any minUniformBufferOffsetAlignment (spec minimum is 256).
const TIME_STRIDE: u64 = 256;

/// Allocate the host-visible per-image instance buffer: `regions` regions of
/// MAX_INSTANCES instances each, mapped for CPU writes.
///
/// # Safety
///
/// `device` must be valid; the returned buffer/memory must be unmapped,
/// destroyed and freed (in that order) before the device is destroyed.
unsafe fn alloc_instance_regions(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    regions: usize,
) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8, u64)> {
    let buf_size = INSTANCE_REGION_BYTES * regions as u64;
    let inst_buf = device
        .create_buffer(
            &vk::BufferCreateInfo {
                size: buf_size,
                usage: vk::BufferUsageFlags::VERTEX_BUFFER,
                sharing_mode: vk::SharingMode::EXCLUSIVE,
                ..Default::default()
            },
            None,
        )
        .map_err(|e| anyhow!("inst buf: {e:?}"))?;
    let fail_buf = |e: anyhow::Error| {
        unsafe { device.destroy_buffer(inst_buf, None) };
        e
    };
    let req = device.get_buffer_memory_requirements(inst_buf);
    let host_idx = (0..mem_props.memory_type_count)
        .find(|i| {
            let t = mem_props.memory_types[*i as usize];
            req.memory_type_bits & (1 << i) != 0
                && t.property_flags.contains(
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
        })
        .ok_or_else(|| fail_buf(anyhow!("host visible memory type")))?;
    let inst_mem = device
        .allocate_memory(
            &vk::MemoryAllocateInfo {
                allocation_size: req.size,
                memory_type_index: host_idx,
                ..Default::default()
            },
            None,
        )
        .map_err(|e| fail_buf(anyhow!("inst mem: {e:?}")))?;
    let fail_all = |e: anyhow::Error| {
        // buffer must be destroyed before its bound memory is freed
        unsafe { device.destroy_buffer(inst_buf, None) };
        unsafe { device.free_memory(inst_mem, None) };
        e
    };
    device
        .bind_buffer_memory(inst_buf, inst_mem, 0)
        .map_err(|e| fail_all(anyhow!("bind inst: {e:?}")))?;
    let inst_map = device
        .map_memory(inst_mem, 0, buf_size, vk::MemoryMapFlags::empty())
        .map_err(|e| fail_all(anyhow!("map inst: {e:?}")))? as *mut u8;
    Ok((inst_buf, inst_mem, inst_map, buf_size))
}

/// Validate that appending `add_f32` floats keeps the composed instance
/// list within MAX_INSTANCES. Shared by push_cached; pure, unit-testable.
pub(crate) fn check_cached_capacity(existing_f32: usize, add_f32: usize) -> Result<()> {
    if add_f32 % INSTANCE_F32 != 0 {
        return Err(anyhow!(
            "cached instance data not a multiple of the instance stride"
        ));
    }
    let total = existing_f32
        .checked_add(add_f32)
        .ok_or_else(|| anyhow!("instance list size overflow"))?;
    if total > MAX_INSTANCES * INSTANCE_F32 {
        return Err(anyhow!(
            "sprite batch overflow: {} + {} instances exceeds MAX_INSTANCES {}",
            existing_f32 / INSTANCE_F32,
            add_f32 / INSTANCE_F32,
            MAX_INSTANCES
        ));
    }
    Ok(())
}

/// Validate one sprite section against the instance limit and the number
/// of instances actually uploaded for the image being drawn. Checked
/// arithmetic: never trusts stale or malformed section metadata.
fn validate_section(first: usize, count: usize, uploaded: usize) -> Result<()> {
    let end = first
        .checked_add(count)
        .ok_or_else(|| anyhow!("sprite section [{first}+{count}] overflows usize"))?;
    if end > MAX_INSTANCES {
        return Err(anyhow!(
            "sprite section [{first}+{count}] exceeds MAX_INSTANCES {MAX_INSTANCES}"
        ));
    }
    if end > uploaded {
        return Err(anyhow!(
            "sprite section [{first}+{count}] exceeds the {uploaded} uploaded instances"
        ));
    }
    Ok(())
}

impl SpriteBatcher {
    /// Everything that does not depend on the current scene. `region_count`
    /// must cover the ACTUAL swapchain image count; it can be grown later
    /// via ensure_region_capacity().
    ///
    /// # Safety
    ///
    /// Creates Vulkan buffers/memory and maps them; `ctx` must be a valid
    /// initialized GfxContext.
    pub unsafe fn new(ctx: &GfxContext, region_count: usize) -> Result<Self> {
        // Build into a null-initialised batcher: every created object is owned
        // by the struct, so a failure at any step releases the partial result
        // through `destroy()` instead of leaking the atlas, view, sampler,
        // descriptor pool and buffers (the previous version lost all of them
        // when a later step failed).
        let mut sb = Self::empty();
        if let Err(e) = unsafe { sb.build(ctx, region_count) } {
            unsafe { sb.destroy(ctx.device()) };
            return Err(e);
        }
        Ok(sb)
    }

    /// All-null value: destroying it does nothing (Vulkan ignores null handles).
    pub fn empty() -> Self {
        Self {
            pipeline: vk::Pipeline::null(),
            layout: vk::PipelineLayout::null(),
            desc_layout: vk::DescriptorSetLayout::null(),
            desc_pool: vk::DescriptorPool::null(),
            desc_sets: Vec::new(),
            time_buf: vk::Buffer::null(),
            time_mem: vk::DeviceMemory::null(),
            time_map: ptr::null_mut(),
            time_regions: 0,
            atlas_img: vk::Image::null(),
            atlas_mem: vk::DeviceMemory::null(),
            atlas_view: vk::ImageView::null(),
            sampler: vk::Sampler::null(),
            inst_buf: vk::Buffer::null(),
            inst_mem: vk::DeviceMemory::null(),
            inst_map: ptr::null_mut(),
            inst_regions: 0,
            inst_buf_bytes: 0,
            instances: Vec::new(),
            cur_section: None,
            sections: Vec::new(),
        }
    }

    /// Fill a fresh, empty batcher; `destroy()` releases whatever it created
    /// if this returns an error.
    unsafe fn build(&mut self, ctx: &GfxContext, region_count: usize) -> Result<()> {
        let device = ctx.device();

        // --- bake the atlas (CPU, in memory; no image crate needed) ---
        let pixels = bake_atlas();

        // --- atlas image (device local) ---
        let img_info = vk::ImageCreateInfo {
            image_type: vk::ImageType::TYPE_2D,
            format: vk::Format::R8G8B8A8_UNORM,
            extent: vk::Extent3D {
                width: ATLAS_SIZE,
                height: ATLAS_SIZE,
                depth: 1,
            },
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            tiling: vk::ImageTiling::OPTIMAL,
            usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            sharing_mode: vk::SharingMode::EXCLUSIVE,
            initial_layout: vk::ImageLayout::UNDEFINED,
            ..Default::default()
        };
        self.atlas_img = device
            .create_image(&img_info, None)
            .map_err(|e| anyhow!("atlas image: {e:?}"))?;
        let img_req = device.get_image_memory_requirements(self.atlas_img);
        let mem_props = ctx
            .instance()
            .get_physical_device_memory_properties(ctx.pdevice);
        let dev_local = (0..mem_props.memory_type_count)
            .find(|i| {
                let t = mem_props.memory_types[*i as usize];
                img_req.memory_type_bits & (1 << i) != 0
                    && t.property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .ok_or_else(|| anyhow!("device local memory type"))? as u32;
        self.atlas_mem = device
            .allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: img_req.size,
                    memory_type_index: dev_local,
                    ..Default::default()
                },
                None,
            )
            .map_err(|e| anyhow!("atlas mem: {e:?}"))?;
        device
            .bind_image_memory(self.atlas_img, self.atlas_mem, 0)
            .map_err(|e| anyhow!("bind atlas: {e:?}"))?;

        // --- staging buffer + upload with a one-time command buffer ---
        let byte_size = pixels.len() as u64;
        let mut scratch = Scratch::new(device);
        {
            let buf_info = vk::BufferCreateInfo {
                size: byte_size,
                usage: vk::BufferUsageFlags::TRANSFER_SRC,
                sharing_mode: vk::SharingMode::EXCLUSIVE,
                ..Default::default()
            };
            let buf = device
                .create_buffer(&buf_info, None)
                .map_err(|e| anyhow!("staging: {e:?}"))?;
            let fail_buf = |e: anyhow::Error| {
                unsafe { device.destroy_buffer(buf, None) };
                e
            };
            let req = device.get_buffer_memory_requirements(buf);
            let host_idx = (0..mem_props.memory_type_count)
                .find(|i| {
                    let t = mem_props.memory_types[*i as usize];
                    req.memory_type_bits & (1 << i) != 0
                        && t.property_flags.contains(
                            vk::MemoryPropertyFlags::HOST_VISIBLE
                                | vk::MemoryPropertyFlags::HOST_COHERENT,
                        )
                })
                .ok_or_else(|| fail_buf(anyhow!("host visible memory type")))?
                as u32;
            let mem = match device.allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: req.size,
                    memory_type_index: host_idx,
                    ..Default::default()
                },
                None,
            ) {
                Ok(m) => m,
                Err(e) => return Err(fail_buf(anyhow!("staging mem: {e:?}"))),
            };
            let fail_all = |e: anyhow::Error| {
                unsafe { device.destroy_buffer(buf, None) };
                unsafe { device.free_memory(mem, None) };
                e
            };
            device
                .bind_buffer_memory(buf, mem, 0)
                .map_err(|e| fail_all(anyhow!("bind staging: {e:?}")))?;
            let map = device
                .map_memory(mem, 0, byte_size, vk::MemoryMapFlags::empty())
                .map_err(|e| {
                    unsafe { device.destroy_buffer(buf, None) };
                    unsafe { device.free_memory(mem, None) };
                    anyhow!("map staging: {e:?}")
                })?;
            ptr::copy_nonoverlapping(pixels.as_ptr(), map as *mut u8, pixels.len());
            scratch.buf = Some(buf);
            scratch.mem = Some(mem);
        };

        // one-time command buffer: layout transitions + copy
        let cp_info = vk::CommandPoolCreateInfo {
            queue_family_index: ctx.queue_family,
            flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            ..Default::default()
        };
        let tmp_pool = device
            .create_command_pool(&cp_info, None)
            .map_err(|e| anyhow!("tmp cmd pool: {e:?}"))?;
        scratch.pool = Some(tmp_pool);
        let cb = device
            .allocate_command_buffers(&vk::CommandBufferAllocateInfo {
                command_pool: tmp_pool,
                level: vk::CommandBufferLevel::PRIMARY,
                command_buffer_count: 1,
                ..Default::default()
            })
            .map_err(|e| anyhow!("tmp cmd: {e:?}"))?[0];
        device
            .begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
            .map_err(|e| anyhow!("begin tmp cmd: {e:?}"))?;

        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let pre = vk::ImageMemoryBarrier {
            src_access_mask: vk::AccessFlags::empty(),
            dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
            old_layout: vk::ImageLayout::UNDEFINED,
            new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
            image: self.atlas_img,
            subresource_range: range,
            ..Default::default()
        };
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[pre],
        );
        let copy = vk::BufferImageCopy {
            buffer_offset: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            image_extent: vk::Extent3D {
                width: ATLAS_SIZE,
                height: ATLAS_SIZE,
                depth: 1,
            },
            ..Default::default()
        };
        device.cmd_copy_buffer_to_image(
            cb,
            scratch.buf.unwrap_or(vk::Buffer::null()),
            self.atlas_img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[copy],
        );
        let post = vk::ImageMemoryBarrier {
            src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
            dst_access_mask: vk::AccessFlags::SHADER_READ,
            old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
            image: self.atlas_img,
            subresource_range: range,
            ..Default::default()
        };
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[post],
        );
        device
            .end_command_buffer(cb)
            .map_err(|e| anyhow!("end tmp cmd: {e:?}"))?;
        let upload_submit = vk::SubmitInfo {
            command_buffer_count: 1,
            p_command_buffers: &cb,
            ..Default::default()
        };
        device
            .queue_submit(ctx.queue, &[upload_submit], vk::Fence::null())
            .map_err(|e| anyhow!("submit upload: {e:?}"))?;
        match device.device_wait_idle() {
            Ok(()) => {}
            // the spec treats DEVICE_LOST as success for "is this in use"
            Err(vk::Result::ERROR_DEVICE_LOST) => {}
            // any other result leaves completion unconfirmed: the upload buffers
            // (VUID-vkDestroyBuffer-buffer-00922) so they are parked on the
            // context and freed right before the device
            Err(other) => {
                crate::elog!("sprite upload: wait idle {other:?}; scratch parked");
                if let (Some(b), Some(m)) = (scratch.buf.take(), scratch.mem.take()) {
                    ctx.retain(Retained::Buffer(b, m, true));
                }
                if let Some(p) = scratch.pool.take() {
                    ctx.retain(Retained::CommandPool(p));
                }
                return Err(anyhow!("sprite upload idle: {other:?}"));
            }
        }

        if let (Some(b), Some(m)) = (scratch.buf.take(), scratch.mem.take()) {
            device.unmap_memory(m);
            device.destroy_buffer(b, None);
            device.free_memory(m, None);
        }
        if let Some(p) = scratch.pool.take() {
            device.destroy_command_pool(p, None);
        }

        // --- image view + sampler + descriptor ---
        self.atlas_view = device
            .create_image_view(
                &vk::ImageViewCreateInfo {
                    image: self.atlas_img,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: vk::Format::R8G8B8A8_UNORM,
                    subresource_range: range,
                    ..Default::default()
                },
                None,
            )
            .map_err(|e| anyhow!("atlas view: {e:?}"))?;
        self.sampler = device
            .create_sampler(
                &vk::SamplerCreateInfo {
                    mag_filter: vk::Filter::LINEAR,
                    min_filter: vk::Filter::LINEAR,
                    mipmap_mode: vk::SamplerMipmapMode::NEAREST,
                    address_mode_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                    address_mode_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                    address_mode_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                    min_lod: 0.0,
                    max_lod: 0.0,
                    ..Default::default()
                },
                None,
            )
            .map_err(|e| anyhow!("sampler: {e:?}"))?;
        // --- descriptor layout, pool, set ---
        // ONE set with two bindings, exactly as the WGSL declares them
        // (texture @0, sampler @1 in group 0): VK_LAYER_KHRONOS_validation
        // confirms this matches the compiled SPIR-V; a COMBINED_IMAGE_SAMPLER
        // here leaves the shader's sampler unbound and every textured sprite
        // invisible.
        let b_image = vk::DescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: vk::DescriptorType::SAMPLED_IMAGE,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::FRAGMENT,
            ..Default::default()
        };
        let b_sampler = vk::DescriptorSetLayoutBinding {
            binding: 1,
            descriptor_type: vk::DescriptorType::SAMPLER,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::FRAGMENT,
            ..Default::default()
        };
        // per-image frame-time uniform (animated sprites, WGSL binding 2)
        let b_time = vk::DescriptorSetLayoutBinding {
            binding: 2,
            descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::VERTEX,
            ..Default::default()
        };
        let bindings = [b_image, b_sampler, b_time];
        self.desc_layout = device
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo {
                    binding_count: bindings.len() as u32,
                    p_bindings: bindings.as_ptr(),
                    ..Default::default()
                },
                None,
            )
            .map_err(|e| anyhow!("desc layout: {e:?}"))?;
        self.desc_pool = device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo {
                    max_sets: region_count as u32,
                    pool_size_count: 3,
                    p_pool_sizes: [
                        vk::DescriptorPoolSize {
                            ty: vk::DescriptorType::SAMPLED_IMAGE,
                            descriptor_count: region_count as u32,
                        },
                        vk::DescriptorPoolSize {
                            ty: vk::DescriptorType::SAMPLER,
                            descriptor_count: region_count as u32,
                        },
                        vk::DescriptorPoolSize {
                            ty: vk::DescriptorType::UNIFORM_BUFFER,
                            descriptor_count: region_count as u32,
                        },
                    ]
                    .as_ptr(),
                    ..Default::default()
                },
                None,
            )
            .map_err(|e| anyhow!("desc pool: {e:?}"))?;
        let set_layouts: Vec<vk::DescriptorSetLayout> = vec![self.desc_layout; region_count];
        self.desc_sets = device
            .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo {
                descriptor_pool: self.desc_pool,
                descriptor_set_count: region_count as u32,
                p_set_layouts: set_layouts.as_ptr(),
                ..Default::default()
            })
            .map_err(|e| anyhow!("desc sets: {e:?}"))?;
        // one mapped time region per image; stride = 256 B keeps every
        // descriptor offset aligned with minUniformBufferOffsetAlignment
        let time_buf_size = TIME_STRIDE * region_count as u64;
        self.time_buf = device
            .create_buffer(
                &vk::BufferCreateInfo {
                    size: time_buf_size,
                    usage: vk::BufferUsageFlags::UNIFORM_BUFFER,
                    sharing_mode: vk::SharingMode::EXCLUSIVE,
                    ..Default::default()
                },
                None,
            )
            .map_err(|e| anyhow!("time buf: {e:?}"))?;
        let time_req = device.get_buffer_memory_requirements(self.time_buf);
        let time_mem_idx = (0..mem_props.memory_type_count)
            .find(|i| {
                let ty = mem_props.memory_types[*i as usize];
                time_req.memory_type_bits & (1 << i) != 0
                    && ty.property_flags.contains(
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )
            })
            .ok_or_else(|| anyhow!("time buf: no host visible memory type"))?;
        self.time_mem = device
            .allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: time_req.size,
                    memory_type_index: time_mem_idx,
                    ..Default::default()
                },
                None,
            )
            .map_err(|e| anyhow!("time mem: {e:?}"))?;
        device
            .bind_buffer_memory(self.time_buf, self.time_mem, 0)
            .map_err(|e| anyhow!("bind time buf: {e:?}"))?;
        self.time_map = device
            .map_memory(self.time_mem, 0, time_buf_size, vk::MemoryMapFlags::empty())
            .map_err(|e| anyhow!("map time buf: {e:?}"))? as *mut u8;
        self.time_regions = region_count;
        write_set_bindings(
            device,
            &self.desc_sets,
            self.atlas_view,
            self.sampler,
            self.time_buf,
            region_count,
        );

        // --- pipeline layout ---
        self.layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo {
                    set_layout_count: 1,
                    p_set_layouts: [self.desc_layout].as_ptr(),
                    ..Default::default()
                },
                None,
            )
            .map_err(|e| anyhow!("sprite layout: {e:?}"))?;

        // --- pipeline (same dynamic-rendering setup as the text pipeline) ---
        let spv: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sprite.spv"));
        let code = u32_slice(spv);
        let sm_info = vk::ShaderModuleCreateInfo {
            code_size: (code.len() * 4) as usize,
            p_code: code.as_ptr(),
            ..Default::default()
        };
        let sm = device
            .create_shader_module(&sm_info, None)
            .map_err(|e| anyhow!("sprite shader: {e:?}"))?;
        let entry = c"vs_main".as_ptr();
        let stages = [vk::PipelineShaderStageCreateInfo {
            stage: vk::ShaderStageFlags::VERTEX,
            module: sm,
            p_name: entry,
            ..Default::default()
        }];
        let frag_entry = c"fs_main".as_ptr();
        let stages = [
            stages[0],
            vk::PipelineShaderStageCreateInfo {
                stage: vk::ShaderStageFlags::FRAGMENT,
                module: sm,
                p_name: frag_entry,
                ..Default::default()
            },
        ];

        // instances only: corners come from vertex_index in the shader
        let inst_binding = vk::VertexInputBindingDescription {
            binding: 0,
            stride: INSTANCE_BYTES as u32,
            input_rate: vk::VertexInputRate::INSTANCE,
        };
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 16,
            },
            vk::VertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 32,
            },
            vk::VertexInputAttributeDescription {
                location: 3,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 48,
            },
            vk::VertexInputAttributeDescription {
                location: 4,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 64,
            },
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo {
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: &inst_binding,
            vertex_attribute_description_count: attrs.len() as u32,
            p_vertex_attribute_descriptions: attrs.as_ptr(),
            ..Default::default()
        };
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo {
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            ..Default::default()
        };
        let viewport_state = vk::PipelineViewportStateCreateInfo {
            viewport_count: 1,
            scissor_count: 1,
            ..Default::default()
        };
        let raster = vk::PipelineRasterizationStateCreateInfo {
            polygon_mode: vk::PolygonMode::FILL,
            cull_mode: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::COUNTER_CLOCKWISE,
            line_width: 1.0,
            ..Default::default()
        };
        let multisample = vk::PipelineMultisampleStateCreateInfo {
            rasterization_samples: vk::SampleCountFlags::TYPE_1,
            ..Default::default()
        };
        // straight-alpha blending for the AA edges of rounded sprites
        let blend_att = vk::PipelineColorBlendAttachmentState {
            blend_enable: vk::TRUE,
            src_color_blend_factor: vk::BlendFactor::SRC_ALPHA,
            dst_color_blend_factor: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            color_blend_op: vk::BlendOp::ADD,
            src_alpha_blend_factor: vk::BlendFactor::ONE,
            dst_alpha_blend_factor: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            alpha_blend_op: vk::BlendOp::ADD,
            color_write_mask: vk::ColorComponentFlags::RGBA,
        };
        let blend_state = vk::PipelineColorBlendStateCreateInfo {
            attachment_count: 1,
            p_attachments: &blend_att,
            ..Default::default()
        };
        let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state = vk::PipelineDynamicStateCreateInfo {
            dynamic_state_count: dynamic.len() as u32,
            p_dynamic_states: dynamic.as_ptr(),
            ..Default::default()
        };
        let mut rendering_create = vk::PipelineRenderingCreateInfo {
            color_attachment_count: 1,
            p_color_attachment_formats: &vk::Format::B8G8R8A8_UNORM,
            ..Default::default()
        };
        let pipeline_info = vk::GraphicsPipelineCreateInfo {
            stage_count: stages.len() as u32,
            p_stages: stages.as_ptr(),
            p_vertex_input_state: &vertex_input,
            p_input_assembly_state: &input_assembly,
            p_viewport_state: &viewport_state,
            p_rasterization_state: &raster,
            p_multisample_state: &multisample,
            p_color_blend_state: &blend_state,
            p_dynamic_state: &dynamic_state,
            layout: self.layout,
            p_next: &mut rendering_create as *mut _ as *const c_void,
            ..Default::default()
        };
        let pipelines = match device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            &[pipeline_info],
            None,
        ) {
            Ok(p) => p,
            Err((_, e)) => {
                device.destroy_shader_module(sm, None);
                return Err(anyhow!("sprite pipeline: {e:?}"));
            }
        };
        self.pipeline = pipelines[0];
        device.destroy_shader_module(sm, None);

        // --- instance ring buffer (host visible, one region per image) ---
        let (inst_buf, inst_mem, inst_map, inst_buf_bytes) =
            unsafe { alloc_instance_regions(device, &mem_props, region_count)? };
        self.inst_buf = inst_buf;
        self.inst_mem = inst_mem;
        self.inst_map = inst_map;
        self.inst_regions = region_count;
        self.inst_buf_bytes = inst_buf_bytes;
        Ok(())
    }

    // --- CPU-side batching ---

    /// Clear the instance list. Call once per frame.
    #[hotpath::measure]
    pub fn begin(&mut self) {
        self.instances.clear();
        self.sections.clear();
        self.cur_section = None;
    }

    /// Snapshot of all instances pushed so far (cache a static UI layer).
    /// Scissor sections queued for this frame: a steady frame must not add
    /// any beyond what the first frame of the same shape queued.
    pub fn section_count(&self) -> usize {
        self.sections.len()
    }

    /// Capacity of the section list: like the instance buffer, it may only
    /// grow while the frame shape is still changing.
    pub fn section_capacity(&self) -> usize {
        self.sections.capacity()
    }

    /// Capacity of the instance buffer, for the "no growth on a steady frame"
    /// checks: bytes can be reallocated only while this is still rising.
    pub fn instance_capacity(&self) -> usize {
        self.instances.capacity()
    }

    pub fn instances(&self) -> &[f32] {
        &self.instances
    }

    /// Push pre-built instances that all share one scissor rect; restores
    /// them as a single section (used to re-apply a cached UI layer without
    /// rebuilding its geometry). Errors instead of exceeding MAX_INSTANCES.
    pub fn push_cached(&mut self, data: &[f32], sc: [f32; 4]) -> Result<()> {
        check_cached_capacity(self.instances.len(), data.len())?;
        if data.is_empty() {
            return Ok(());
        }
        let first = (self.instances.len() / INSTANCE_F32) as u32;
        self.instances.extend_from_slice(data);
        self.sections.push(Section {
            first_instance: first,
            count: (data.len() / INSTANCE_F32) as u32,
            sc,
        });
        Ok(())
    }

    /// Set the scissor rect (framebuffer pixels) for subsequent sprites.
    /// Pushing with a new rect starts a new section (one extra draw call).
    pub fn begin_section(&mut self, x: f32, y: f32, w: f32, h: f32) {
        self.cur_section = Some([x, y, w, h]);
    }

    fn push(&mut self, data: [f32; INSTANCE_F32]) {
        assert!(
            self.instances.len() / INSTANCE_F32 < MAX_INSTANCES,
            "sprite batch overflow ({} instances max)",
            MAX_INSTANCES
        );
        let idx = self.instances.len() / INSTANCE_F32;
        let cur = self.cur_section.unwrap_or([0.0, 0.0, f32::MAX, f32::MAX]);
        match self.sections.last_mut() {
            Some(s) if s.sc == cur => s.count += 1,
            _ => self.sections.push(Section {
                first_instance: idx as u32,
                count: 1,
                sc: cur,
            }),
        }
        self.instances.extend_from_slice(&data);
    }

    /// Textured sprite from an explicit atlas rect.
    pub fn sprite(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        uv: [f32; 4],
        color: (f32, f32, f32, f32),
        res: (f32, f32),
    ) {
        self.push([
            x, y, w, h, uv[0], uv[1], uv[2], uv[3], color.0, color.1, color.2, color.3, 0.0, 0.0,
            0.0, 0.0, 0.0, res.0, res.1, 0.0,
        ]);
    }

    /// Solid tinted rectangle (white atlas patch, sharp edges).
    pub fn solid(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        color: (f32, f32, f32),
        res: (f32, f32),
    ) {
        self.sprite(x, y, w, h, WHITE_UV, (color.0, color.1, color.2, 1.0), res);
    }

    /// Solid rectangle with explicit alpha.
    ///
    /// The pipeline blends straight alpha, so a partially covered pixel can be
    /// drawn as one: a CPU rasteriser only has to hand over its coverage instead
    /// of supersampling into a texture.
    pub fn solid_alpha(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        color: (f32, f32, f32),
        alpha: f32,
        res: (f32, f32),
    ) {
        self.sprite(
            x,
            y,
            w,
            h,
            WHITE_UV,
            (color.0, color.1, color.2, alpha.clamp(0.0, 1.0)),
            res,
        );
    }

    /// Rounded rectangle; `radius_idx` selects a pre-baked corner radius.
    pub fn rounded(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius_idx: usize,
        color: (f32, f32, f32),
        res: (f32, f32),
    ) {
        let sp = ROUNDED_SPRITES[radius_idx % ROUNDED_SPRITES.len()];
        let uv = [
            sp.0 / ATLAS_SIZE as f32,
            sp.1 / ATLAS_SIZE as f32,
            sp.2 / ATLAS_SIZE as f32,
            sp.3 / ATLAS_SIZE as f32,
        ];
        self.sprite(x, y, w, h, uv, (color.0, color.1, color.2, 1.0), res);
    }

    /// Full-height vertical gradient with shader-side dithering.
    pub fn gradient(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        top: (f32, f32, f32),
        bottom: (f32, f32, f32),
        res: (f32, f32),
    ) {
        self.push([
            x, y, w, h, 0.0, 0.0, 0.0, 1.0, top.0, top.1, top.2, 1.0, bottom.0, bottom.1, bottom.2,
            1.0, 1.0, res.0, res.1, 0.0,
        ]);
    }

    // --- GPU side ---

    /// Write the current composed instance list into `img_idx`'s mapped
    /// region.
    ///
    /// # Safety
    ///
    /// The image fence for `img_idx` must have been waited on first
    /// (ensure_image_idle): the image owns its command buffer — the only
    /// GPU consumer of this region — and all its submissions are complete.
    pub unsafe fn upload_region(&mut self, img_idx: usize) -> Result<()> {
        if self.instances.len() > MAX_INSTANCES * INSTANCE_F32 {
            return Err(anyhow!(
                "upload_region(img {img_idx}): instance list {} exceeds MAX_INSTANCES {}",
                self.instances.len() / INSTANCE_F32,
                MAX_INSTANCES
            ));
        }
        check_region_index(
            img_idx,
            self.inst_regions,
            INSTANCE_REGION_BYTES,
            self.inst_buf_bytes,
        )
        .map_err(|e| anyhow!("upload_region(img {img_idx}): {e:#}"))?;
        let n = self.instances.len() / INSTANCE_F32;
        let base = self.inst_map.add(img_idx * MAX_INSTANCES * INSTANCE_BYTES);
        if n > 0 {
            let src = self.instances.as_ptr() as *const u8;
            let len = n * INSTANCE_BYTES;
            ptr::copy_nonoverlapping(src, base, len);
        }
        Ok(())
    }

    /// Write the frame time (seconds) into image `img_idx`'s time region.
    /// Animated instances (mode 2) wobble from this value in the vertex
    /// shader, so one 4-byte write replaces the whole per-frame instance
    /// re-upload. Coherent mapped memory: visible to the next submit.
    ///
    /// # Safety
    ///
    /// `img_idx` must be inside the mapped region count; the write races
    /// only with this image's own CB execution, which the caller ordered
    /// via ensure_image_idle before overwriting any of this image's data.
    pub unsafe fn set_time(&mut self, img_idx: usize, t_secs: f32) {
        if img_idx >= self.time_regions {
            return;
        }
        let base = self.time_map.add(img_idx * TIME_STRIDE as usize);
        (base as *mut f32).write(t_secs);
    }

    /// Animated sprite: like [`Self::sprite`], but the instance is drawn in
    /// "animated" mode (params.x = 2) and `seed` (params.w) drives a GPU-side
    /// wobble from the per-image frame-time uniform. The CPU never updates
    /// the position again — motion happens entirely in the vertex shader.
    #[allow(clippy::too_many_arguments)]
    pub fn sprite_animated(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        uv: [f32; 4],
        color: (f32, f32, f32, f32),
        res: (f32, f32),
        seed: f32,
    ) {
        self.push([
            x, y, w, h, uv[0], uv[1], uv[2], uv[3], color.0, color.1, color.2, color.3, 0.0, 0.0,
            0.0, 0.0, 2.0, res.0, res.1, seed,
        ]);
    }

    /// Bind the sprite pipeline and draw all sections of this image's
    /// region, setting each section's scissor. Must be called inside an
    /// active rendering scope (viewport must already be set).
    ///
    /// # Safety
    ///
    /// Active rendering scope required; the image fence for `img_idx` must
    /// have been waited on (the region is the image's exclusively).
    pub unsafe fn draw(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        img_idx: usize,
    ) -> Result<()> {
        check_region_index(
            img_idx,
            self.inst_regions,
            INSTANCE_REGION_BYTES,
            self.inst_buf_bytes,
        )?;
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
        device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            self.layout,
            0,
            &[self.desc_sets[img_idx]],
            &[],
        );
        // the composed list was uploaded to this image's region this frame;
        // every section must lie inside the limit and that uploaded content
        let uploaded = self.instances.len() / INSTANCE_F32;
        for s in &self.sections {
            validate_section(s.first_instance as usize, s.count as usize, uploaded)?;
            let off = vk::Offset2D {
                x: s.sc[0].max(0.0) as i32,
                y: s.sc[1].max(0.0) as i32,
            };
            let ext = vk::Extent2D {
                width: (s.sc[2].max(0.0).min(8192.0)) as u32,
                height: (s.sc[3].max(0.0).min(8192.0)) as u32,
            };
            device.cmd_set_scissor(
                cmd,
                0,
                &[vk::Rect2D {
                    offset: off,
                    extent: ext,
                }],
            );
            // address the section through the bind offset: this image's
            // instances live at img_idx * MAX_INSTANCES within the shared
            // buffer; checked range math, before any bind/draw
            let byte_off =
                ((img_idx * MAX_INSTANCES + s.first_instance as usize) * INSTANCE_BYTES) as u64;
            let byte_end = byte_off + (s.count as u64) * INSTANCE_BYTES as u64;
            let region_end = (img_idx as u64 + 1) * MAX_INSTANCES as u64 * INSTANCE_BYTES as u64;
            if byte_end > region_end {
                return Err(anyhow!(
                    "sprite section [{}, {}) exceeds image {} region bounds",
                    s.first_instance,
                    s.first_instance as usize + s.count as usize,
                    img_idx
                ));
            }
            let byte_off = byte_off as vk::DeviceSize;
            device.cmd_bind_vertex_buffers(cmd, 0, &[self.inst_buf], &[byte_off]);
            device.cmd_draw(cmd, 6, s.count, 0, 0);
        }
        Ok(())
    }

    /// Number of per-image instance regions the mapped allocation covers.
    pub fn instance_region_capacity(&self) -> usize {
        self.inst_regions
    }

    /// Grow the instance region allocation to cover `image_count` regions.
    ///
    /// # Safety
    ///
    /// No GPU work may reference the old buffer: call only with the device
    /// idle (swapchain recreation path) or on a freshly rebuilt device.
    pub unsafe fn ensure_region_capacity(
        &mut self,
        ctx: &GfxContext,
        image_count: usize,
    ) -> Result<()> {
        if image_count <= self.inst_regions && image_count <= self.time_regions {
            return Ok(());
        }
        crate::elog!(
            "instance regions: {} -> {} (actual swapchain images)",
            self.inst_regions,
            image_count
        );
        let device = ctx.device();
        let mem_props = ctx
            .instance()
            .get_physical_device_memory_properties(ctx.pdevice);
        // --- build the WHOLE replacement first: instance regions, time UBO,
        // descriptor pool and sets. The old generation stays intact until every
        // new object exists, so a failure at any step leaves the batcher
        // exactly as it was instead of half-grown ---
        let (new_inst_buf, new_inst_mem, new_inst_map, new_inst_bytes) =
            unsafe { alloc_instance_regions(device, &mem_props, image_count)? };
        let (new_time_buf, new_time_mem, new_time_map) =
            match unsafe { alloc_time_buffer(device, &mem_props, image_count) } {
                Ok(t) => t,
                Err(e) => {
                    unsafe { destroy_mapped_buffer(device, new_inst_buf, new_inst_mem) };
                    return Err(e);
                }
            };
        let new_pool = match device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo {
                max_sets: image_count as u32,
                pool_size_count: 3,
                p_pool_sizes: [
                    vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::SAMPLED_IMAGE,
                        descriptor_count: image_count as u32,
                    },
                    vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::SAMPLER,
                        descriptor_count: image_count as u32,
                    },
                    vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::UNIFORM_BUFFER,
                        descriptor_count: image_count as u32,
                    },
                ]
                .as_ptr(),
                ..Default::default()
            },
            None,
        ) {
            Ok(p) => p,
            Err(e) => {
                unsafe { destroy_mapped_buffer(device, new_time_buf, new_time_mem) };
                unsafe { destroy_mapped_buffer(device, new_inst_buf, new_inst_mem) };
                return Err(anyhow!("recreate desc pool: {e:?}"));
            }
        };
        let set_layouts: Vec<vk::DescriptorSetLayout> = vec![self.desc_layout; image_count];
        let new_sets = match device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo {
            descriptor_pool: new_pool,
            descriptor_set_count: image_count as u32,
            p_set_layouts: set_layouts.as_ptr(),
            ..Default::default()
        }) {
            Ok(s) => s.to_vec(),
            Err(e) => {
                unsafe { device.destroy_descriptor_pool(new_pool, None) };
                unsafe { destroy_mapped_buffer(device, new_time_buf, new_time_mem) };
                unsafe { destroy_mapped_buffer(device, new_inst_buf, new_inst_mem) };
                return Err(anyhow!("reallocate desc sets: {e:?}"));
            }
        };
        // all three bindings, not just the time UBO: a reallocated set has
        // nothing written yet
        unsafe {
            write_set_bindings(
                device,
                &new_sets,
                self.atlas_view,
                self.sampler,
                new_time_buf,
                image_count,
            )
        };

        // --- replacement complete: retire the old generation and swap in the
        // new one. Nothing below can fail. ---
        unsafe { destroy_mapped_buffer(device, self.inst_buf, self.inst_mem) };
        unsafe { destroy_mapped_buffer(device, self.time_buf, self.time_mem) };
        unsafe { device.destroy_descriptor_pool(self.desc_pool, None) };
        self.inst_buf = new_inst_buf;
        self.inst_mem = new_inst_mem;
        self.inst_map = new_inst_map;
        self.inst_regions = image_count;
        self.inst_buf_bytes = new_inst_bytes;
        self.time_buf = new_time_buf;
        self.time_mem = new_time_mem;
        self.time_map = new_time_map;
        self.time_regions = image_count;
        self.desc_pool = new_pool;
        self.desc_sets = new_sets;
        Ok(())
    }

    pub unsafe fn destroy(&self, device: &ash::Device) {
        // unmap, then destroy the buffer (releases the memory binding), then free.
        // The unmaps are guarded: an inert ("empty") batcher holds null handles
        // and vkUnmapMemory does not accept VK_NULL_HANDLE.
        unmap_if_present(device, self.inst_mem);
        device.destroy_buffer(self.inst_buf, None);
        device.free_memory(self.inst_mem, None);
        unmap_if_present(device, self.time_mem);
        device.destroy_buffer(self.time_buf, None);
        device.free_memory(self.time_mem, None);
        device.destroy_descriptor_pool(self.desc_pool, None);
        device.destroy_descriptor_set_layout(self.desc_layout, None);
        device.destroy_sampler(self.sampler, None);
        device.destroy_image_view(self.atlas_view, None);
        device.destroy_image(self.atlas_img, None);
        device.free_memory(self.atlas_mem, None);
        device.destroy_pipeline(self.pipeline, None);
        device.destroy_pipeline_layout(self.layout, None);
    }
}

/// HOST_VISIBLE|HOST_COHERENT uniform buffer holding one mapped time region
/// per swapchain image; the descriptor writes are done by the caller against
/// the set generation it is building.
unsafe fn alloc_time_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    image_count: usize,
) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8)> {
    // stride = 256 B keeps every descriptor offset aligned with
    // minUniformBufferOffsetAlignment
    let size = TIME_STRIDE * image_count as u64;
    let buf = device
        .create_buffer(
            &vk::BufferCreateInfo {
                size,
                usage: vk::BufferUsageFlags::UNIFORM_BUFFER,
                sharing_mode: vk::SharingMode::EXCLUSIVE,
                ..Default::default()
            },
            None,
        )
        .map_err(|e| anyhow!("time buf: {e:?}"))?;
    let fail_buf = |e: anyhow::Error| {
        unsafe { device.destroy_buffer(buf, None) };
        e
    };
    let req = device.get_buffer_memory_requirements(buf);
    let mem_idx = (0..mem_props.memory_type_count)
        .find(|i| {
            let ty = mem_props.memory_types[*i as usize];
            req.memory_type_bits & (1 << i) != 0
                && ty.property_flags.contains(
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
        })
        .ok_or_else(|| fail_buf(anyhow!("time buf: no host visible memory type")))?;
    let mem = match device.allocate_memory(
        &vk::MemoryAllocateInfo {
            allocation_size: req.size,
            memory_type_index: mem_idx,
            ..Default::default()
        },
        None,
    ) {
        Ok(m) => m,
        Err(e) => return Err(fail_buf(anyhow!("time mem: {e:?}"))),
    };
    if let Err(e) = device.bind_buffer_memory(buf, mem, 0) {
        // the binding did not happen, so the two objects are independent;
        // buffer first anyway, matching every other teardown path
        unsafe { device.destroy_buffer(buf, None) };
        unsafe { device.free_memory(mem, None) };
        return Err(anyhow!("bind time buf: {e:?}"));
    }
    match device.map_memory(mem, 0, size, vk::MemoryMapFlags::empty()) {
        Ok(m) => Ok((buf, mem, m as *mut u8)),
        Err(e) => {
            // a bound buffer must be destroyed BEFORE the memory it is bound
            // to; no unmap: this mapping never succeeded
            unsafe { device.destroy_buffer(buf, None) };
            unsafe { device.free_memory(mem, None) };
            Err(anyhow!("map time buf: {e:?}"))
        }
    }
}

/// Release a persistently mapped buffer: unmap, destroy the buffer (which
/// releases the memory binding), then free the memory.
unsafe fn destroy_mapped_buffer(device: &ash::Device, buf: vk::Buffer, mem: vk::DeviceMemory) {
    unmap_if_present(device, mem);
    device.destroy_buffer(buf, None);
    device.free_memory(mem, None);
}

/// Write every binding the sprite pipeline samples — 0 atlas image, 1 sampler,
/// 2 per-image time UBO — for a freshly allocated set generation.
///
/// All of them, because a reallocated set starts out with nothing written:
/// writing only binding 2 leaves the atlas bindings undefined.
unsafe fn write_set_bindings(
    device: &ash::Device,
    sets: &[vk::DescriptorSet],
    atlas_view: vk::ImageView,
    sampler: vk::Sampler,
    time_buf: vk::Buffer,
    image_count: usize,
) {
    let tex_info = [vk::DescriptorImageInfo {
        image_view: atlas_view,
        image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        ..Default::default()
    }];
    let sampler_info = [vk::DescriptorImageInfo {
        sampler,
        ..Default::default()
    }];
    let time_infos: Vec<vk::DescriptorBufferInfo> = (0..image_count)
        .map(|i| vk::DescriptorBufferInfo {
            buffer: time_buf,
            offset: TIME_STRIDE * i as u64,
            range: 16,
        })
        .collect();
    let mut writes = Vec::with_capacity(image_count * 3);
    for i in 0..image_count {
        writes.push(vk::WriteDescriptorSet {
            dst_set: sets[i],
            dst_binding: 0,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::SAMPLED_IMAGE,
            p_image_info: tex_info.as_ptr(),
            ..Default::default()
        });
        writes.push(vk::WriteDescriptorSet {
            dst_set: sets[i],
            dst_binding: 1,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::SAMPLER,
            p_image_info: sampler_info.as_ptr(),
            ..Default::default()
        });
        writes.push(vk::WriteDescriptorSet {
            dst_set: sets[i],
            dst_binding: 2,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
            p_buffer_info: time_infos.as_ptr().add(i),
            ..Default::default()
        });
    }
    device.update_descriptor_sets(&writes, &[]);
}

/// Staging buffer + temporary command pool used only while the atlas is
/// uploaded; whatever is still owned when it goes out of scope is released.
struct Scratch<'a> {
    device: &'a ash::Device,
    buf: Option<vk::Buffer>,
    mem: Option<vk::DeviceMemory>,
    pool: Option<vk::CommandPool>,
}

impl<'a> Scratch<'a> {
    fn new(device: &'a ash::Device) -> Self {
        Self {
            device,
            buf: None,
            mem: None,
            pool: None,
        }
    }
}

impl Drop for Scratch<'_> {
    fn drop(&mut self) {
        unsafe {
            if let (Some(b), Some(m)) = (self.buf.take(), self.mem.take()) {
                self.device.unmap_memory(m);
                self.device.destroy_buffer(b, None);
                self.device.free_memory(m, None);
            }
            if let Some(p) = self.pool.take() {
                self.device.destroy_command_pool(p, None);
            }
        }
    }
}

/// Bake the atlas: white 4x4 patch + 64x64 rounded boxes with analytic AA.
fn bake_atlas() -> Vec<u8> {
    let mut px = vec![0u8; (ATLAS_SIZE * ATLAS_SIZE * 4) as usize];
    let put = |px: &mut Vec<u8>, x: u32, y: u32, r: u8, g: u8, b: u8, a: u8| {
        let i = ((y * ATLAS_SIZE + x) * 4) as usize;
        px[i] = r;
        px[i + 1] = g;
        px[i + 2] = b;
        px[i + 3] = a;
    };
    // white patch (used for tinted solids)
    for y in 0..4u32 {
        for x in 0..4u32 {
            put(&mut px, x, y, 255, 255, 255, 255);
        }
    }
    // rounded boxes: signed-distance rounded rect, alpha = coverage
    for (x0, y0, x1, y1, rad) in ROUNDED_SPRITES {
        let w = x1 - x0;
        let h = y1 - y0;
        let half = (w / 2.0 - rad as f32, h / 2.0 - rad as f32);
        for y in 0..h as u32 {
            for x in 0..w as u32 {
                let p = (x as f32 - w / 2.0 + 0.5, y as f32 - h / 2.0 + 0.5);
                let q = (p.0.abs() - half.0, p.1.abs() - half.1);
                let d_out = q.0.max(0.0).hypot(q.1.max(0.0));
                let d_in = q.0.max(q.1).min(0.0);
                let d = d_out + d_in - rad as f32;
                let a = (0.5 - d).clamp(0.0, 1.0);
                put(
                    &mut px,
                    x0 as u32 + x,
                    y0 as u32 + y,
                    255,
                    255,
                    255,
                    (a * 255.0) as u8,
                );
            }
        }
    }
    px
}

fn u32_slice(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{check_cached_capacity, validate_section, INSTANCE_F32, MAX_INSTANCES};

    #[test]
    fn cached_push_at_and_over_limit() {
        // exactly MAX_INSTANCES is fine
        let full = MAX_INSTANCES * INSTANCE_F32;
        assert!(check_cached_capacity(0, full).is_ok());
        // one more instance exceeds the limit
        assert!(check_cached_capacity(0, full + INSTANCE_F32).is_err());
        // partially filled list: remaining space is ok, +1 is not
        let half = (MAX_INSTANCES / 2) * INSTANCE_F32;
        assert!(check_cached_capacity(half, half).is_ok());
        assert!(check_cached_capacity(half, half + INSTANCE_F32).is_err());
        // stride mismatch and overflow are rejected
        assert!(check_cached_capacity(0, full + 1).is_err());
        assert!(check_cached_capacity(usize::MAX, full).is_err());
    }

    #[test]
    fn section_range_bounds() {
        let uploaded = 100usize;
        assert!(validate_section(0, 100, uploaded).is_ok());
        assert!(validate_section(50, 50, uploaded).is_ok());
        // beyond the uploaded content of this image
        assert!(validate_section(50, 51, uploaded).is_err());
        // beyond MAX_INSTANCES even if uploaded were larger
        assert!(validate_section(0, MAX_INSTANCES + 1, uploaded).is_err());
        assert!(validate_section(MAX_INSTANCES, 1, uploaded).is_err());
        // checked arithmetic
        assert!(validate_section(usize::MAX, 1, uploaded).is_err());
    }
}
