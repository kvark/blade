Changelog for *Blade* project

## (TBD)

- graphics: Vulkan compute-only contexts no longer require `VK_KHR_dynamic_rendering` or `VK_EXT_debug_utils`, so Vulkan 1.1 drivers such as Adreno 6xx (e.g. Snapdragon 888 / Adreno 660) initialize; render passes and render pipelines panic without dynamic rendering, presentation and XR contexts still require it, and object names and command labels are skipped without debug utils
- graphics: Vulkan surfaces in the default linear color space fall back to `Rgba8UnormSrgb` when the surface offers no BGRA format, as on Android
- examples: `examples-android/bunnymark`, the bunnymark example on an Android phone or tablet, releasing bunnies under each finger on the touchscreen
- graphics: the XR types are in `blade_graphics::xr`, without their `Xr` prefix: `xr::Desc`, `xr::Surface`, `xr::SurfaceConfig`, `xr::Pose`, `xr::Fov` and `xr::View`, along with the new ones
- graphics: XR frames of several layers: `Context::xr_begin_frame` begins a frame apart from any swapchain, and `Context::xr_end_frame` ends it with projection, quad and raw OpenXR layers in order, under a blend mode of the frame (`Context::xr_blend_modes`), while `xr::Surface::acquire_image` and `release_image` hand out the images of any number of swapchains, which `CommandEncoder::begin_xr_image` and `end_xr_image` take from and give back the layouts of the runtime
- graphics: Meta Quest passthrough (`Context::create_xr_passthrough`, `XR_FB_passthrough`) as a layer, styled by opacity, edge color and a map of the brightness of the cameras to colors; the depth of the environment (`Context::create_xr_environment_depth`, `XR_META_environment_depth`) as `TextureFormat::Depth16Unorm` textures with the views it was taken from, read between `CommandEncoder::begin_xr_depth` and `end_xr_depth`; `Context::xr_locate` at any time, and `Context::xr_time_ago` for the times of camera images
- examples: `examples-android/passthrough`, with a red-tinted passthrough, the scene over it, and a HUD quad showing the depth of the environment
- graphics: Vulkan GPU timing no longer requires `VK_EXT_calibrated_timestamps` (absent on Adreno, e.g. Quest 3/3S); without it each submission's first timestamp is anchored to the CPU time at submit, so pass durations stay exact and start times are approximate
- graphics, engine: use `web-time` for CPU clocks so wasm32 no longer panics on `std::time::Instant::now`
- graphics: `Capabilities::shader_float32_atomic` reports `atomic<f32>` add, subtract and exchange in storage buffers; Vulkan enables `VK_EXT_shader_atomic_float` when the device has both its buffer atomics and buffer atomic add; Metal reports it on Apple7, Mac2 and Metal3 GPUs from macOS 14 / iOS 17 (MSL 3.1); shader validation follows the capability
- graphics: `ComputePipelineDesc::full_subgroup_size` requires full compute subgroups of a given width; check `Capabilities::full_subgroups` first and pass `None` for the default. Vulkan uses subgroup size control; Metal supports width 32 on Apple GPUs and checks the compiled pipeline's SIMD-group width
- render: `diff::DiffTracer` differentiates the reference path tracer with respect to material factors, environment texels, and optionally the texels of base color, metallic-roughness, emissive and normal textures, the translations and rotations of objects and the translation of the camera, and optionally the positions of mesh vertices, by path replay with the sampling held fixed, and edge sampling for visibility from the camera and for shadows on what it sees, with tent-filtered pixels, and optimizes them against a target image with Adam; requires `Capabilities::shader_float32_atomic`
- render: `remesh::Mesh::remesh` brings triangle meshes to an edge length by splitting, collapsing, flipping and relaxing, which `DiffTracer::current_meshes` feeds between rounds of optimizing vertex positions
- render: `DiffTracer` differentiates the geometry at every hit of a path, as hits slide along their rays, and draws edges for shadows and reflections at the first `DiffConfig::secondary_edge_depth` hits
- render: `DiffConfig::guided_edges` draws the edges for shadows and reflections by what they brought before, as of `DiffTracer::refresh_edge_guide`, mixed with drawing them uniformly
- render: `DiffConfig::antithetic` pairs the paths of the gradient with twins turned about the normal at the first hit
- render: `DiffTracer` measures the jump across an edge on the plane of its triangle, and leaves degenerate triangles out of the edges, which made the gradients of bright emitters too large
- render: `marching::SdfGrid::extract` makes meshes of the zero level of signed distance grids by marching tetrahedra, whose `Extraction::backpropagate` takes gradients by the vertices to the values, for optimizing shapes of any topology with `SdfOptimizer`
- render: `DiffTracer::rebuild` starts over from a scene with other geometry, keeping the compiled passes and the targets
- render: `DiffConfig::emitter_samples` draws points on the emitting triangles at every vertex of a path, with MIS against finding them by the BSDF
- render: `DiffConfig::control_variate` takes a recursive control variate of the image that the loss is taken on, from the image of the last parameters with the same random numbers, and of the previous scene, which `RayTracer` keeps until the next build, as objects move
- render: `MaterialParams::transmission` lets part of the diffuse albedo through surfaces, as thin walls, like `KHR_materials_transmission`, in the differentiable tracer
- render: `DiffConfig::projective_edges` samples the edges that the camera sees by carrying the hits of the paths onto the edges of their triangles, which takes as long for any number of triangles, and those that the hits of the paths see by carrying the hits of directions drawn by their BSDFs over the surfaces to them
- render: `MaterialParams::ior` makes transmissive surfaces those of solids, which refract by a rough dielectric microfacet model, and the differentiable tracer draws microfacets among those that the view sees
- render: `DiffTracer::set_lights` adds point and spot lights (`diff::DiffLight`), whose positions, intensities and directions are parameters, with the BSDF differentiated by the direction of the light, and the shadows that they cast sampled at the silhouettes that the lights see
- render: `MaterialParams::density`, `anisotropy` and `scattering` fill closed meshes with a homogeneous medium, whose rays scatter after distances drawn by the transmittance, by a Henyey-Greenstein phase function, differentiated by its density, anisotropy and albedo, and by the lengths of the rays through it
- render: `DiffConfig::emitters_by_area` finds the light of the emitters only from points drawn on them, differentiated by their motion, whose shadows are sampled at the silhouettes that they see, like those of the point lights
- render: `DiffTracerDesc::views` renders and compares several cameras, each with its own target, whose gradients add up, see `DiffTracer::select_view`
- render: `large_steps::LargeSteps` optimizes vertex offsets through `(I + λL)⁻¹` with one Adam scale for all, after Nicolet et al., with `DiffTracer::slot_triangles` for the mesh
- render: retain SVGF history on frozen frames; vehicle diagnostic captures require `BLADE_CAPTURE_VEHICLE=1` even when running ignored tests
- graphics: ray queries require macOS 13+ / iOS 16+ on Metal; compute limits report direct sampled-texture slots, and renderer resource tables account for Vulkan image descriptors
- render: `GBufferViews::motion` is now `Rgba16Float`, with screen-space motion in XY and previous-hit distance in Z
- graphics: `ResourceArray::with_limit` allocates runtime tables below their generic index ceiling
- graphics: Vulkan explicitly marks non-indexed acceleration-structure geometry, avoiding a null index-buffer read during BLAS builds
- render: bootstrap variance for newly visible surfaces from raw lighting, with separate raw/temporal targets to avoid in-place neighborhood read races
- render: keep SVGF history when resetting debug pixel statistics; share temporal/spatial guide work across diffuse and specular lighting without changing resolution or pass count
- graphics: Metal binding arrays query populated resource handles once before padding the argument table, avoiding repeated Objective-C validation for unused slots
- render: preserve SVGF edges with shading-normal/material guides, point-to-plane depth tests, previous-hit depth for moving geometry, and temporal luminance variance; normal transforms use the inverse transpose under nonuniform scale
- render: represent rigid poses shared by a model's unskinned primitives as instance transforms rather than skinning/refitting a BLAS, and reuse identical current/previous vertex-table entries
- graphics: Metal timing takes completion from a real pass instead of an empty blit encoder, and handles empty submissions; remove redundant unsafe blocks and guard the macOS 15 math-mode API
- graphics: validate array bindings consistently and pad Vulkan acceleration-structure arrays to the actual layout count; render scene limits account for direct descriptor budgets
- graphics: Metal BLAS builds and refits apply geometry transforms, requiring macOS 13+ / iOS 16+; upload `AccelerationStructureTransform` values for backend-correct matrix packing
- render: size ray-tracing resource tables and scene allocation limits to the device's reported indirect-array capacity; graphics array bindings pad to the actual pipeline layout count
- graphics: Metal supports sampled-texture and storage-buffer binding arrays through argument tables, reported by `Capabilities::binding_array`; partially filled arrays repeat their resources to fill the declared length
- graphics: `Capabilities::compute_binding_limits` always reports `ComputeBindingLimits`, including separate storage-buffer, plain-data, combined-slot, bind-group, range, and indirect-array limits
- graphics: `Capabilities::device_memory_fence` reports cross-workgroup publication support; declare shared storage buffers `@coherent`, and synchronize workgroups explicitly; Metal requires Apple silicon with MSL 3.2
- graphics: buffer arrays use the ordinary `ResourceArray` / `ShaderBindable` path; Vulkan validates descriptor counts before writing, and binding empty resource arrays is rejected
- graphics: raise `limits::RESOURCES_IN_GROUP` from 8 to 64; device-specific limits still apply
- graphics: Metal `Buffer::size()` returns the accessible buffer length, not the padded allocation size
- graphics: Vulkan automatically preserves f16 subnormals when the device supports independent denormal controls
- graphics: add `CooperativeMatrix::workgroup`, `WorkgroupCooperativeMatrix`, `CooperativeMatrixGranularity`, and `CooperativeMatrixOperand` for flexible workgroup matrix products with f32 accumulators; Vulkan enables `VK_NV_cooperative_matrix2` when supported and checks shader dimensions, invocation counts, and shared memory against device limits
- graphics: `shader_bfloat16` requires BF16 cooperative matrices, even for storage and conversion alone; Vulkan enables both BF16 features together, and shader validation follows the advertised capability
- graphics: vk: build each shader stage from a module reduced to its entry point, so its SPIR-V declares only what that entry point uses; pipeline overrides no longer panic on unbound resources, and they set the reported workgroup size
- graphics: vk: expose `shader_bfloat16` and bf16/f32 cooperative-matrix shapes; enable BF16 and Vulkan-memory-model SPIR-V only when the device reports the corresponding optional features
- graphics: vk: `shader_float16` requires and enables 16-bit storage buffer access, which naga's `f16` SPIR-V declares; the auto-enable from cooperative matrix f16 support is gone
- graphics: `CommandEncoder::present_with_damage` tells the compositor which rectangles changed since the previous present, empty if none did: `VK_KHR_incremental_present` on Vulkan, `EGL_KHR/EXT_swap_buffers_with_damage` on GLES, ignored on Metal and WebGL
- graphics: `CooperativeMatrix` lists `[M, N, K]` shapes in `f32_shapes`, `f16_f32_shapes`, and `bf16_f32_shapes` instead of square tile sizes, and is no longer `Copy`
- graphics: `Capabilities` reports the default subgroup size and `max_compute_shared_memory_size`
- graphics: `get_pipeline_statistics` now returns `Option<ComputePipelineStatistics>` instead of a list of named values; unavailable metrics are `None`
- graphics: a pass-boundary GPU timestamp uses that barrier's source stage, so the sample is the completion that releases the next pass
- graphics: `CommandEncoder::last_timing` returns `Timing` with borrowed pass names; wait on its sync point first
- graphics: `Capabilities::timing` tells whether the device can timestamp passes at all
- engine: enable GPU timing only when the device supports it
- examples: enable directional shadows in `move`
- graphics: allow `quantizeToF16`, `pack2x16float` and `unpack2x16float` in shaders
- graphics: allow multisampled shading, cube array textures, and subgroup barriers in shaders
- render: harden directional shadow receivers for skinned meshes (normal + light-dir bias, stronger depth bias, defaults that keep characters lit under lavapipe)
- render: init the directional shadow map even when the effect is off, so Vulkan does not sample it from `UNDEFINED`


## blade-graphics-0.9, blade-util-0.5, blade-egui-0.9, blade-particle-0.2, blade-asset-0.2.2, blade-render-0.6, blade-helpers-0.3, blade-engine-0.2 (5 Sep 2026)

- MSRV raised to 1.92
- update to naga-30 and openxr-0.21
- graphics:
  - `Memory::DeviceTransient` for short-lived device-local buffers
  - `Memory::Download` uses host-cached mapping
  - pipeline statistics on Vulkan and Metal via `get_pipeline_statistics`
  - `CommandEncoderDesc::manual_barriers` and `CommandEncoder::barrier`
  - `Capabilities` now includes `compute` and `indirect_draw`
  - vk: grow descriptor pools, size them for binding arrays
  - vk: device-scope memory model and device-addressable external memory
  - vk: `VK_EXT_external_memory_host`
  - vk: derive global pass barriers from recorded pass kinds
  - vk: XR swapchain color space, public recommended surface config
  - gles: compressed BC texture uploads
  - gles: WebGL present via `texelFetch`, honor `ColorSpace`
  - gles: `sync_buffer` takes `BufferTarget` for WebGL2 index buffers
  - gles: assign sampler texture units, honor depth-stencil state
  - gles: skip 0×0 allocations, keep WebGL contexts thread-affine
- asset:
  - in-memory VFS, tolerate missing on-disk cache, non-blocking `get`
- render:
  - physically based materials from glTF metallic-roughness
    - cooked model format changed, clear asset caches
  - `RenderMode` including a canonical path tracer
    - `RayTracer::render` replaces `ray_trace` and `denoise`
  - G-buffer and radiance views for external post-process
  - optional tone mapping for HDR capture
  - subpixel projection jitter
  - local point/spot lights and directional shadow maps
  - skeletal animation from glTF skins
  - color space taken from `RenderConfig`
  - raster path on WebGL2
- engine:
  - animation playback via `Engine::set_animation`
  - opaque `JointHandle`
  - raster rendering on WebGL2
- egui:
  - WebGL2-compatible buffer uploads

## blade-egui-0.8.1, blade-util-0.4.1 (25 Apr 2026)

- fix leaking textures and non-reusable buffers in egui workflow

## blade-graphics-0.8.4 (17 Apr 2026)

- vk: use driver API version for instance creation
- vk: drop unnecessary `UNIFORM_READ` from intra-pass compute barrier
- vk: log leaked GPU memory blocks by name on context teardown

## blade-graphics-0.8.3 (17 Apr 2026)

- vk: fix descriptor over-allocation for uniform data

## blade-graphics-0.8.2 (14 Apr 2026)

- add `ComputeCommandEncoder::barrier()` for inline compute-to-compute synchronization within a pass
- enable `naga::valid::Capabilities::SUBGROUP` for shader validation
- vulkan: fall back to UBO for larger uniform blocks on all systems
- metal: enable fast math, skip debug groups in production

## blade-graphics-0.8.1 (28 Mar 2026)

- new API for enumerating device availability
- bumped the max pass count to 1000 for better ML compatibility

## blade-graphics-0.8, blade-util-0.3, blade-egui-0.7, blade-particle-0.1, blade-asset-0.2.1, blade-engine-0.1 (26 Mar 2026)

- examples:
  - moved some of the old example code into GPU tests
  - new "info" example to show supported GPUs
  - new Asteroids XR example 
- graphics:
  - OpenXR / Android support (tested on Quest 3S)
  - option to disable ray tracing initialization
  - separate `Capabilities` flag for binding arrays, including TLAS arrays
  - cooperative matrix operations support (auto-detected via `Capabilities`)
  - `wait_for` now returns `Result<bool, DeviceError>` instead of `bool`,
    distinguishing timeout from device-lost errors
  - `memory_stats()` API for querying VRAM budget/usage (via `VK_EXT_memory_budget`)
  - `Buffer::size()` accessor on all backends
    - debug bounds check on `BufferPiece::data()`
  - `PlatformError` is now a unified opaque type across all backends
  - `ComputePipelineBase` trait exposes `get_workgroup_size()` for generic code
  - `NotSupportedError`, `DeviceError`, and `PlatformError` implement `Display` + `Error`
  - vk: set `MUTABLE_FORMAT` on depth+stencil textures for flexible view creation
  - vk: graceful handling of surface acquire errors instead of panicking
  - vk: reject GPUs that cannot present in Intel+NVIDIA PRIME configurations
  - egl: use DMA-BUF sharing with different displays for presentation
  - vk: uniform buffer fallback for buggy Qualcomm devices
  - metal: fix lifetimes of acceleration structures
- particle:
  - new crate forged from the original particle example
- asset:
  - support procedural assets
- engine:
  - moved the engine from "blade" itself, reserving it for future use
  - choice between ray-tracing and rasterization rendering pipelines
  - first-class XR support

## blade-graphics-0.7.1 (22 Feb 2026)

- vk: make us compatible with Mesa's LavaPipe

## blade-egui-0.7 (21 Feb 2026)

- update to egui-0.33 and blade-graphics-0.7

## blade-graphics-0.7 (27 Sep 2025)

- graphics
  - pipeline constants API
  - allow buffer bindings for uniform data
  - supported MSAA samples are now returned in context `Capabilities`
  - Vulkan:
    - improve correctness of present synchronization

## blade-graphics-0.6, blade-util-0.2, blade-egui-0.6, blade-render-0.4, blade-0.3 (21 Dec 2024)

- graphics:
  - API for surface creation
    - allows multiple windows used by the same context
  - multi-sampling support
  - API for destruction of pipelines
  - return detailed initialization errors
  - every pass now takes a label
  - automatic GPU pass markers
  - ability to capture pass GPU timings
  - ability to force the use of a specific GPU
  - ability to set viewport
  - fragment shader is optional
  - support more texture formats
  - Metal:
    - migrate to "objc2"
    - support for workgroup memory
    - concurrent compute dispatches
  - Egl:
    - destroy old surface on resize
  - Vulkan:
    - support unused bind groups
- egui:
  - fix blending color space

## blade-egui-0.5 (09 Nov 2024)

- update egui to 0.29

## blade-graphics-0.5, blade-macros-0.3, blade-egui-0.4, blade-util-0.1 (27 Aug 2024)

- crate: `blade-util` for helper utilities
- graphics:
  - vertex buffers support
  - surface configuration:
    - transparency support
    - option to disable exclusive fullscreen
    - VK: using linear sRGB color space if available
  - exposed initialization errors
  - exposed device information
  - Vk:
    - fixed initial RAM consumption
    - worked around Intel descriptor memory allocation bug
    - fixed coherent memory requirements
    - rudimentary cleanup on destruction
  - GLES:
    - support for storage buffer and compute
    - scissor rects, able to run "particle" example
    - blending and draw masks
    - fixed texture uploads
- examples: "move"
- window API switched to raw-window-handle-0.6

## blade-graphics-0.4, blade-render-0.3, blade-0.2 (22 Mar 2024)

- crate: `blade` for high-level engine
  - built-in physics via Rapier3D
- examples: "vehicle"
- render:
  - support object motion
  - support clockwise mesh winding
  - fixed mipmap generation
- update to egui-0.26 and winit-0.29
- graphics:
  - display sync configuration
  - color space configuration
  - work around Intel+Nvidia presentation bug
  - overlay support

## blade-graphics-0.3, blade-render-0.2 (17 Nov 2023)

- tangent space generation
- spatio-temporal resampling
- SVGF de-noising
- environment map importance sampling
- shaders as assets
  - with includes, enums, and bitflags
  - with hot reloading
- load textures: `exr`, `hdr`
- utility: `FramePacer`
- examples: scene editing in "scene"
  - using egui-gizmo for manipulation

## blade-graphics-0.2, blade-render-0.1 (31 May 2023)

- ray tracing support
- examples: "ray-query", "scene"
- crate: `blade-egui` for egui integration
- crate: `blade-asset` for asset pipeline
- crate: `blade-render` for ray-traced renderer
  - load models: `gltf`
  - load textures: `png`, `jpg`

## blade-graphics-0.1 (25 Jan 2023)

- backends: Vulkan, Metal, OpenGL ES + WebGL2
- examples: "mini", "bunnymark", "particle"
- crate: `blade-graphics` for GPU abstracting GPU operations
- crate: `blade-macros` for `ShaderData` derivation
