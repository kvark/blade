use objc2::{
    rc::Retained,
    runtime::{NSObjectProtocol, ProtocolObject},
};
use objc2_metal::{self as metal, MTLDevice};
use std::{
    marker::PhantomData,
    ptr,
    sync::{Arc, Mutex},
    thread, time,
};

mod command;
mod pipeline;
mod resource;
mod surface;

const MAX_TIMESTAMPS: usize = crate::limits::PASS_COUNT * 2;
const MAX_BINDING_ARRAY_ELEMENTS: u32 = 4096 / std::mem::size_of::<u64>() as u32;

pub struct Surface {
    view: Option<objc2::rc::Retained<objc2::runtime::NSObject>>,
    render_layer: Retained<objc2_quartz_core::CAMetalLayer>,
    info: crate::SurfaceInfo,
}

#[derive(Debug)]
pub struct Frame {
    drawable: Retained<ProtocolObject<dyn metal::MTLDrawable>>,
    texture: Retained<ProtocolObject<dyn metal::MTLTexture>>,
}

unsafe impl Send for Frame {}
unsafe impl Sync for Frame {}
impl Frame {
    pub fn texture(&self) -> Texture {
        Texture {
            raw: Retained::as_ptr(&self.texture) as *mut _,
        }
    }

    pub fn texture_view(&self) -> TextureView {
        TextureView {
            raw: Retained::as_ptr(&self.texture) as *mut _,
            aspects: crate::TexelAspects::COLOR,
        }
    }
}

#[derive(Debug, Clone)]
struct PrivateInfo {
    language_version: metal::MTLLanguageVersion,
    enable_debug_groups: bool,
    enable_dispatch_type: bool,
    pipeline_statistics: bool,
    /// Whether Metal wraps the device in API validation.
    validation: bool,
}

pub struct Context {
    device: Mutex<Retained<ProtocolObject<dyn metal::MTLDevice>>>,
    queue: Arc<Mutex<Retained<ProtocolObject<dyn metal::MTLCommandQueue>>>>,
    capture: Option<Retained<metal::MTLCaptureManager>>,
    timestamp_counter_set: Option<Retained<ProtocolObject<dyn metal::MTLCounterSet>>>,
    info: PrivateInfo,
    device_information: crate::DeviceInformation,
}

// needed for `capture` and `timestamp_counter_set`
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

#[derive(Clone, Copy, Debug, Hash, PartialEq)]
pub struct Buffer {
    raw: *mut ProtocolObject<dyn metal::MTLBuffer>,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Default for Buffer {
    fn default() -> Self {
        Self {
            raw: ptr::null_mut(),
        }
    }
}

impl Buffer {
    fn as_ref(&self) -> &ProtocolObject<dyn metal::MTLBuffer> {
        unsafe { &*self.raw }
    }

    pub fn data(&self) -> *mut u8 {
        use metal::MTLBuffer as _;
        self.as_ref().contents().as_ptr() as *mut u8
    }

    pub fn size(&self) -> u64 {
        use metal::MTLBuffer as _;
        self.as_ref().length() as u64
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq)]
pub struct Texture {
    raw: *mut ProtocolObject<dyn metal::MTLTexture>,
}

unsafe impl Send for Texture {}
unsafe impl Sync for Texture {}

impl Default for Texture {
    fn default() -> Self {
        Self {
            raw: ptr::null_mut(),
        }
    }
}

impl Texture {
    fn as_ref(&self) -> &ProtocolObject<dyn metal::MTLTexture> {
        unsafe { &*self.raw }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq)]
pub struct TextureView {
    raw: *mut ProtocolObject<dyn metal::MTLTexture>,
    aspects: crate::TexelAspects,
}

unsafe impl Send for TextureView {}
unsafe impl Sync for TextureView {}

impl Default for TextureView {
    fn default() -> Self {
        Self {
            raw: ptr::null_mut(),
            aspects: crate::TexelAspects::COLOR,
        }
    }
}

impl TextureView {
    fn as_ref(&self) -> &ProtocolObject<dyn metal::MTLTexture> {
        unsafe { &*self.raw }
    }

    /// Create a TextureView from a raw Metal Texture.
    /// Does not keep a reference, need not being destoryed.
    pub fn from_metal_texture(
        raw: &Retained<ProtocolObject<dyn metal::MTLTexture>>,
        aspects: crate::TexelAspects,
    ) -> Self {
        Self {
            raw: Retained::into_raw(raw.clone()),
            aspects,
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq)]
pub struct Sampler {
    raw: *mut ProtocolObject<dyn metal::MTLSamplerState>,
}

unsafe impl Send for Sampler {}
unsafe impl Sync for Sampler {}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            raw: ptr::null_mut(),
        }
    }
}

impl Sampler {
    fn as_ref(&self) -> &ProtocolObject<dyn metal::MTLSamplerState> {
        unsafe { &*self.raw }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq)]
pub struct AccelerationStructure {
    raw: *mut ProtocolObject<dyn metal::MTLAccelerationStructure>,
    updatable: bool,
}

unsafe impl Send for AccelerationStructure {}
unsafe impl Sync for AccelerationStructure {}

impl Default for AccelerationStructure {
    fn default() -> Self {
        Self {
            raw: ptr::null_mut(),
            updatable: false,
        }
    }
}

impl AccelerationStructure {
    fn as_ref(&self) -> &ProtocolObject<dyn metal::MTLAccelerationStructure> {
        unsafe { &*self.raw }
    }
    fn as_retained(&self) -> Retained<ProtocolObject<dyn metal::MTLAccelerationStructure>> {
        unsafe { Retained::retain(self.raw).unwrap() }
    }
}

//TODO: make this copyable?
#[derive(Clone, Debug)]
pub struct SyncPoint {
    cmd_buf: RawCommandBuffer,
}
// Safe because all mutability is externalized
unsafe impl Send for SyncPoint {}
unsafe impl Sync for SyncPoint {}

struct TimingState {
    sample_buffer: Retained<ProtocolObject<dyn metal::MTLCounterSampleBuffer>>,
    pass_names: crate::internal::StringBuffer,
    submitted_count: usize,
    calibration: Option<TimestampSample>,
}

#[derive(Clone, Copy, Debug)]
struct TimestampSample {
    cpu_instant: time::Instant,
    cpu_ns: u64,
    gpu_ns: u64,
}

fn sample_timestamps(device: &ProtocolObject<dyn metal::MTLDevice>) -> TimestampSample {
    let before = time::Instant::now();
    let mut cpu_ns = 0;
    let mut gpu_ns = 0;
    unsafe {
        device.sampleTimestamps_gpuTimestamp(
            ptr::NonNull::from(&mut cpu_ns),
            ptr::NonNull::from(&mut gpu_ns),
        );
    }
    TimestampSample {
        cpu_instant: before + before.elapsed().div_f64(2.0),
        cpu_ns,
        gpu_ns,
    }
}

/// The device's timestamp counter set, if passes can actually be sampled with it.
///
/// Both halves matter: a device can expose the counter set and still refuse the
/// sampling point our timestamps sit on, which leaves us unable to time a pass.
fn find_timestamp_counter_set(
    device: &ProtocolObject<dyn metal::MTLDevice>,
) -> Option<Retained<ProtocolObject<dyn metal::MTLCounterSet>>> {
    use metal::{MTLCounterSet as _, MTLDevice as _};

    if !device.supportsCounterSampling(metal::MTLCounterSamplingPoint::AtStageBoundary) {
        log::info!("No timing because the device cannot sample counters at stage boundary");
        return None;
    }
    let Some(counter_sets) = device.counterSets() else {
        log::info!("No timing because the device has no counter sets");
        return None;
    };
    match counter_sets
        .into_iter()
        .find(|counter_set| counter_set.name().to_string() == "timestamp")
    {
        Some(counter_set) => Some(counter_set),
        None => {
            log::info!("No timing because there is no timestamp counter set");
            None
        }
    }
}

type RawCommandBuffer = Retained<ProtocolObject<dyn metal::MTLCommandBuffer>>;

pub struct CommandEncoder {
    raw: Option<RawCommandBuffer>,
    name: String,
    queue: Arc<Mutex<Retained<ProtocolObject<dyn metal::MTLCommandQueue>>>>,
    enable_debug_groups: bool,
    enable_dispatch_type: bool,
    has_open_debug_group: bool,
    timing_state: Option<TimingState>,
}

#[derive(Debug)]
struct ShaderDataMapping {
    visibility: crate::ShaderVisibility,
    targets: Box<[u32]>,
    array_counts: Box<[u32]>,
    write_mask: u64,
}

#[derive(Debug)]
struct PipelineLayout {
    group_mappings: Box<[ShaderDataMapping]>,
    group_infos: Box<[crate::ShaderDataInfo]>,
    sizes_buffer_slot: Option<u32>,
}

pub struct ComputePipeline {
    raw: Retained<ProtocolObject<dyn metal::MTLComputePipelineState>>,
    name: String,
    #[allow(dead_code)]
    lib: Retained<ProtocolObject<dyn metal::MTLLibrary>>,
    layout: PipelineLayout,
    wg_size: metal::MTLSize,
    wg_memory_sizes: Box<[u32]>,
}

unsafe impl Send for ComputePipeline {}
unsafe impl Sync for ComputePipeline {}
#[hidden_trait::expose]
impl crate::traits::ComputePipelineBase for ComputePipeline {
    fn get_workgroup_size(&self) -> [u32; 3] {
        [
            self.wg_size.width as u32,
            self.wg_size.height as u32,
            self.wg_size.depth as u32,
        ]
    }
}

pub struct RenderPipeline {
    raw: Retained<ProtocolObject<dyn metal::MTLRenderPipelineState>>,
    name: String,
    #[allow(dead_code)]
    vs_lib: Retained<ProtocolObject<dyn metal::MTLLibrary>>,
    #[allow(dead_code)]
    fs_lib: Option<Retained<ProtocolObject<dyn metal::MTLLibrary>>>,
    layout: PipelineLayout,
    primitive_type: metal::MTLPrimitiveType,
    triangle_fill_mode: metal::MTLTriangleFillMode,
    front_winding: metal::MTLWinding,
    cull_mode: metal::MTLCullMode,
    depth_clip_mode: metal::MTLDepthClipMode,
    depth_stencil: Option<(
        Retained<ProtocolObject<dyn metal::MTLDepthStencilState>>,
        super::DepthBiasState,
    )>,
}

unsafe impl Send for RenderPipeline {}
unsafe impl Sync for RenderPipeline {}

pub struct TransferCommandEncoder<'a> {
    raw: Retained<ProtocolObject<dyn metal::MTLBlitCommandEncoder>>,
    phantom: PhantomData<&'a CommandEncoder>,
}

pub struct AccelerationStructureCommandEncoder<'a> {
    raw: Retained<ProtocolObject<dyn metal::MTLAccelerationStructureCommandEncoder>>,
    phantom: PhantomData<&'a CommandEncoder>,
}

pub struct ComputeCommandEncoder<'a> {
    raw: Retained<ProtocolObject<dyn metal::MTLComputeCommandEncoder>>,
    enable_debug_groups: bool,
    phantom: PhantomData<&'a CommandEncoder>,
}

pub struct RenderCommandEncoder<'a> {
    raw: Retained<ProtocolObject<dyn metal::MTLRenderCommandEncoder>>,
    enable_debug_groups: bool,
    phantom: PhantomData<&'a CommandEncoder>,
}

pub struct PipelineContext<'a> {
    //raw: metal::ArgumentEncoderRef,
    cs_encoder: Option<&'a ProtocolObject<dyn metal::MTLComputeCommandEncoder>>,
    vs_encoder: Option<&'a ProtocolObject<dyn metal::MTLRenderCommandEncoder>>,
    fs_encoder: Option<&'a ProtocolObject<dyn metal::MTLRenderCommandEncoder>>,
    targets: &'a [u32],
    array_counts: &'a [u32],
    write_mask: u64,
}

pub struct ComputePipelineContext<'a> {
    encoder: &'a ProtocolObject<dyn metal::MTLComputeCommandEncoder>,
    wg_size: metal::MTLSize,
    group_mappings: &'a [ShaderDataMapping],
    enable_debug_groups: bool,
}

pub struct RenderPipelineContext<'a> {
    encoder: &'a ProtocolObject<dyn metal::MTLRenderCommandEncoder>,
    primitive_type: metal::MTLPrimitiveType,
    group_mappings: &'a [ShaderDataMapping],
    enable_debug_groups: bool,
}

fn map_texture_format(format: crate::TextureFormat) -> metal::MTLPixelFormat {
    use crate::TextureFormat as Tf;
    use metal::MTLPixelFormat as Mpf;
    match format {
        Tf::R8Unorm => Mpf::R8Unorm,
        Tf::Rg8Unorm => Mpf::RG8Unorm,
        Tf::Rg8Snorm => Mpf::RG8Snorm,
        Tf::Rgba8Unorm => Mpf::RGBA8Unorm,
        Tf::Rgba8UnormSrgb => Mpf::RGBA8Unorm_sRGB,
        Tf::Bgra8Unorm => Mpf::BGRA8Unorm,
        Tf::Bgra8UnormSrgb => Mpf::BGRA8Unorm_sRGB,
        Tf::Rgba8Snorm => Mpf::RGBA8Snorm,
        Tf::R16Float => Mpf::R16Float,
        Tf::Rg16Float => Mpf::RG16Float,
        Tf::Rgba16Float => Mpf::RGBA16Float,
        Tf::R32Float => Mpf::R32Float,
        Tf::Rg32Float => Mpf::RG32Float,
        Tf::Rgba32Float => Mpf::RGBA32Float,
        Tf::R32Uint => Mpf::R32Uint,
        Tf::Rg32Uint => Mpf::RG32Uint,
        Tf::Rgba32Uint => Mpf::RGBA32Uint,
        Tf::Depth16Unorm => Mpf::Depth16Unorm,
        Tf::Depth32Float => Mpf::Depth32Float,
        Tf::Depth32FloatStencil8Uint => Mpf::Depth32Float_Stencil8,
        Tf::Stencil8Uint => Mpf::Stencil8,
        Tf::Bc1Unorm => Mpf::BC1_RGBA,
        Tf::Bc1UnormSrgb => Mpf::BC1_RGBA_sRGB,
        Tf::Bc2Unorm => Mpf::BC2_RGBA,
        Tf::Bc2UnormSrgb => Mpf::BC2_RGBA_sRGB,
        Tf::Bc3Unorm => Mpf::BC3_RGBA,
        Tf::Bc3UnormSrgb => Mpf::BC3_RGBA_sRGB,
        Tf::Bc4Unorm => Mpf::BC4_RUnorm,
        Tf::Bc4Snorm => Mpf::BC4_RSnorm,
        Tf::Bc5Unorm => Mpf::BC5_RGUnorm,
        Tf::Bc5Snorm => Mpf::BC5_RGSnorm,
        Tf::Bc6hUfloat => Mpf::BC6H_RGBUfloat,
        Tf::Bc6hFloat => Mpf::BC6H_RGBFloat,
        Tf::Bc7Unorm => Mpf::BC7_RGBAUnorm,
        Tf::Bc7UnormSrgb => Mpf::BC7_RGBAUnorm_sRGB,
        Tf::Rgb10a2Unorm => Mpf::RGB10A2Unorm,
        Tf::Rg11b10Ufloat => Mpf::RG11B10Float,
        Tf::Rgb9e5Ufloat => Mpf::RGB9E5Float,
    }
}

fn map_compare_function(fun: crate::CompareFunction) -> metal::MTLCompareFunction {
    use crate::CompareFunction as Cf;
    use metal::MTLCompareFunction as Mcf;
    match fun {
        Cf::Never => Mcf::Never,
        Cf::Less => Mcf::Less,
        Cf::LessEqual => Mcf::LessEqual,
        Cf::Equal => Mcf::Equal,
        Cf::GreaterEqual => Mcf::GreaterEqual,
        Cf::Greater => Mcf::Greater,
        Cf::NotEqual => Mcf::NotEqual,
        Cf::Always => Mcf::Always,
    }
}

fn map_index_type(ty: crate::IndexType) -> metal::MTLIndexType {
    match ty {
        crate::IndexType::U16 => metal::MTLIndexType::UInt16,
        crate::IndexType::U32 => metal::MTLIndexType::UInt32,
    }
}

fn map_vertex_format(
    format: crate::VertexFormat,
) -> (metal::MTLVertexFormat, metal::MTLAttributeFormat) {
    match format {
        crate::VertexFormat::F32 => (
            metal::MTLVertexFormat::Float,
            metal::MTLAttributeFormat::Float,
        ),
        crate::VertexFormat::F32Vec2 => (
            metal::MTLVertexFormat::Float2,
            metal::MTLAttributeFormat::Float2,
        ),
        crate::VertexFormat::F32Vec3 => (
            metal::MTLVertexFormat::Float3,
            metal::MTLAttributeFormat::Float3,
        ),
        crate::VertexFormat::F32Vec4 => (
            metal::MTLVertexFormat::Float4,
            metal::MTLAttributeFormat::Float4,
        ),
        crate::VertexFormat::U32 => (
            metal::MTLVertexFormat::UInt,
            metal::MTLAttributeFormat::UInt,
        ),
        crate::VertexFormat::U32Vec2 => (
            metal::MTLVertexFormat::UInt2,
            metal::MTLAttributeFormat::UInt2,
        ),
        crate::VertexFormat::U32Vec3 => (
            metal::MTLVertexFormat::UInt3,
            metal::MTLAttributeFormat::UInt3,
        ),
        crate::VertexFormat::U32Vec4 => (
            metal::MTLVertexFormat::UInt4,
            metal::MTLAttributeFormat::UInt4,
        ),
        crate::VertexFormat::I32 => (metal::MTLVertexFormat::Int, metal::MTLAttributeFormat::Int),
        crate::VertexFormat::I32Vec2 => (
            metal::MTLVertexFormat::Int2,
            metal::MTLAttributeFormat::Int2,
        ),
        crate::VertexFormat::I32Vec3 => (
            metal::MTLVertexFormat::Int3,
            metal::MTLAttributeFormat::Int3,
        ),
        crate::VertexFormat::I32Vec4 => (
            metal::MTLVertexFormat::Int4,
            metal::MTLAttributeFormat::Int4,
        ),
    }
}

/// Metal has no public GPU-queue priority. Request utility QoS and background
/// processing via driver SPI when those selectors exist.
fn new_command_queue(
    device: &ProtocolObject<dyn metal::MTLDevice>,
    low_priority: bool,
) -> Retained<ProtocolObject<dyn metal::MTLCommandQueue>> {
    if !low_priority {
        return device
            .newCommandQueue()
            .expect("failed to create Metal command queue");
    }

    // QOS_CLASS_UTILITY sits below interactive/default work, analogous to
    // Vulkan's VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR.
    const QOS_CLASS_UTILITY: u64 = 0x11;

    let mut applied = false;
    let queue = if device.respondsToSelector(objc2::sel!(newCommandQueueWithDescriptor:)) {
        let descriptor = metal::MTLCommandQueueDescriptor::new();
        let qos = descriptor.respondsToSelector(objc2::sel!(setQosClass:));
        if qos {
            let _: () = unsafe { objc2::msg_send![&*descriptor, setQosClass: QOS_CLASS_UTILITY] };
        }
        let queue = device.newCommandQueueWithDescriptor(&descriptor);
        applied |= qos && queue.is_some();
        queue
    } else {
        None
    };
    let queue = queue
        .or_else(|| device.newCommandQueue())
        .expect("failed to create Metal command queue");

    if queue.respondsToSelector(objc2::sel!(setBackgroundProcessingEnabled:)) {
        let enabled: bool =
            unsafe { objc2::msg_send![&*queue, setBackgroundProcessingEnabled: true] };
        applied |= enabled;
    }
    if applied {
        log::info!("Requesting low-priority Metal command queue");
    } else {
        log::warn!("Low queue priority is not supported by this Metal driver");
    }
    queue
}

/// Apple GPUs always run 32-wide SIMD-groups. Other Mac GPUs pick a width
/// per pipeline, so it cannot be promised up front.
fn full_subgroups(
    device: &objc2::runtime::ProtocolObject<dyn metal::MTLDevice>,
) -> Option<crate::FullSubgroups> {
    use metal::MTLDevice as _;
    device
        .supportsFamily(metal::MTLGPUFamily::Apple7)
        .then(|| crate::FullSubgroups {
            min_size: 32,
            max_size: 32,
            max_workgroup_subgroups: device.maxThreadsPerThreadgroup().width as u32 / 32,
        })
}

impl Context {
    pub unsafe fn init(desc: super::ContextDesc) -> Result<Self, super::NotSupportedError> {
        if desc.validation {
            // Safety: called before any threads that read env vars are spawned
            unsafe { std::env::set_var("METAL_DEVICE_WRAPPER_TYPE", "1") };
        }
        if desc.overlay {
            // Safety: called before any threads that read env vars are spawned
            unsafe { std::env::set_var("MTL_HUD_ENABLED", "1") };
        }
        if desc.device_id.is_some() {
            log::warn!("Unable to filter devices by ID");
        }

        let device = metal::MTLCreateSystemDefaultDevice()
            .ok_or(super::NotSupportedError::NoSupportedDeviceFound)?;
        let queue = new_command_queue(&device, desc.low_priority);

        let auto_capture_everything = false;
        let capture = if desc.capture && auto_capture_everything {
            use metal::MTLCaptureScope as _;
            objc2::rc::autoreleasepool(|_| {
                let capture_manager = unsafe { metal::MTLCaptureManager::sharedCaptureManager() };
                let default_capture_scope = capture_manager.newCaptureScopeWithDevice(&device);
                capture_manager.setDefaultCaptureScope(Some(&default_capture_scope));
                let capture_desc = metal::MTLCaptureDescriptor::new();
                capture_desc.set_capture_scope(&default_capture_scope);
                capture_manager
                    .startCaptureWithDescriptor_error(&capture_desc)
                    .unwrap();
                default_capture_scope.beginScope();
                Some(capture_manager.to_owned())
            })
        } else {
            None
        };
        let device_information = crate::DeviceInformation {
            is_software_emulated: false,
            device_name: device.name().to_string(),
            driver_name: "Metal".to_string(),
            driver_info: "".to_string(),
        };

        let timestamp_counter_set = if desc.timing {
            Some(
                find_timestamp_counter_set(&device)
                    .expect("GPU timing was requested but is not supported on this device"),
            )
        } else {
            None
        };

        Ok(Context {
            device: Mutex::new(device),
            queue: Arc::new(Mutex::new(queue)),
            capture,
            timestamp_counter_set,
            info: PrivateInfo {
                language_version: if objc2::available!(macos = 15.0, ios = 18.0) {
                    metal::MTLLanguageVersion::Version3_2
                } else if objc2::available!(macos = 14.0, ios = 17.0) {
                    metal::MTLLanguageVersion::Version3_1
                } else {
                    metal::MTLLanguageVersion::Version2_4
                },
                enable_debug_groups: desc.capture,
                enable_dispatch_type: true,
                pipeline_statistics: desc.capture,
                // Requested here, by an earlier context of this process, which
                // left the variable set, or by the environment, as Xcode does.
                validation: desc.validation
                    || ["METAL_DEVICE_WRAPPER_TYPE", "MTL_DEBUG_LAYER"]
                        .into_iter()
                        .any(|name| std::env::var_os(name).is_some_and(|value| value != "0")),
            },
            device_information,
        })
    }

    pub fn capabilities(&self) -> crate::Capabilities {
        let device = self.device.lock().unwrap();
        Self::device_capabilities(&device)
    }

    fn device_capabilities(
        device: &objc2::runtime::ProtocolObject<dyn metal::MTLDevice>,
    ) -> crate::Capabilities {
        use metal::MTLDevice as _;
        let bfloat16 = objc2::available!(macos = 14.0, ios = 17.0)
            && device.supportsFamily(metal::MTLGPUFamily::Apple9);
        // `atomic_float` in device memory needs MSL 3.0, which `Context::init` selects
        // from macOS 14 / iOS 17 on, and an Apple7, Mac2 or Metal3 GPU.
        // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=4
        let float32_atomic = objc2::available!(macos = 14.0, ios = 17.0)
            && (device.supportsFamily(metal::MTLGPUFamily::Apple7)
                || device.supportsFamily(metal::MTLGPUFamily::Mac2)
                || device.supportsFamily(metal::MTLGPUFamily::Metal3));
        crate::Capabilities {
            // Metal has 31 buffer argument slots. Blade reserves one for its
            // buffer-size table; plain-data bindings consume slots as well.
            // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
            compute_binding_limits: crate::ComputeBindingLimits {
                max_indirect_buffer_array_elements: Some(MAX_BINDING_ARRAY_ELEMENTS),
                max_storage_buffers: 30,
                max_plain_data_bindings: 30,
                max_buffer_bindings: 30,
                // All supported GPU families provide at least 31 direct slots.
                max_sampled_texture_bindings: 31,
                max_bind_groups: 30,
                max_storage_buffer_range: device.maxBufferLength() as u64,
            },
            compute: true,
            device_memory_fence: objc2::available!(macos = 15.0, ios = 18.0)
                && device.supportsFamily(metal::MTLGPUFamily::Apple7),
            max_compute_shared_memory_size: device.maxThreadgroupMemoryLength() as u32,
            // `threadExecutionWidth` belongs to a compiled pipeline, but the
            // GPUs that can require full SIMD-groups run them 32 wide.
            subgroup_size: full_subgroups(device).map_or(0, |fs| fs.min_size),
            full_subgroups: full_subgroups(device),
            indirect_draw: true,
            binding_array: objc2::available!(macos = 13.0, ios = 16.0)
                && device.argumentBuffersSupport() == metal::MTLArgumentBuffersTier::Tier2,
            ray_query: if !objc2::available!(macos = 13.0, ios = 16.0) {
                crate::ShaderVisibility::empty()
            } else if device.supportsFamily(metal::MTLGPUFamily::Apple6) {
                crate::ShaderVisibility::all()
            } else if device.supportsFamily(metal::MTLGPUFamily::Mac2)
                || device.supportsFamily(metal::MTLGPUFamily::Metal3)
            {
                crate::ShaderVisibility::COMPUTE
            } else {
                crate::ShaderVisibility::empty()
            },
            sample_count_mask: (0u32..7)
                .map(|v| 1 << v)
                .filter(|&count| device.supportsTextureSampleCount(count as _))
                .sum(),
            dual_source_blending: true,
            // Metal Shading Language supports half-precision floats on all supported devices.
            shader_float16: true,
            shader_bfloat16: bfloat16,
            // MSL provides `dot4U8Packed`-equivalent math via packed char vectors.
            shader_integer_dot_product: true,
            shader_float32_atomic: float32_atomic,
            timing: find_timestamp_counter_set(device).is_some(),
            cooperative_matrix: if device.supportsFamily(metal::MTLGPUFamily::Apple7)
                || device.supportsFamily(metal::MTLGPUFamily::Mac2)
                || device.supportsFamily(metal::MTLGPUFamily::Metal3)
            {
                crate::CooperativeMatrix {
                    f32_shapes: vec![[8, 8, 8]],
                    f16_f32_shapes: if device.supportsFamily(metal::MTLGPUFamily::Apple7) {
                        vec![[8, 8, 8]]
                    } else {
                        Vec::new()
                    },
                    bf16_f32_shapes: if bfloat16 {
                        vec![[8, 8, 8]]
                    } else {
                        Vec::new()
                    },
                    workgroup: crate::WorkgroupCooperativeMatrix::default(),
                }
            } else {
                crate::CooperativeMatrix::default()
            },
        }
    }

    pub fn device_information(&self) -> &crate::DeviceInformation {
        &self.device_information
    }

    pub fn enumerate() -> Result<Vec<crate::DeviceReport>, crate::NotSupportedError> {
        Ok(Self::inspect_devices(None))
    }

    pub fn enumerate_devices(&self) -> Vec<crate::DeviceReport> {
        let default_id = {
            use metal::MTLDevice as _;
            self.device.lock().unwrap().registryID()
        };
        Self::inspect_devices(Some(default_id))
    }

    fn inspect_devices(default_registry_id: Option<u64>) -> Vec<crate::DeviceReport> {
        use metal::MTLDevice as _;
        let devices = metal::MTLCopyAllDevices();
        devices
            .iter()
            .map(|device| {
                let registry_id = device.registryID();
                let is_default = default_registry_id.is_some_and(|id| id == registry_id);
                let caps = Self::device_capabilities(&device);
                crate::DeviceReport {
                    device_id: registry_id as u32,
                    information: crate::DeviceInformation {
                        is_software_emulated: false,
                        device_name: device.name().to_string(),
                        driver_name: "Metal".to_string(),
                        driver_info: String::new(),
                    },
                    status: crate::DeviceReportStatus::Available { is_default, caps },
                }
            })
            .collect()
    }

    /// Get an MTLDevice of this context.
    /// This is platform specific API.
    pub fn metal_device(&self) -> Retained<ProtocolObject<dyn metal::MTLDevice>> {
        self.device.lock().unwrap().clone()
    }

    pub fn memory_stats(&self) -> crate::MemoryStats {
        use metal::MTLDevice as _;
        let device = self.device.lock().unwrap();
        crate::MemoryStats {
            budget: device.recommendedMaxWorkingSetSize(),
            usage: device.currentAllocatedSize() as u64,
        }
    }
}

#[hidden_trait::expose]
impl crate::traits::CommandDevice for Context {
    type CommandEncoder = CommandEncoder;
    type SyncPoint = SyncPoint;

    fn create_command_encoder(&self, desc: super::CommandEncoderDesc) -> CommandEncoder {
        use metal::MTLDevice as _;

        let timing_state = if let Some(ref counter_set) = self.timestamp_counter_set {
            let device = self.device.lock().unwrap();
            let csb_desc = unsafe {
                let desc = metal::MTLCounterSampleBufferDescriptor::new();
                desc.setCounterSet(Some(counter_set));
                desc.setStorageMode(metal::MTLStorageMode::Shared);
                desc.setSampleCount(MAX_TIMESTAMPS);
                desc
            };
            csb_desc.setLabel(&objc2_foundation::NSString::from_str(&format!(
                "{}/counter",
                desc.name
            )));
            Some(TimingState {
                sample_buffer: device
                    .newCounterSampleBufferWithDescriptor_error(&csb_desc)
                    .unwrap(),
                pass_names: Default::default(),
                submitted_count: 0,
                calibration: None,
            })
        } else {
            None
        };

        CommandEncoder {
            raw: None,
            name: desc.name.to_string(),
            queue: Arc::clone(&self.queue),
            enable_debug_groups: self.info.enable_debug_groups,
            enable_dispatch_type: self.info.enable_dispatch_type,
            has_open_debug_group: false,
            timing_state,
        }
    }

    fn destroy_command_encoder(&self, _command_encoder: &mut CommandEncoder) {}

    fn submit(&self, encoder: &mut CommandEncoder) -> SyncPoint {
        use metal::MTLCommandBuffer as _;
        if let Some(ref mut timing_state) = encoder.timing_state {
            timing_state
                .pass_names
                .drain_prefix(timing_state.submitted_count);
            timing_state.submitted_count = timing_state.pass_names.len();
            timing_state.calibration = Some(sample_timestamps(&self.device.lock().unwrap()));
        }
        let cmd_buf = encoder.finish();
        cmd_buf.commit();
        SyncPoint { cmd_buf }
    }

    fn wait_for(&self, sp: &SyncPoint, timeout_ms: u32) -> Result<bool, crate::DeviceError> {
        use metal::MTLCommandBuffer as _;

        if timeout_ms == !0 {
            sp.cmd_buf.waitUntilCompleted();
        }

        let start = time::Instant::now();
        loop {
            match sp.cmd_buf.status() {
                metal::MTLCommandBufferStatus::Completed => {
                    // The status reads `Completed` before the completed
                    // handlers have run. Until they have, API validation
                    // still tracks the resources the command buffer used,
                    // and aborts if one is destroyed. The GPU work is over,
                    // so this wait is short.
                    if self.info.validation {
                        sp.cmd_buf.waitUntilCompleted();
                    }
                    return Ok(true);
                }
                metal::MTLCommandBufferStatus::Error => return Err(crate::DeviceError::DeviceLost),
                _ => {}
            }
            if start.elapsed().as_millis() >= timeout_ms as u128 {
                return Ok(false);
            }
            thread::sleep(time::Duration::from_millis(1));
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        use metal::MTLCaptureScope as _;
        if let Some(capture_manager) = self.capture.take() {
            if let Some(scope) = capture_manager.defaultCaptureScope() {
                scope.endScope();
            }
            capture_manager.stopCapture();
        }
    }
}

fn make_bottom_level_acceleration_structure_desc(
    meshes: &[crate::AccelerationStructureMesh],
    updatable: bool,
) -> Retained<metal::MTLPrimitiveAccelerationStructureDescriptor> {
    assert!(
        objc2::available!(macos = 13.0, ios = 16.0),
        "Metal geometry transforms require macOS 13+ or iOS 16+"
    );
    let mut geometry_descriptors = Vec::with_capacity(meshes.len());
    for mesh in meshes {
        geometry_descriptors.push(unsafe {
            let descriptor = metal::MTLAccelerationStructureTriangleGeometryDescriptor::new();
            descriptor.setOpaque(mesh.is_opaque);
            descriptor.setVertexBuffer(Some(mesh.vertex_data.buffer.as_ref()));
            descriptor.setVertexBufferOffset(mesh.vertex_data.offset as usize);
            descriptor.setVertexStride(mesh.vertex_stride as _);
            descriptor.setTriangleCount(mesh.triangle_count as _);
            if let Some(index_type) = mesh.index_type {
                descriptor.setIndexBuffer(Some(mesh.index_data.buffer.as_ref()));
                descriptor.setIndexBufferOffset(mesh.index_data.offset as usize);
                descriptor.setIndexType(map_index_type(index_type));
            }
            let (_, attribute_format) = map_vertex_format(mesh.vertex_format);
            descriptor.setVertexFormat(attribute_format);
            if !mesh.transform_data.buffer.raw.is_null() {
                descriptor.setTransformationMatrixBuffer(Some(mesh.transform_data.buffer.as_ref()));
                descriptor.setTransformationMatrixBufferOffset(mesh.transform_data.offset as usize);
            }
            Retained::cast_unchecked(descriptor)
        });
    }

    let geometry_descriptor_array =
        objc2_foundation::NSArray::from_retained_slice(&geometry_descriptors);
    let accel_descriptor = metal::MTLPrimitiveAccelerationStructureDescriptor::descriptor();
    accel_descriptor.setGeometryDescriptors(Some(&geometry_descriptor_array));
    if updatable {
        accel_descriptor.setUsage(metal::MTLAccelerationStructureUsage::Refit);
    }
    accel_descriptor
}
