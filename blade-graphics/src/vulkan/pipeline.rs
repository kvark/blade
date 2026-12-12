use ash::vk;
use naga::back::spv;
use std::{ffi, mem, str, sync, sync::atomic};

const DUMP_PREFIX: Option<&str> = None;

struct CompiledShader<'a> {
    vk_module: vk::ShaderModule,
    _entry_point: ffi::CString,
    create_info: vk::PipelineShaderStageCreateInfo<'a>,
    attribute_mappings: Vec<crate::VertexAttributeMapping>,
    wg_size: [u32; 3],
}

impl super::Context {
    fn lock_pipeline_compiler(&self) -> Option<sync::MutexGuard<'static, ()>> {
        // Quest 3S / Adreno 740 (driver 0x80345009, build 810c66ceb7) can
        // crash in libllvm-qgl's pass lookup during concurrent compilation.
        // The compiler's registry is process-global: compute and graphics
        // compilation must share this lock across devices/contexts too.
        // Keep SPIR-V generation and other Vulkan calls outside the lock.
        static COMPILER: sync::Mutex<()> = sync::Mutex::new(());
        self.device
            .workarounds
            .serialize_pipeline_creation
            .then(|| COMPILER.lock().unwrap_or_else(|error| error.into_inner()))
    }

    fn make_spv_options(&self, data_layouts: &[&crate::ShaderDataLayout]) -> spv::Options<'_> {
        // collect all the array bindings into overrides
        let mut binding_map = spv::BindingMap::default();
        for (group_index, layout) in data_layouts.iter().enumerate() {
            for (binding_index, &(_, binding)) in layout.bindings.iter().enumerate() {
                let binding_array_size = match binding {
                    crate::ShaderBinding::TextureArray { count }
                    | crate::ShaderBinding::BufferArray { count }
                    | crate::ShaderBinding::AccelerationStructureArray { count } => Some(count),
                    _ => None,
                };
                let rb = naga::ResourceBinding {
                    group: group_index as u32,
                    binding: binding_index as u32,
                };
                binding_map.insert(
                    rb,
                    spv::BindingInfo {
                        descriptor_set: group_index as u32,
                        binding: binding_index as u32,
                        binding_array_size,
                    },
                );
            }
        }

        spv::Options {
            lang_version: match self.device.ray_tracing {
                // Required for ray queries
                Some(_) => (1, 4),
                None => (1, 3),
            },
            flags: self.naga_flags,
            fake_missing_bindings: false,
            binding_map,
            // Permitted to be `None`: naga then emits the SPIR-V
            // `DotProduct`/`DotProductInput4x8BitPacked` capabilities and the
            // `OpSDot`/`OpUDot` instructions for the `dot4I8Packed`/`dot4U8Packed`
            // builtins, matching the enabled
            // `PhysicalDeviceShaderIntegerDotProductFeaturesKHR`.
            capabilities: None,
            bounds_check_policies: naga::proc::BoundsCheckPolicies::default(),
            zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
            force_loop_bounding: false,
            ray_query_initialization_tracking: false,
            trace_ray_argument_validation: false,
            use_storage_input_output_16: false,
            debug_info: None,
            task_dispatch_limits: None,
            mesh_shader_primitive_indices_clamp: true,
            emit_int_div_checks: false,
            use_vulkan_memory_model: self.vulkan_memory_model,
        }
    }

    fn load_shader(
        &self,
        sf: crate::ShaderFunction,
        naga_options_base: &spv::Options,
        group_layouts: &[&crate::ShaderDataLayout],
        group_infos: &mut [crate::ShaderDataInfo],
        vertex_fetch_states: &[crate::VertexFetchState],
    ) -> CompiledShader<'_> {
        let (mut module, module_info) = sf.resolve_entry_point();
        crate::shader::validate_workgroup_matrices(&module, &module_info, &self.capabilities())
            .expect("invalid workgroup cooperative matrix pipeline");
        let stage = module.entry_points[0].stage;
        let wg_size = module.entry_points[0].workgroup_size;
        let workgroup_options;
        let naga_options_base = if naga::back::uses_workgroup_cooperative_matrix(&module) {
            workgroup_options = spv::Options {
                lang_version: (1, 6),
                ..naga_options_base.clone()
            };
            &workgroup_options
        } else {
            naga_options_base
        };
        crate::Shader::fill_resource_bindings(
            &mut module,
            group_infos,
            stage,
            module_info.get_entry_point(0),
            group_layouts,
        );
        let attribute_mappings =
            crate::Shader::fill_vertex_locations(&mut module, 0, vertex_fetch_states);

        let pipeline_options = spv::PipelineOptions {
            shader_stage: stage,
            entry_point: sf.entry_point.to_string(),
        };
        let file_path;
        let file_name_str;
        let mut naga_options_debug;
        let naga_options = if let Some(ref temp_dir) = self.shader_debug_path {
            use std::{
                fs,
                hash::{DefaultHasher, Hash as _, Hasher as _},
            };
            let mut hasher = DefaultHasher::new();
            sf.shader.source.hash(&mut hasher);
            file_path = temp_dir.join(format!("{}-{:x}.wgsl", sf.entry_point, hasher.finish()));
            let _ = fs::write(&file_path, &sf.shader.source);

            naga_options_debug = naga_options_base.clone();
            file_name_str = file_path.to_string_lossy().into_owned();
            naga_options_debug.debug_info = Some(naga::back::spv::DebugInfo {
                source_code: &sf.shader.source,
                file_name: &file_name_str,
                //TODO: switch to WGSL once NSight Graphics recognizes it
                language: naga::back::spv::SourceLanguage::GLSL,
            });
            &naga_options_debug
        } else {
            naga_options_base
        };

        let spv =
            spv::write_vec(&module, &module_info, naga_options, Some(&pipeline_options)).unwrap();

        if let Some(dump_prefix) = DUMP_PREFIX {
            let mut file_name = String::new();
            for i in 1.. {
                file_name = format!("{}{}_{:?}{}.spv", dump_prefix, sf.entry_point, stage, i);
                if !std::path::Path::new(&file_name).exists() {
                    break;
                }
            }
            let spv_bytes =
                unsafe { std::slice::from_raw_parts(spv.as_ptr() as *const u8, spv.len() * 4) };
            println!("Dumping {}", file_name);
            std::fs::write(file_name, spv_bytes).unwrap();
        }

        let vk_info = vk::ShaderModuleCreateInfo::default().code(&spv);

        let vk_module = unsafe {
            self.device
                .core
                .create_shader_module(&vk_info, None)
                .unwrap()
        };

        let vk_stage = match stage {
            naga::ShaderStage::Compute => vk::ShaderStageFlags::COMPUTE,
            naga::ShaderStage::Vertex => vk::ShaderStageFlags::VERTEX,
            naga::ShaderStage::Fragment => vk::ShaderStageFlags::FRAGMENT,
            _ => panic!("Unsupported shader stage: {:?}", stage),
        };

        let entry_point = ffi::CString::new(sf.entry_point).unwrap();
        let create_info = vk::PipelineShaderStageCreateInfo {
            stage: vk_stage,
            module: vk_module,
            p_name: entry_point.as_ptr(),
            ..Default::default()
        };

        CompiledShader {
            vk_module,
            _entry_point: entry_point,
            create_info,
            attribute_mappings,
            wg_size,
        }
    }

    fn create_descriptor_set_layout(
        &self,
        layout: &crate::ShaderDataLayout,
        info: &crate::ShaderDataInfo,
    ) -> super::DescriptorSetLayout {
        assert!(layout.bindings.len() <= crate::limits::RESOURCES_IN_GROUP as usize);
        let unique_id = self
            .next_descriptor_layout_id
            .fetch_add(1, atomic::Ordering::Relaxed);
        if info.visibility.is_empty() {
            // we need to have a valid `VkDescriptorSetLayout` regardless
            return super::DescriptorSetLayout {
                raw: unsafe {
                    self.device
                        .core
                        .create_descriptor_set_layout(&Default::default(), None)
                        .unwrap()
                },
                unique_id,
                ..Default::default()
            };
        }

        let stage_flags = map_shader_visibility(info.visibility);
        let mut vk_bindings = Vec::with_capacity(layout.bindings.len());
        let mut template_entries = Vec::with_capacity(layout.bindings.len());
        let mut template_offsets = Vec::with_capacity(layout.bindings.len());
        let mut binding_flags = Vec::with_capacity(layout.bindings.len());
        let mut descriptor_counts = super::descriptor::DescriptorCounts::default();
        let mut inline_uniform_mask = 0u64;
        let mut update_offset = 0;
        for (binding_index, (&(_, binding), &access)) in layout
            .bindings
            .iter()
            .zip(info.binding_access.iter())
            .enumerate()
        {
            let (descriptor_type, descriptor_size, descriptor_count, flag) = match binding {
                crate::ShaderBinding::Texture => (
                    if access.is_empty() {
                        vk::DescriptorType::SAMPLED_IMAGE
                    } else {
                        vk::DescriptorType::STORAGE_IMAGE
                    },
                    mem::size_of::<vk::DescriptorImageInfo>(),
                    1u32,
                    vk::DescriptorBindingFlags::empty(),
                ),
                crate::ShaderBinding::TextureArray { count } => (
                    if access.is_empty() {
                        vk::DescriptorType::SAMPLED_IMAGE
                    } else {
                        vk::DescriptorType::STORAGE_IMAGE
                    },
                    mem::size_of::<vk::DescriptorImageInfo>(),
                    count,
                    vk::DescriptorBindingFlags::PARTIALLY_BOUND,
                ),
                crate::ShaderBinding::Sampler => (
                    vk::DescriptorType::SAMPLER,
                    mem::size_of::<vk::DescriptorImageInfo>(),
                    1u32,
                    vk::DescriptorBindingFlags::empty(),
                ),
                crate::ShaderBinding::Buffer => (
                    vk::DescriptorType::STORAGE_BUFFER,
                    mem::size_of::<vk::DescriptorBufferInfo>(),
                    1u32,
                    vk::DescriptorBindingFlags::empty(),
                ),
                crate::ShaderBinding::BufferArray { count } => (
                    vk::DescriptorType::STORAGE_BUFFER,
                    mem::size_of::<vk::DescriptorBufferInfo>(),
                    count,
                    vk::DescriptorBindingFlags::PARTIALLY_BOUND,
                ),
                crate::ShaderBinding::AccelerationStructure => (
                    vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
                    mem::size_of::<vk::AccelerationStructureKHR>(),
                    1u32,
                    vk::DescriptorBindingFlags::empty(),
                ),
                crate::ShaderBinding::AccelerationStructureArray { count } => (
                    vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
                    mem::size_of::<vk::AccelerationStructureKHR>(),
                    count,
                    vk::DescriptorBindingFlags::PARTIALLY_BOUND,
                ),
                crate::ShaderBinding::Plain { size } => {
                    if size <= self.device.max_inline_uniform_block_size {
                        (
                            vk::DescriptorType::INLINE_UNIFORM_BLOCK_EXT,
                            1,
                            size,
                            vk::DescriptorBindingFlags::empty(),
                        )
                    } else {
                        (
                            vk::DescriptorType::UNIFORM_BUFFER,
                            mem::size_of::<vk::DescriptorBufferInfo>(),
                            1u32,
                            vk::DescriptorBindingFlags::empty(),
                        )
                    }
                }
            };
            if descriptor_type == vk::DescriptorType::INLINE_UNIFORM_BLOCK_EXT {
                assert_eq!(
                    descriptor_count % 4,
                    0,
                    "Inline uniform block binding {} size must be 4-byte aligned, got {}",
                    binding_index,
                    descriptor_count
                );
                inline_uniform_mask |= 1 << binding_index;
            }
            descriptor_counts.add(descriptor_type, descriptor_count);

            vk_bindings.push(vk::DescriptorSetLayoutBinding {
                binding: binding_index as u32,
                descriptor_type,
                descriptor_count,
                stage_flags,
                ..Default::default()
            });
            template_entries.push(vk::DescriptorUpdateTemplateEntryKHR {
                dst_binding: binding_index as u32,
                dst_array_element: 0,
                descriptor_count,
                descriptor_type,
                offset: update_offset,
                stride: descriptor_size,
            });
            binding_flags.push(flag);
            template_offsets.push(update_offset as u32);
            update_offset += descriptor_size * descriptor_count as usize;
        }

        let mut binding_flags_info =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
        let set_layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(&vk_bindings)
            .push_next(&mut binding_flags_info);
        let raw = unsafe {
            self.device
                .core
                .create_descriptor_set_layout(&set_layout_info, None)
                .unwrap()
        };

        let template_create_info = vk::DescriptorUpdateTemplateCreateInfo::default()
            .descriptor_update_entries(&template_entries)
            .template_type(vk::DescriptorUpdateTemplateTypeKHR::DESCRIPTOR_SET)
            .descriptor_set_layout(raw);
        let update_template = unsafe {
            self.device
                .core
                .create_descriptor_update_template(&template_create_info, None)
                .unwrap()
        };

        super::DescriptorSetLayout {
            raw,
            unique_id,
            update_template,
            template_size: update_offset as u32,
            template_offsets: template_offsets.into_boxed_slice(),
            array_counts: layout
                .bindings
                .iter()
                .map(|&(_, binding)| match binding {
                    crate::ShaderBinding::BufferArray { count }
                    | crate::ShaderBinding::TextureArray { count }
                    | crate::ShaderBinding::AccelerationStructureArray { count } => count,
                    _ => 0,
                })
                .collect(),
            descriptor_counts,
            inline_uniform_mask,
        }
    }

    fn create_pipeline_layout(
        &self,
        group_layouts: &[&crate::ShaderDataLayout],
        group_infos: &[crate::ShaderDataInfo],
    ) -> super::PipelineLayout {
        let mut descriptor_set_layouts = Vec::with_capacity(group_layouts.len());
        let mut vk_set_layouts = Vec::with_capacity(group_layouts.len());
        for (&layout, info) in group_layouts.iter().zip(group_infos) {
            let dsl = self.create_descriptor_set_layout(layout, info);
            vk_set_layouts.push(dsl.raw);
            descriptor_set_layouts.push(dsl);
        }

        let vk_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&vk_set_layouts);
        let raw = unsafe {
            self.device
                .core
                .create_pipeline_layout(&vk_info, None)
                .unwrap()
        };

        super::PipelineLayout {
            raw,
            descriptor_set_layouts,
        }
    }

    fn destroy_pipeline_layout(&self, layout: &mut super::PipelineLayout) {
        unsafe {
            self.device
                .core
                .destroy_pipeline_layout(mem::take(&mut layout.raw), None);
        }
        for dsl in layout.descriptor_set_layouts.drain(..) {
            unsafe {
                self.device
                    .core
                    .destroy_descriptor_set_layout(dsl.raw, None);
            }
            if !dsl.is_empty() {
                unsafe {
                    self.device
                        .core
                        .destroy_descriptor_update_template(dsl.update_template, None);
                }
            }
        }
    }
}

#[hidden_trait::expose]
impl crate::traits::ShaderDevice for super::Context {
    type ComputePipeline = super::ComputePipeline;
    type RenderPipeline = super::RenderPipeline;

    fn create_compute_pipeline(&self, desc: crate::ComputePipelineDesc) -> super::ComputePipeline {
        let mut group_infos = desc
            .data_layouts
            .iter()
            .map(|layout| layout.to_info())
            .collect::<Vec<_>>();

        let options = self.make_spv_options(desc.data_layouts);
        let cs = self.load_shader(
            desc.compute,
            &options,
            desc.data_layouts,
            &mut group_infos,
            &[],
        );

        let layout = self.create_pipeline_layout(desc.data_layouts, &group_infos);

        let mut stage = cs.create_info;
        let mut required_subgroup_size =
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        if let Some(size) = desc.full_subgroup_size {
            assert!(
                self.full_subgroups
                    .is_some_and(|caps| caps.supports(size, cs.wg_size)),
                "compute pipeline '{}' cannot require full subgroups of {size}",
                desc.name
            );
            required_subgroup_size.required_subgroup_size = size;
            stage = stage.push_next(&mut required_subgroup_size);
            stage.flags |= vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS;
        }
        let mut create_info = vk::ComputePipelineCreateInfo::default()
            .layout(layout.raw)
            .stage(stage);

        if self.device.pipeline_executable_properties.is_some() {
            create_info.flags |= vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR;
        }

        let mut raw_vec = unsafe {
            let _compiler_guard = self.lock_pipeline_compiler();
            self.device
                .core
                .create_compute_pipelines(vk::PipelineCache::null(), &[create_info], None)
                .unwrap_or_else(|(_, err)| {
                    panic!("Failed to create compute pipeline '{}': {err:?}", desc.name)
                })
        };
        let raw = raw_vec.pop().unwrap();

        unsafe { self.device.core.destroy_shader_module(cs.vk_module, None) };

        if let Some(ref ext) = self.device.shader_info
            && let Ok(statistics) =
                unsafe { ext.get_shader_info_statistics(raw, vk::ShaderStageFlags::COMPUTE) }
        {
            let ru = &statistics.resource_usage;
            log::info!(
                "Compute pipeline '{}' uses: {} VGPRs, {} SGPRs",
                desc.name,
                ru.num_used_vgprs,
                ru.num_used_sgprs,
            );
        }

        if !desc.name.is_empty() {
            self.set_object_name(raw, desc.name);
        }
        super::ComputePipeline {
            raw,
            layout,
            wg_size: cs.wg_size,
        }
    }

    fn get_pipeline_statistics(
        &self,
        pipeline: &super::ComputePipeline,
    ) -> Option<crate::ComputePipelineStatistics> {
        let ext = self.device.pipeline_executable_properties.as_ref()?;
        let pipeline_info = vk::PipelineInfoKHR::default().pipeline(pipeline.raw);
        let properties = unsafe { ext.get_pipeline_executable_properties(&pipeline_info) }.ok()?;
        if properties.is_empty() {
            return None;
        }
        let executables = properties
            .iter()
            .enumerate()
            .map(|(i, props)| {
                let mut executable = crate::PipelineExecutableStatistics {
                    name: props
                        .name_as_c_str()
                        .ok()
                        .filter(|name| !name.is_empty())
                        .map(|name| name.to_string_lossy().into_owned()),
                    subgroup_size: (props.subgroup_size != 0).then_some(props.subgroup_size),
                    ..Default::default()
                };
                let exec_info = vk::PipelineExecutableInfoKHR::default()
                    .pipeline(pipeline.raw)
                    .executable_index(i as u32);
                if let Ok(statistics) =
                    unsafe { ext.get_pipeline_executable_statistics(&exec_info) }
                {
                    for stat in &statistics {
                        apply_executable_statistic(&mut executable, self.device.driver_id, stat);
                    }
                }
                executable
            })
            .collect();
        Some(crate::ComputePipelineStatistics {
            max_workgroup_invocations: None,
            executables,
        })
    }

    fn destroy_compute_pipeline(&self, pipeline: &mut super::ComputePipeline) {
        self.destroy_pipeline_layout(&mut pipeline.layout);
        unsafe {
            self.device.core.destroy_pipeline(pipeline.raw, None);
        }
    }

    fn create_render_pipeline(&self, desc: crate::RenderPipelineDesc) -> super::RenderPipeline {
        assert!(
            self.device.dynamic_rendering.is_some(),
            "render pipelines require VK_KHR_dynamic_rendering"
        );
        let mut group_infos = desc
            .data_layouts
            .iter()
            .map(|layout| layout.to_info())
            .collect::<Vec<_>>();

        let options = self.make_spv_options(desc.data_layouts);
        let vs = self.load_shader(
            desc.vertex,
            &options,
            desc.data_layouts,
            &mut group_infos,
            desc.vertex_fetches,
        );
        let fs = desc.fragment.map(|desc_fragment| {
            self.load_shader(
                desc_fragment,
                &options,
                desc.data_layouts,
                &mut group_infos,
                &[],
            )
        });

        let mut stages = [vs.create_info, vk::PipelineShaderStageCreateInfo::default()];
        let mut stage_count = 1;
        if let Some(ref fs) = fs {
            stages[1] = fs.create_info;
            stage_count += 1;
        }
        let stages = &stages[..stage_count]; // 'dynamic' stack allocated array

        let layout = self.create_pipeline_layout(desc.data_layouts, &group_infos);

        let vertex_buffers = desc
            .vertex_fetches
            .iter()
            .enumerate()
            .map(|(i, vf)| vk::VertexInputBindingDescription {
                binding: i as u32,
                stride: vf.layout.stride,
                input_rate: if vf.instanced {
                    vk::VertexInputRate::INSTANCE
                } else {
                    vk::VertexInputRate::VERTEX
                },
            })
            .collect::<Vec<_>>();
        let vertex_attributes = vs
            .attribute_mappings
            .into_iter()
            .enumerate()
            .map(|(index, mapping)| {
                let (_, ref at) = desc.vertex_fetches[mapping.buffer_index].layout.attributes
                    [mapping.attribute_index];
                vk::VertexInputAttributeDescription {
                    location: index as u32,
                    binding: mapping.buffer_index as u32,
                    format: super::map_vertex_format(at.format),
                    offset: at.offset,
                }
            })
            .collect::<Vec<_>>();

        let vk_vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&vertex_buffers)
            .vertex_attribute_descriptions(&vertex_attributes);
        let (raw_topology, supports_restart) = map_primitive_topology(desc.primitive.topology);
        let vk_input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(raw_topology)
            .primitive_restart_enable(supports_restart);

        let mut vk_rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(if desc.primitive.wireframe {
                vk::PolygonMode::LINE
            } else {
                vk::PolygonMode::FILL
            })
            .front_face(map_front_face(desc.primitive.front_face))
            .line_width(1.0);
        if let Some(face) = desc.primitive.cull_mode {
            vk_rasterization = vk_rasterization.cull_mode(map_cull_face(face));
        }

        let mut vk_depth_clip_state =
            vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default()
                .depth_clip_enable(false);
        if desc.primitive.unclipped_depth {
            vk_rasterization = vk_rasterization.push_next(&mut vk_depth_clip_state);
        }

        let dynamic_states = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_REFERENCE,
        ];
        let vk_dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let vk_viewport = vk::PipelineViewportStateCreateInfo::default()
            .flags(vk::PipelineViewportStateCreateFlags::empty())
            .scissor_count(1)
            .viewport_count(1);

        let vk_sample_mask = [
            desc.multisample_state.sample_mask as u32,
            (desc.multisample_state.sample_mask >> 32) as u32,
        ];

        let vk_multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::from_raw(
                desc.multisample_state.sample_count,
            ))
            .alpha_to_coverage_enable(desc.multisample_state.alpha_to_coverage)
            .sample_mask(&vk_sample_mask);

        let mut d_format = vk::Format::UNDEFINED;
        let mut s_format = vk::Format::UNDEFINED;
        let mut vk_depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();
        if let Some(ref ds) = desc.depth_stencil {
            let ds_format = super::map_texture_format(ds.format);
            if ds.format.aspects().contains(crate::TexelAspects::DEPTH) {
                d_format = ds_format;
            }
            if ds.format.aspects().contains(crate::TexelAspects::STENCIL) {
                s_format = ds_format;
            }

            if ds.depth_write_enabled || ds.depth_compare != crate::CompareFunction::Always {
                vk_depth_stencil = vk_depth_stencil
                    .depth_test_enable(true)
                    .depth_write_enable(ds.depth_write_enabled)
                    .depth_compare_op(map_comparison(ds.depth_compare));
            }
            if ds.stencil != crate::StencilState::default() {
                let s = &ds.stencil;
                let front = map_stencil_face_state(&s.front, s.read_mask, s.write_mask);
                let back = map_stencil_face_state(&s.back, s.read_mask, s.write_mask);
                vk_depth_stencil = vk_depth_stencil
                    .stencil_test_enable(true)
                    .front(front)
                    .back(back);
            }

            if ds.bias != crate::DepthBiasState::default() {
                vk_rasterization = vk_rasterization
                    .depth_bias_enable(true)
                    .depth_bias_constant_factor(ds.bias.constant as f32)
                    .depth_bias_clamp(ds.bias.clamp)
                    .depth_bias_slope_factor(ds.bias.slope_scale);
            }
        }

        let mut color_formats = Vec::with_capacity(desc.color_targets.len());
        let mut vk_attachments = Vec::with_capacity(desc.color_targets.len());
        for ct in desc.color_targets {
            let mut vk_attachment = vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::from_raw(ct.write_mask.bits()));
            if let Some(ref blend) = ct.blend {
                assert!(
                    !blend.uses_dual_source() || self.dual_source_blending,
                    "Dual-source blending is not supported by this Vulkan device"
                );

                let (color_op, color_src, color_dst) = map_blend_component(&blend.color);
                let (alpha_op, alpha_src, alpha_dst) = map_blend_component(&blend.alpha);
                vk_attachment = vk_attachment
                    .blend_enable(true)
                    .color_blend_op(color_op)
                    .src_color_blend_factor(color_src)
                    .dst_color_blend_factor(color_dst)
                    .alpha_blend_op(alpha_op)
                    .src_alpha_blend_factor(alpha_src)
                    .dst_alpha_blend_factor(alpha_dst);
            }

            color_formats.push(super::map_texture_format(ct.format));
            vk_attachments.push(vk_attachment);
        }
        let vk_color_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&vk_attachments);

        let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_formats)
            .depth_attachment_format(d_format)
            .stencil_attachment_format(s_format);

        let create_info = vk::GraphicsPipelineCreateInfo::default()
            .layout(layout.raw)
            .stages(stages)
            .vertex_input_state(&vk_vertex_input)
            .input_assembly_state(&vk_input_assembly)
            .rasterization_state(&vk_rasterization)
            .viewport_state(&vk_viewport)
            .multisample_state(&vk_multisample)
            .depth_stencil_state(&vk_depth_stencil)
            .color_blend_state(&vk_color_blend)
            .dynamic_state(&vk_dynamic_state)
            .push_next(&mut rendering_info);

        let mut raw_vec = unsafe {
            let _compiler_guard = self.lock_pipeline_compiler();
            self.device
                .core
                .create_graphics_pipelines(vk::PipelineCache::null(), &[create_info], None)
                .unwrap_or_else(|(_, err)| {
                    panic!("Failed to create render pipeline '{}': {err:?}", desc.name)
                })
        };
        let raw = raw_vec.pop().unwrap();

        unsafe { self.device.core.destroy_shader_module(vs.vk_module, None) };
        if let Some(fs) = fs {
            unsafe { self.device.core.destroy_shader_module(fs.vk_module, None) };
        }

        if !desc.name.is_empty() {
            self.set_object_name(raw, desc.name);
        }
        super::RenderPipeline { raw, layout }
    }

    fn destroy_render_pipeline(&self, pipeline: &mut super::RenderPipeline) {
        self.destroy_pipeline_layout(&mut pipeline.layout);
        unsafe {
            self.device.core.destroy_pipeline(pipeline.raw, None);
        }
    }
}

fn apply_executable_statistic(
    executable: &mut crate::PipelineExecutableStatistics,
    driver: vk::DriverId,
    stat: &vk::PipelineExecutableStatisticKHR<'_>,
) {
    use vk::{DriverId as Driver, PipelineExecutableStatisticFormatKHR as Format};

    let Ok(name) = stat.name_as_c_str() else {
        return;
    };
    // The reported format selects the initialized union member.
    let value = match stat.format {
        Format::UINT64 => unsafe { stat.value.u64 },
        Format::INT64 => {
            let Ok(value) = u64::try_from(unsafe { stat.value.i64 }) else {
                return;
            };
            value
        }
        _ => return,
    };
    let count = || u32::try_from(value).ok();

    // Vulkan names are display strings, not portable keys. Mesa's units are
    // defined in src/util/shader_stats.xml and src/nouveau/vulkan/nvk_shader.c.
    // NVIDIA's proprietary names are also reported in nvpro-samples/vk_gltf_renderer.
    match (driver, name.to_bytes()) {
        (Driver::MESA_RADV, b"SGPRs") => executable.allocated_sgprs = count(),
        (Driver::MESA_RADV, b"VGPRs") => executable.allocated_vgprs = count(),
        (Driver::MESA_RADV, b"Spilled SGPRs") => executable.spilled_sgprs = count(),
        (Driver::MESA_RADV, b"Spilled VGPRs") => executable.spilled_vgprs = count(),
        (Driver::MESA_RADV, b"Scratch size") => executable.scratch_bytes_per_subgroup = Some(value),
        (Driver::MESA_NVK, b"Number of GPRs") | (Driver::NVIDIA_PROPRIETARY, b"Register Count") => {
            executable.gprs_per_invocation = count();
        }
        (Driver::MESA_RADV, b"LDS size")
        | (Driver::INTEL_OPEN_SOURCE_MESA, b"Workgroup Memory Size")
        | (Driver::MESA_NVK, b"Shared size")
        | (Driver::NVIDIA_PROPRIETARY, b"Shared Memory Size") => {
            executable.static_workgroup_memory_bytes = Some(value);
        }
        (Driver::MESA_RADV | Driver::INTEL_OPEN_SOURCE_MESA | Driver::MESA_NVK, b"Code size") => {
            executable.code_size_bytes = Some(value)
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::apply_executable_statistic;
    use crate::PipelineExecutableStatistics;
    use ash::vk::{self, DriverId as Driver, PipelineExecutableStatisticFormatKHR as Format};
    use std::ffi::CStr;

    fn unsigned_stat(name: &CStr, value: u64) -> vk::PipelineExecutableStatisticKHR<'static> {
        vk::PipelineExecutableStatisticKHR::default()
            .name(name)
            .unwrap()
            .format(Format::UINT64)
            .value(vk::PipelineExecutableStatisticValueKHR { u64: value })
    }

    fn statistics(
        driver: Driver,
        stats: impl IntoIterator<Item = vk::PipelineExecutableStatisticKHR<'static>>,
    ) -> PipelineExecutableStatistics {
        let mut executable = PipelineExecutableStatistics::default();
        for stat in stats {
            apply_executable_statistic(&mut executable, driver, &stat);
        }
        executable
    }

    #[test]
    fn radv_statistics_keep_units_zeroes_and_integer_precision() {
        let code_bytes = (1 << 53) + 1;
        assert_eq!(
            statistics(
                Driver::MESA_RADV,
                [
                    unsigned_stat(c"SGPRs", 64),
                    unsigned_stat(c"VGPRs", 32),
                    unsigned_stat(c"Spilled SGPRs", 0),
                    unsigned_stat(c"Spilled VGPRs", 2),
                    unsigned_stat(c"Scratch size", 128),
                    unsigned_stat(c"LDS size", 1024),
                    unsigned_stat(c"Code size", code_bytes),
                ],
            ),
            PipelineExecutableStatistics {
                allocated_sgprs: Some(64),
                allocated_vgprs: Some(32),
                spilled_sgprs: Some(0),
                spilled_vgprs: Some(2),
                scratch_bytes_per_subgroup: Some(128),
                static_workgroup_memory_bytes: Some(1024),
                code_size_bytes: Some(code_bytes),
                ..Default::default()
            },
        );
    }

    #[test]
    fn statistics_are_driver_specific() {
        for (driver, name) in [
            (Driver::INTEL_OPEN_SOURCE_MESA, c"Workgroup Memory Size"),
            (Driver::MESA_NVK, c"Shared size"),
            (Driver::NVIDIA_PROPRIETARY, c"Shared Memory Size"),
        ] {
            assert_eq!(
                statistics(driver, [unsigned_stat(name, 16)]).static_workgroup_memory_bytes,
                Some(16),
            );
        }
        for (driver, name) in [
            (Driver::MESA_NVK, c"Number of GPRs"),
            (Driver::NVIDIA_PROPRIETARY, c"Register Count"),
        ] {
            assert_eq!(
                statistics(driver, [unsigned_stat(name, 32)]).gprs_per_invocation,
                Some(32),
            );
        }
        // Turnip's identically named statistic is in dwords, not bytes.
        let code_size = [unsigned_stat(c"Code size", 8)];
        assert_eq!(
            statistics(Driver::MESA_TURNIP, code_size).code_size_bytes,
            None
        );
        assert_eq!(
            statistics(Driver::MESA_NVK, code_size).code_size_bytes,
            Some(8)
        );
        assert_eq!(
            statistics(Driver::INTEL_OPEN_SOURCE_MESA, code_size).code_size_bytes,
            Some(8)
        );
    }

    #[test]
    fn statistics_ignore_unrepresentable_values() {
        let stats = [
            unsigned_stat(c"VGPRs", u64::from(u32::MAX) + 1),
            unsigned_stat(c"Scratch size", 0)
                .format(Format::INT64)
                .value(vk::PipelineExecutableStatisticValueKHR { i64: -1 }),
            unsigned_stat(c"LDS size", 0)
                .format(Format::FLOAT64)
                .value(vk::PipelineExecutableStatisticValueKHR { f64: 2.0 }),
        ];
        assert_eq!(
            statistics(Driver::MESA_RADV, stats),
            PipelineExecutableStatistics::default()
        );
    }
}

fn map_shader_visibility(visibility: crate::ShaderVisibility) -> vk::ShaderStageFlags {
    use crate::ShaderVisibility as Sv;
    use vk::ShaderStageFlags as Flags;

    let mut flags = Flags::empty();
    if visibility.contains(Sv::COMPUTE) {
        flags |= Flags::COMPUTE;
    }
    if visibility.contains(Sv::VERTEX) {
        flags |= Flags::VERTEX;
    }
    if visibility.contains(Sv::FRAGMENT) {
        flags |= Flags::FRAGMENT;
    }

    flags
}

fn map_primitive_topology(topology: crate::PrimitiveTopology) -> (vk::PrimitiveTopology, bool) {
    use crate::PrimitiveTopology as Pt;
    match topology {
        Pt::PointList => (vk::PrimitiveTopology::POINT_LIST, false),
        Pt::LineList => (vk::PrimitiveTopology::LINE_LIST, false),
        Pt::LineStrip => (vk::PrimitiveTopology::LINE_STRIP, true),
        Pt::TriangleList => (vk::PrimitiveTopology::TRIANGLE_LIST, false),
        Pt::TriangleStrip => (vk::PrimitiveTopology::TRIANGLE_STRIP, true),
    }
}

fn map_front_face(front_face: crate::FrontFace) -> vk::FrontFace {
    match front_face {
        crate::FrontFace::Cw => vk::FrontFace::CLOCKWISE,
        crate::FrontFace::Ccw => vk::FrontFace::COUNTER_CLOCKWISE,
    }
}

fn map_cull_face(face: crate::Face) -> vk::CullModeFlags {
    match face {
        crate::Face::Front => vk::CullModeFlags::FRONT,
        crate::Face::Back => vk::CullModeFlags::BACK,
    }
}

fn map_comparison(fun: crate::CompareFunction) -> vk::CompareOp {
    use crate::CompareFunction as Cf;
    match fun {
        Cf::Never => vk::CompareOp::NEVER,
        Cf::Less => vk::CompareOp::LESS,
        Cf::LessEqual => vk::CompareOp::LESS_OR_EQUAL,
        Cf::Equal => vk::CompareOp::EQUAL,
        Cf::GreaterEqual => vk::CompareOp::GREATER_OR_EQUAL,
        Cf::Greater => vk::CompareOp::GREATER,
        Cf::NotEqual => vk::CompareOp::NOT_EQUAL,
        Cf::Always => vk::CompareOp::ALWAYS,
    }
}

fn map_stencil_op(op: crate::StencilOperation) -> vk::StencilOp {
    use crate::StencilOperation as So;
    match op {
        So::Keep => vk::StencilOp::KEEP,
        So::Zero => vk::StencilOp::ZERO,
        So::Replace => vk::StencilOp::REPLACE,
        So::Invert => vk::StencilOp::INVERT,
        So::IncrementClamp => vk::StencilOp::INCREMENT_AND_CLAMP,
        So::IncrementWrap => vk::StencilOp::INCREMENT_AND_WRAP,
        So::DecrementClamp => vk::StencilOp::DECREMENT_AND_CLAMP,
        So::DecrementWrap => vk::StencilOp::DECREMENT_AND_WRAP,
    }
}

fn map_stencil_face_state(
    face: &crate::StencilFaceState,
    compare_mask: u32,
    write_mask: u32,
) -> vk::StencilOpState {
    vk::StencilOpState {
        fail_op: map_stencil_op(face.fail_op),
        pass_op: map_stencil_op(face.pass_op),
        depth_fail_op: map_stencil_op(face.depth_fail_op),
        compare_op: map_comparison(face.compare),
        compare_mask,
        write_mask,
        reference: 0,
    }
}

fn map_blend_factor(factor: crate::BlendFactor) -> vk::BlendFactor {
    use crate::BlendFactor as Bf;
    match factor {
        Bf::Zero => vk::BlendFactor::ZERO,
        Bf::One => vk::BlendFactor::ONE,
        Bf::Src => vk::BlendFactor::SRC_COLOR,
        Bf::OneMinusSrc => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        Bf::SrcAlpha => vk::BlendFactor::SRC_ALPHA,
        Bf::OneMinusSrcAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        Bf::Dst => vk::BlendFactor::DST_COLOR,
        Bf::OneMinusDst => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        Bf::DstAlpha => vk::BlendFactor::DST_ALPHA,
        Bf::OneMinusDstAlpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        Bf::SrcAlphaSaturated => vk::BlendFactor::SRC_ALPHA_SATURATE,
        Bf::Constant => vk::BlendFactor::CONSTANT_COLOR,
        Bf::OneMinusConstant => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        Bf::Src1 => vk::BlendFactor::SRC1_COLOR,
        Bf::OneMinusSrc1 => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        Bf::Src1Alpha => vk::BlendFactor::SRC1_ALPHA,
        Bf::OneMinusSrc1Alpha => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
    }
}

fn map_blend_op(operation: crate::BlendOperation) -> vk::BlendOp {
    use crate::BlendOperation as Bo;
    match operation {
        Bo::Add => vk::BlendOp::ADD,
        Bo::Subtract => vk::BlendOp::SUBTRACT,
        Bo::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        Bo::Min => vk::BlendOp::MIN,
        Bo::Max => vk::BlendOp::MAX,
    }
}

fn map_blend_component(
    component: &crate::BlendComponent,
) -> (vk::BlendOp, vk::BlendFactor, vk::BlendFactor) {
    let op = map_blend_op(component.operation);
    let src = map_blend_factor(component.src_factor);
    let dst = map_blend_factor(component.dst_factor);
    (op, src, dst)
}
