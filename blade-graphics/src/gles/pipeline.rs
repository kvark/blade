use glow::HasContext as _;
use naga::back::glsl;

fn separate<T: PartialEq>(mut iter: impl Iterator<Item = T>) -> bool {
    if let Some(first) = iter.next() {
        iter.all(|el| el == first)
    } else {
        false
    }
}

fn conflate<T: PartialEq>(iter: impl Iterator<Item = T> + Clone) -> Box<[T]> {
    if separate(iter.clone()) {
        iter.collect()
    } else {
        iter.take(1).collect()
    }
}

/// WebGL2 links uniform blocks by name. Naga gives each entry point a different
/// generated block name for the same global, so make that name stable across stages.
fn unify_uniform_block_names(
    source: &mut String,
    reflection: &mut glsl::ReflectionInfo,
    module: &naga::Module,
) {
    for (&handle, glsl_name) in reflection.uniforms.iter_mut() {
        let Some(ref var_name) = module.global_variables[handle].name else {
            continue;
        };
        let block_name = format!("{}_block", var_name.trim_end_matches('_'));
        if glsl_name.as_str() != block_name {
            *source = source.replacen(glsl_name.as_str(), &block_name, 1);
            *glsl_name = block_name;
        }
    }
}

pub(super) type PipelineBindings =
    Box<dyn FnOnce(&glow::Context, &mut super::PipelineInner) + Send + Sync>;

impl super::Context {
    #[cfg(target_arch = "wasm32")]
    pub fn supports_parallel_shader_compile(&self) -> bool {
        self.lock()
            .supported_extensions()
            .contains("KHR_parallel_shader_compile")
    }

    #[cfg(target_arch = "wasm32")]
    pub fn create_render_pipeline_deferred(
        &self,
        desc: crate::RenderPipelineDesc,
    ) -> super::RenderPipeline {
        self.build_render_pipeline(desc, self.supports_parallel_shader_compile())
    }

    #[cfg(target_arch = "wasm32")]
    pub fn poll_render_pipeline(&self, pipeline: &mut super::RenderPipeline) -> bool {
        if pipeline.finish.is_none() {
            return true;
        }
        let gl = self.lock();
        if !unsafe { gl.get_program_completion_status(pipeline.inner.program) } {
            return false;
        }
        if let Some(finish) = pipeline.finish.take() {
            finish(&gl, &mut pipeline.inner);
        }
        true
    }

    unsafe fn create_pipeline(
        &self,
        shaders: &[crate::ShaderFunction],
        group_layouts: &[&crate::ShaderDataLayout],
        vertex_fetch_states: &[crate::VertexFetchState],
        name: &str,
        extra_flags: glsl::WriterFlags,
        defer: bool,
    ) -> (super::PipelineInner, Option<PipelineBindings>) {
        unsafe {
            let gl = self.lock();
            let force_explicit_bindings = self
                .capabilities
                .contains(super::Capabilities::BUFFER_STORAGE);
            let mut naga_options = glsl::Options {
                version: glsl::Version::Embedded {
                    version: if force_explicit_bindings { 320 } else { 300 },
                    is_webgl: cfg!(target_arch = "wasm32"),
                },
                writer_flags: extra_flags | glsl::WriterFlags::ADJUST_COORDINATE_SPACE,
                binding_map: Default::default(),
                zero_initialize_workgroup_memory: false,
            };

            let mut group_mappings = group_layouts
                .iter()
                .map(|layout| super::ShaderDataMapping {
                    targets: vec![Vec::new(); layout.bindings.len()].into_boxed_slice(),
                })
                .collect::<Box<[_]>>();
            if force_explicit_bindings {
                let mut num_textures = 0u32;
                let mut num_samplers = 0u32;
                let mut num_buffers = 0u32;
                for (group_index, (data_mapping, &layout)) in group_mappings
                    .iter_mut()
                    .zip(group_layouts.iter())
                    .enumerate()
                {
                    for (binding_index, (slot_list, layout_binding)) in data_mapping
                        .targets
                        .iter_mut()
                        .zip(layout.bindings.iter())
                        .enumerate()
                    {
                        let target = match layout_binding.1 {
                            crate::ShaderBinding::Texture => {
                                num_textures += 1;
                                num_textures - 1
                            }
                            crate::ShaderBinding::Sampler => {
                                num_samplers += 1;
                                num_samplers - 1
                            }
                            crate::ShaderBinding::Buffer => {
                                num_buffers += 1;
                                num_buffers - 1
                            }
                            crate::ShaderBinding::TextureArray { .. }
                            | crate::ShaderBinding::BufferArray { .. }
                            | crate::ShaderBinding::AccelerationStructure
                            | crate::ShaderBinding::AccelerationStructureArray { .. } => {
                                unimplemented!()
                            }
                            crate::ShaderBinding::Plain { .. } => {
                                num_buffers += 1;
                                num_buffers - 1
                            }
                        };

                        let rb = naga::ResourceBinding {
                            group: group_index as u32,
                            binding: binding_index as u32,
                        };
                        naga_options.binding_map.insert(rb, target as u8);
                        slot_list.push(target);
                    }
                }
                log::info!(
                    "Detected {} textures, {} samples, and {} buffers",
                    num_textures,
                    num_samplers,
                    num_buffers
                );
            }

            let program = gl.create_program().unwrap();
            if !name.is_empty() {
                #[cfg(not(target_arch = "wasm32"))]
                if gl.supports_debug() {
                    gl.object_label(
                        glow::PROGRAM,
                        std::mem::transmute::<glow::NativeProgram, u32>(program),
                        Some(name),
                    );
                }
            }

            let mut baked_shaders = Vec::with_capacity(shaders.len());
            let mut group_infos = group_layouts
                .iter()
                .map(|layout| layout.to_info())
                .collect::<Vec<_>>();
            let mut attributes = Vec::new();

            for &sf in shaders {
                let ep_index = sf.entry_point_index();
                let ep = &sf.shader.module.entry_points[ep_index];
                let _ = sf.shader.source;

                let (mut module, module_info) = sf.shader.resolve_constants(sf.constants);
                if force_explicit_bindings {
                    let ep_info = module_info.get_entry_point(ep_index);
                    crate::Shader::fill_resource_bindings(
                        &mut module,
                        &mut group_infos,
                        ep.stage,
                        ep_info,
                        group_layouts,
                    );
                }
                let attribute_mappings = crate::Shader::fill_vertex_locations(
                    &mut module,
                    ep_index,
                    vertex_fetch_states,
                );

                for mapping in attribute_mappings {
                    let vf = &vertex_fetch_states[mapping.buffer_index];
                    let (attrib_name, attrib) = vf.layout.attributes[mapping.attribute_index];

                    let location = attributes.len() as u32;
                    gl.bind_attrib_location(program, location, attrib_name);

                    attributes.push(super::VertexAttributeInfo {
                        attrib,
                        buffer_index: mapping.buffer_index as u32,
                        stride: vf.layout.stride as i32,
                        instanced: vf.instanced,
                    });
                }

                let pipeline_options = glsl::PipelineOptions {
                    shader_stage: ep.stage,
                    entry_point: sf.entry_point.to_string(),
                    multiview: None,
                };
                let mut source = String::new();
                let mut writer = glsl::Writer::new(
                    &mut source,
                    &module,
                    &module_info,
                    &naga_options,
                    &pipeline_options,
                    Default::default(),
                )
                .unwrap();
                let mut reflection = writer.write().unwrap();
                if !force_explicit_bindings {
                    unify_uniform_block_names(&mut source, &mut reflection, &module);
                }

                log::debug!(
                    "Naga generated shader for entry point '{}' and stage {:?}\n{}",
                    sf.entry_point,
                    ep.stage,
                    &source
                );

                let target = match ep.stage {
                    naga::ShaderStage::Vertex => glow::VERTEX_SHADER,
                    naga::ShaderStage::Fragment => glow::FRAGMENT_SHADER,
                    naga::ShaderStage::Compute => glow::COMPUTE_SHADER,
                    _ => panic!("Unsupported shader stage: {:?}", ep.stage),
                };
                let shader = gl.create_shader(target).unwrap();
                gl.shader_source(shader, &source);
                gl.compile_shader(shader);

                if !defer && !gl.get_shader_compile_status(shader) {
                    panic!("Compile: {}", gl.get_shader_info_log(shader));
                }

                gl.attach_shader(program, shader);
                baked_shaders.push((shader, reflection));
            }

            gl.link_program(program);
            log::info!("\tLinked program {:?}", program);

            let mut reflected = Vec::new();
            if !force_explicit_bindings {
                for (sf, (_, reflection)) in shaders.iter().zip(&baked_shaders) {
                    let mut variables = Vec::new();
                    for (name, mapping) in &reflection.texture_mapping {
                        variables.push((name, mapping.texture));
                        if let Some(handle) = mapping.sampler {
                            variables.push((name, handle));
                        }
                    }
                    variables.extend(
                        reflection
                            .uniforms
                            .iter()
                            .map(|(&handle, name)| (name, handle)),
                    );
                    for (name, handle) in variables {
                        let module = &sf.shader.module;
                        let var = &module.global_variables[handle];
                        let var_name = var.name.as_deref().unwrap();
                        let (group, binding, kind) = group_layouts
                            .iter()
                            .enumerate()
                            .find_map(|(group, layout)| {
                                layout.bindings.iter().enumerate().find_map(
                                    |(binding, &(name, kind))| {
                                        (name == var_name).then_some((group, binding, kind))
                                    },
                                )
                            })
                            .unwrap_or_else(|| {
                                panic!("Shader variable {var_name} is not found in the bindings")
                            });
                        reflected.push((
                            name.clone(),
                            module.types[var.ty].name.clone(),
                            group,
                            binding,
                            kind,
                        ));
                    }
                }
            }
            // Attached shaders remain alive in GL until their program is deleted.
            for (shader, _) in baked_shaders {
                gl.delete_shader(shader);
            }
            let finish: PipelineBindings = Box::new(move |gl, inner| {
                let program = inner.program;
                if !gl.get_program_link_status(program) {
                    panic!("Link: {}", gl.get_program_info_log(program));
                }
                if reflected.is_empty() {
                    return;
                }
                gl.use_program(Some(program));
                let mut texture_slots = std::collections::HashMap::new();
                let mut next_texture_slot = 0i32;
                for (name, type_name, group, binding, kind) in reflected {
                    let glsl_name = name.as_str();
                    let targets = &mut inner.group_mappings[group].targets[binding];
                    match kind {
                        crate::ShaderBinding::Texture | crate::ShaderBinding::Sampler => {
                            if let Some(ref location) = gl.get_uniform_location(program, glsl_name)
                            {
                                // GLES texture units are global; Naga may list the same
                                // GLSL sampler name for both the texture and sampler binding.
                                let slot = *texture_slots
                                    .entry(glsl_name.to_string())
                                    .or_insert_with(|| {
                                        let s = next_texture_slot;
                                        gl.uniform_1_i32(Some(location), s);
                                        next_texture_slot += 1;
                                        s
                                    });
                                targets.push(slot as u32);
                            }
                        }
                        crate::ShaderBinding::Buffer => {
                            if let Some(index) =
                                gl.get_shader_storage_block_index(program, glsl_name)
                            {
                                let params = gl.get_program_resource_i32(
                                    program,
                                    glow::SHADER_STORAGE_BLOCK,
                                    index,
                                    &[glow::BUFFER_BINDING],
                                );
                                targets.push(params[0] as u32);
                            }
                        }
                        crate::ShaderBinding::TextureArray { .. }
                        | crate::ShaderBinding::BufferArray { .. }
                        | crate::ShaderBinding::AccelerationStructure
                        | crate::ShaderBinding::AccelerationStructureArray { .. } => {
                            unimplemented!()
                        }
                        crate::ShaderBinding::Plain { size } => {
                            // Naga reflection name first, then the WGSL struct type name.
                            let mut index_opt = gl.get_uniform_block_index(program, glsl_name);
                            if index_opt.is_none() {
                                if let Some(ref type_name) = type_name {
                                    index_opt = gl.get_uniform_block_index(program, type_name);
                                }
                            }

                            let index = index_opt.unwrap_or_else(|| {
                                let num_blocks = gl.get_program_parameter_i32(
                                    program,
                                    glow::ACTIVE_UNIFORM_BLOCKS,
                                );
                                let mut available_blocks = String::new();
                                for i in 0..num_blocks {
                                    let name = gl.get_active_uniform_block_name(program, i as u32);
                                    available_blocks.push_str(&format!("'{name}', "));
                                }
                                panic!(
                                    "Uniform block for '{}' (WGSL type {:?}) not found. \
                                         Available blocks: [{}]. \
                                         Name the uniform struct in WGSL so Naga can reflect it.",
                                    glsl_name, type_name, available_blocks
                                );
                            });

                            let expected_size = gl.get_active_uniform_block_parameter_i32(
                                program,
                                index,
                                glow::UNIFORM_BLOCK_DATA_SIZE,
                            ) as u32;
                            let rounded_up_size = super::round_up_uniform_size(size);
                            assert!(
                                expected_size <= rounded_up_size,
                                "Shader expects block[{}] size {}, but data has size of {} (rounded up to {})",
                                index,
                                expected_size,
                                size,
                                rounded_up_size,
                            );
                            gl.uniform_block_binding(program, index, index);
                            targets.push(index);
                        }
                    }
                }
                gl.use_program(None);
            });

            let mut inner = super::PipelineInner {
                program,
                group_mappings,
                vertex_attribute_infos: attributes.into_boxed_slice(),
                color_targets: Box::new([]),
            };
            let finish = if defer {
                Some(finish)
            } else {
                finish(&gl, &mut inner);
                None
            };
            (inner, finish)
        }
    }

    unsafe fn destroy_pipeline(&self, inner: &mut super::PipelineInner) {
        unsafe {
            let gl = self.lock();
            gl.delete_program(inner.program);
        }
    }
}

#[hidden_trait::expose]
impl crate::traits::ShaderDevice for super::Context {
    type ComputePipeline = super::ComputePipeline;
    type RenderPipeline = super::RenderPipeline;

    fn create_compute_pipeline(&self, desc: crate::ComputePipelineDesc) -> super::ComputePipeline {
        let wg_size = desc.compute.shader.module.entry_points[desc.compute.entry_point_index()]
            .workgroup_size;
        let (inner, _) = unsafe {
            self.create_pipeline(
                &[desc.compute],
                desc.data_layouts,
                &[],
                desc.name,
                glsl::WriterFlags::empty(),
                false,
            )
        };
        super::ComputePipeline { inner, wg_size }
    }

    fn get_pipeline_statistics(
        &self,
        _pipeline: &super::ComputePipeline,
    ) -> Vec<crate::PipelineExecutableInfo> {
        Vec::new()
    }

    fn destroy_compute_pipeline(&self, pipeline: &mut super::ComputePipeline) {
        unsafe {
            self.destroy_pipeline(&mut pipeline.inner);
        }
    }

    fn create_render_pipeline(&self, desc: crate::RenderPipelineDesc) -> super::RenderPipeline {
        self.build_render_pipeline(desc, false)
    }

    fn destroy_render_pipeline(&self, pipeline: &mut super::RenderPipeline) {
        unsafe { self.destroy_pipeline(&mut pipeline.inner) }
    }
}

impl super::Context {
    fn build_render_pipeline(
        &self,
        desc: crate::RenderPipelineDesc,
        defer: bool,
    ) -> super::RenderPipeline {
        let extra_flags = if desc.primitive.topology == crate::PrimitiveTopology::PointList {
            glsl::WriterFlags::FORCE_POINT_SIZE
        } else {
            glsl::WriterFlags::empty()
        };

        let shaders = match desc.fragment {
            Some(fs) => vec![desc.vertex, fs],
            None => vec![desc.vertex],
        };

        let (mut inner, finish) = unsafe {
            self.create_pipeline(
                &shaders,
                desc.data_layouts,
                desc.vertex_fetches,
                desc.name,
                extra_flags,
                defer,
            )
        };

        inner.color_targets = conflate(desc.color_targets.iter().map(|t| (t.blend, t.write_mask)));

        if !self
            .capabilities
            .contains(super::Capabilities::DRAW_BUFFERS_INDEXED)
        {
            assert!(
                inner.color_targets.len() <= 1,
                "separate blend states or write masks of multiple color targets are not supported"
            );
        }

        super::RenderPipeline {
            inner,
            topology: desc.primitive.topology,
            finish,
        }
    }
}
