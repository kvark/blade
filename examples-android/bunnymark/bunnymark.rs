#![cfg(target_os = "android")]
#![allow(irrefutable_let_patterns)]

//! Bunnymark on an Android phone or tablet. Touch the screen to release
//! bunnies where the finger is; keep it down to keep them coming, with as
//! many fingers as you like.

// `increase` serves the desktop keyboard.
#[allow(dead_code)]
#[path = "../../examples/bunnymark/example.rs"]
mod example;

use blade_graphics as gpu;
use std::{collections::HashMap, time::Instant};
use winit::platform::android::{EventLoopBuilderExtAndroid as _, activity::AndroidApp};

/// Bunnies released by a tap, and then every `SPAWN_INTERVAL` while held.
const SPAWN_BURST: usize = 32;
const SPAWN_INTERVAL: f32 = 0.05;
/// The longest step simulated at once, so a stall does not launch bunnies
/// through the walls.
const MAX_STEP: f32 = 1.0 / 30.0;

fn make_surface_config(size: winit::dpi::PhysicalSize<u32>) -> gpu::SurfaceConfig {
    gpu::SurfaceConfig {
        size: gpu::Extent {
            width: size.width,
            height: size.height,
            depth: 1,
        },
        usage: gpu::TextureUsage::TARGET,
        display_sync: gpu::DisplaySync::Block,
        ..Default::default()
    }
}

/// A finger on the screen: where it is, in pixels from the bottom left, and
/// how long until it releases more bunnies.
struct Finger {
    position: [f32; 2],
    cooldown: f32,
}

#[derive(Default)]
struct App {
    // Fields drop in order: the example and encoder before the context.
    example: Option<example::Example>,
    command_encoder: Option<gpu::CommandEncoder>,
    prev_sync_point: Option<gpu::SyncPoint>,
    surface: Option<gpu::Surface>,
    window: Option<winit::window::Window>,
    context: Option<gpu::Context>,
    fingers: HashMap<u64, Finger>,
    last_frame: Option<Instant>,
    stats_start: Option<Instant>,
    stats_frames: u32,
}

impl App {
    fn wait_idle(&mut self) {
        if let (Some(context), Some(sp)) = (self.context.as_ref(), self.prev_sync_point.take()) {
            let _ = context.wait_for(&sp, !0);
        }
    }

    fn redraw(&mut self) {
        let (Some(example), Some(surface), Some(command_encoder), Some(context)) = (
            self.example.as_mut(),
            self.surface.as_mut(),
            self.command_encoder.as_mut(),
            self.context.as_ref(),
        ) else {
            return;
        };
        let size = example.screen_size();
        if size.width == 0 || size.height == 0 {
            return;
        }

        let now = Instant::now();
        let delta = self
            .last_frame
            .map_or(0.0, |last| (now - last).as_secs_f32())
            .min(MAX_STEP);
        self.last_frame = Some(now);

        for finger in self.fingers.values_mut() {
            finger.cooldown -= delta;
            if finger.cooldown <= 0.0 {
                example.spawn(finger.position, SPAWN_BURST);
                finger.cooldown += SPAWN_INTERVAL;
            }
        }
        example.step(delta);

        let frame = surface.acquire_frame();
        command_encoder.start();
        command_encoder.init_texture(frame.texture());
        example.render(command_encoder, frame.texture_view());
        command_encoder.present(frame);
        let sync_point = context.submit(command_encoder);
        if let Some(sp) = self.prev_sync_point.take() {
            let _ = context.wait_for(&sp, !0);
        }
        self.prev_sync_point = Some(sync_point);

        self.stats_frames += 1;
        let stats_start = *self.stats_start.get_or_insert(now);
        let elapsed = (now - stats_start).as_secs_f32();
        if elapsed >= 2.0 {
            log::info!(
                "{} bunnies, {:.1} ms per frame",
                example.bunny_count(),
                elapsed * 1000.0 / self.stats_frames as f32
            );
            self.stats_start = Some(now);
            self.stats_frames = 0;
        }
    }

    fn touch(&mut self, touch: winit::event::Touch) {
        let Some(example) = self.example.as_ref() else {
            return;
        };
        // Touches count from the top; bunnies from the bottom.
        let height = example.screen_size().height as f32;
        let position = [touch.location.x as f32, height - touch.location.y as f32];
        match touch.phase {
            winit::event::TouchPhase::Started => {
                self.fingers.insert(
                    touch.id,
                    Finger {
                        position,
                        cooldown: 0.0,
                    },
                );
            }
            winit::event::TouchPhase::Moved => {
                if let Some(finger) = self.fingers.get_mut(&touch.id) {
                    finger.position = position;
                }
            }
            winit::event::TouchPhase::Ended | winit::event::TouchPhase::Cancelled => {
                self.fingers.remove(&touch.id);
            }
        }
    }
}

impl winit::application::ApplicationHandler for App {
    // Android hands over a new native window on every resume; the GPU
    // context and the bunnies outlive it.
    fn resumed(&mut self, event_loop: &winit::event_loop::ActiveEventLoop) {
        let window = event_loop
            .create_window(winit::window::Window::default_attributes())
            .unwrap();
        let size = window.inner_size();
        log::info!("Window size: {size:?}");

        if self.context.is_none() {
            let result = unsafe {
                gpu::Context::init(gpu::ContextDesc {
                    presentation: true,
                    ..Default::default()
                })
            };
            match result {
                Ok(context) => {
                    log::info!("{:?}", context.device_information());
                    self.context = Some(context);
                }
                // E.g. a Vulkan 1.1 driver without dynamic rendering, which
                // blade needs to render.
                Err(error) => {
                    log::error!("No GPU context to render with: {error:?}");
                    event_loop.exit();
                    return;
                }
            }
        }
        let context = self.context.as_mut().unwrap();
        let surface = context
            .create_surface_configured(&window, make_surface_config(size))
            .unwrap();
        let screen_size = gpu::Extent {
            width: size.width,
            height: size.height,
            depth: 1,
        };
        match self.example {
            Some(ref mut example) => example.set_screen_size(screen_size),
            None => {
                let mut example =
                    example::Example::new(context, screen_size, surface.info().format);
                // A first flock, so the screen is not empty before a touch.
                example.spawn([0.5 * size.width as f32, 0.75 * size.height as f32], 64);
                self.example = Some(example);
            }
        }
        if self.command_encoder.is_none() {
            self.command_encoder = Some(context.create_command_encoder(gpu::CommandEncoderDesc {
                name: "main",
                buffer_count: 2,
                manual_barriers: false,
            }));
        }
        self.surface = Some(surface);
        self.window = Some(window);
        self.last_frame = None;
    }

    fn suspended(&mut self, _event_loop: &winit::event_loop::ActiveEventLoop) {
        self.wait_idle();
        if let (Some(context), Some(mut surface)) = (self.context.as_ref(), self.surface.take()) {
            context.destroy_surface(&mut surface);
        }
        self.window = None;
        self.fingers.clear();
    }

    fn about_to_wait(&mut self, _event_loop: &winit::event_loop::ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &winit::event_loop::ActiveEventLoop,
        _window_id: winit::window::WindowId,
        event: winit::event::WindowEvent,
    ) {
        match event {
            winit::event::WindowEvent::Resized(size) => {
                if let (Some(example), Some(context), Some(surface)) = (
                    self.example.as_mut(),
                    self.context.as_ref(),
                    self.surface.as_mut(),
                ) {
                    example.set_screen_size(gpu::Extent {
                        width: size.width,
                        height: size.height,
                        depth: 1,
                    });
                    if size.width != 0 && size.height != 0 {
                        context.reconfigure_surface(surface, make_surface_config(size));
                    }
                }
            }
            winit::event::WindowEvent::Touch(touch) => self.touch(touch),
            winit::event::WindowEvent::CloseRequested => event_loop.exit(),
            winit::event::WindowEvent::RedrawRequested => self.redraw(),
            _ => {}
        }
    }

    fn exiting(&mut self, _event_loop: &winit::event_loop::ActiveEventLoop) {
        self.wait_idle();
        let Some(context) = self.context.as_ref() else {
            return;
        };
        if let Some(mut example) = self.example.take() {
            example.deinit(context);
        }
        if let Some(mut command_encoder) = self.command_encoder.take() {
            context.destroy_command_encoder(&mut command_encoder);
        }
        if let Some(mut surface) = self.surface.take() {
            context.destroy_surface(&mut surface);
        }
    }
}

#[unsafe(no_mangle)]
fn android_main(app: AndroidApp) {
    android_logger::init_once(
        android_logger::Config::default()
            .with_max_level(log::LevelFilter::Info)
            .with_tag("blade-bunnymark"),
    );
    let event_loop = winit::event_loop::EventLoop::builder()
        .with_android_app(app)
        .build()
        .unwrap();
    event_loop.run_app(&mut App::default()).unwrap();
}
