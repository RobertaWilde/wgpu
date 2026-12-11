//! Surface tests that need a real window.
//!
//! These cannot live in the `wgpu-gpu` harness: that harness runs each test on a
//! worker thread, and `winit` requires the main thread. This binary therefore
//! forces `libtest-mimic` to run trials inline on the main thread.
//!
//! For web, this is covered by an ordinary gpu test,
//! `tests/tests/wgpu-gpu/surface_configure_web.rs`.
//!
//! This test only supports environments where creating a window and running
//! integration tests is readily supported, meaning it:
//!  - does not build for wasm,
//!  - does not build for iOS, tvOS, watchOS, or Android,
//!  - marks itself as "ignored" on Linux if none of `WAYLAND_DISPLAY`, `WAYLAND_SOCKET`, or
//!    `DISPLAY` is set.

#[cfg(any(
    target_arch = "wasm32",
    all(target_vendor = "apple", not(target_os = "macos")),
    target_os = "android",
))]
fn main() {}

#[cfg(all(
    not(target_arch = "wasm32"),
    any(not(target_vendor = "apple"), target_os = "macos"),
    not(target_os = "android"),
))]
fn main() {
    native::main();
}

#[cfg(all(
    not(target_arch = "wasm32"),
    any(not(target_vendor = "apple"), target_os = "macos"),
    not(target_os = "android"),
))]
mod native {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use winit::{
        application::ApplicationHandler,
        event_loop::{ActiveEventLoop, EventLoop, OwnedDisplayHandle},
        platform::run_on_demand::EventLoopExtRunOnDemand,
        window::{Window, WindowAttributes},
    };

    type TestFn = fn(&Arc<Window>, &OwnedDisplayHandle) -> Result<(), String>;

    const TESTS: &[(&str, TestFn)] = &[
        ("surface_configure", surface_configure),
        ("surface_reconfigure_stress", surface_reconfigure_stress),
        (
            "surface_failed_reconfigure_keeps_previous",
            surface_failed_reconfigure_keeps_previous,
        ),
    ];

    struct Harness {
        failures: Vec<String>,
    }

    impl ApplicationHandler for Harness {
        fn resumed(&mut self, event_loop: &ActiveEventLoop) {
            let window = Arc::new(
                event_loop
                    .create_window(WindowAttributes::default().with_visible(false))
                    .expect("failed to create window"),
            );
            let display_handle = event_loop.owned_display_handle();
            for (name, test) in TESTS {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    test(&window, &display_handle)
                }));
                match result {
                    Ok(Ok(())) => {}
                    Ok(Err(message)) => self.failures.push(format!("{name}: {message}")),
                    Err(payload) => {
                        let message = if let Some(s) = payload.downcast_ref::<&str>() {
                            (*s).to_owned()
                        } else if let Some(s) = payload.downcast_ref::<String>() {
                            s.clone()
                        } else {
                            "panic with non-string payload".to_owned()
                        };
                        self.failures.push(format!("{name}: panicked: {message}"));
                    }
                }
            }
            event_loop.exit();
        }

        fn window_event(
            &mut self,
            _: &ActiveEventLoop,
            _: winit::window::WindowId,
            _: winit::event::WindowEvent,
        ) {
        }
    }

    fn create_device(
        window: &Arc<Window>,
        display_handle: &OwnedDisplayHandle,
    ) -> (
        wgpu::Surface<'static>,
        wgpu::Adapter,
        wgpu::Device,
        wgpu::Queue,
    ) {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle_from_env(
                Box::new(display_handle.clone()),
            ));

        let surface = instance.create_surface(Arc::clone(window)).unwrap();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .expect("no adapter supports the window surface");

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::empty(),
            required_limits:
                wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()),
            default_queue: wgpu::QueueDescriptor { label: None },
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace: wgpu::Trace::Off,
        }))
        .unwrap();

        (surface, adapter, device, queue)
    }

    /// Renders one frame of `color` onto the surface and presents it.
    fn render_and_present(
        surface: &wgpu::Surface,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color: wgpu::Color,
    ) -> Result<(), String> {
        let current = surface.get_current_texture();
        // Suboptimal frames remain usable.
        let (wgpu::CurrentSurfaceTexture::Success(frame)
        | wgpu::CurrentSurfaceTexture::Suboptimal(frame)) = current
        else {
            return Err(format!(
                "Unexpected get_current_texture result: {current:?}"
            ));
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(color),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        queue.submit(Some(enc.finish()));
        queue.present(frame);
        Ok(())
    }

    fn surface_configure(
        window: &Arc<Window>,
        display_handle: &OwnedDisplayHandle,
    ) -> Result<(), String> {
        let (surface, adapter, device, queue) = create_device(window, display_handle);

        let mut config = surface.get_default_config(&adapter, 256, 256).unwrap();
        surface.configure(&device, &config);

        // Reconfigure the surface (regression test for https://github.com/gfx-rs/wgpu/issues/10410).
        config.width = 512;
        config.height = 512;
        surface.configure(&device, &config);

        render_and_present(&surface, &device, &queue, wgpu::Color::GREEN)
    }

    /// Reconfigures the surface 100 times, alternating sizes and present modes,
    /// rendering and presenting a frame after every switch.
    ///
    /// Exercises the runtime resolution/refresh-rate switching path: every
    /// switch must keep producing frames, must not take pathologically longer
    /// than the steady-state baseline, and 100 consecutive switches must not
    /// crash or lose the surface.
    fn surface_reconfigure_stress(
        window: &Arc<Window>,
        display_handle: &OwnedDisplayHandle,
    ) -> Result<(), String> {
        const SWITCHES: usize = 100;
        const WARMUP: usize = 10;

        let (surface, adapter, device, queue) = create_device(window, display_handle);

        let caps = surface.get_capabilities(&adapter);
        // Alternate between up to two present modes to model refresh-rate switches.
        let present_modes: Vec<wgpu::PresentMode> = [
            wgpu::PresentMode::Fifo,
            wgpu::PresentMode::Mailbox,
            wgpu::PresentMode::Immediate,
        ]
        .into_iter()
        .filter(|mode| caps.present_modes.contains(mode))
        .collect();
        assert!(!present_modes.is_empty());
        let sizes = [(256, 256), (320, 240), (192, 144)];

        let mut config = surface.get_default_config(&adapter, 256, 256).unwrap();
        surface.configure(&device, &config);

        let mut configure_times = Vec::with_capacity(SWITCHES);
        for i in 0..SWITCHES {
            let (width, height) = sizes[i % sizes.len()];
            config.width = width;
            config.height = height;
            config.present_mode = present_modes[i % present_modes.len()];

            let start = Instant::now();
            surface.configure(&device, &config);
            configure_times.push(start.elapsed());

            // The first frame after a switch must be acquirable and presentable.
            render_and_present(&surface, &device, &queue, wgpu::Color::BLUE)?;
        }

        let mut sorted = configure_times[WARMUP..].to_vec();
        sorted.sort();
        let median = sorted[sorted.len() / 2];
        let p95 = sorted[sorted.len() * 95 / 100];
        let max = *sorted.last().unwrap();
        println!(
            "reconfigure stress: {SWITCHES} switches, steady-state median {median:?}, \
             p95 {p95:?}, max {max:?}"
        );

        // Loose, CI-safe bounds on switch cost: the target is 1.5x the baseline
        // on real hardware, but software rasterizers and shared CI machines are
        // noisy, so only fail on clearly pathological switches or hangs.
        let budget = (3 * median).max(median + Duration::from_millis(100));
        if p95 > budget {
            return Err(format!(
                "reconfigure p95 {p95:?} exceeds budget {budget:?} (median {median:?})"
            ));
        }
        if max > Duration::from_secs(2) {
            return Err(format!("reconfigure max {max:?} exceeds 2s"));
        }

        Ok(())
    }

    /// A failed reconfigure must not clobber the working configuration: the
    /// surface keeps presenting with the previous mode afterwards.
    fn surface_failed_reconfigure_keeps_previous(
        window: &Arc<Window>,
        display_handle: &OwnedDisplayHandle,
    ) -> Result<(), String> {
        let (surface, adapter, device, queue) = create_device(window, display_handle);

        let caps = surface.get_capabilities(&adapter);
        let mut config = surface.get_default_config(&adapter, 256, 256).unwrap();
        surface.configure(&device, &config);
        render_and_present(&surface, &device, &queue, wgpu::Color::GREEN)?;

        // Find a format the surface does not support, so that validation
        // rejects the reconfigure.
        let unsupported_format = [
            wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::R8Unorm,
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
        ]
        .into_iter()
        .find(|format| !caps.formats.contains(format));
        if let Some(format) = unsupported_format {
            let mut bad_config = config.clone();
            bad_config.format = format;
            let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                surface.configure(&device, &bad_config)
            }))
            .is_err();
            if !rejected {
                return Err(format!(
                    "configure with unsupported format {format:?} unexpectedly succeeded"
                ));
            }
        }

        // The previous configuration must still present frames.
        render_and_present(&surface, &device, &queue, wgpu::Color::RED)?;

        // And a valid reconfigure still works afterwards.
        config.width = 320;
        config.height = 200;
        surface.configure(&device, &config);
        render_and_present(&surface, &device, &queue, wgpu::Color::GREEN)?;

        Ok(())
    }

    pub fn main() {
        let mut args = libtest_mimic::Arguments::from_args();
        // `winit` requires the main thread; this makes libtest-mimic run inline.
        args.test_threads = Some(1);

        let trial = libtest_mimic::Trial::test("wgpu_surface", || {
            let mut builder = EventLoop::builder();
            #[cfg(target_os = "macos")]
            {
                use winit::platform::macos::{ActivationPolicy, EventLoopBuilderExtMacOS};
                // Keep the test process out of the Dock and stop it stealing focus.
                builder.with_activation_policy(ActivationPolicy::Prohibited);
            }

            let mut event_loop = match builder.build() {
                Ok(event_loop) => event_loop,
                Err(e) => panic!("could not create event loop (no display?): {e}"),
            };

            let mut harness = Harness {
                failures: Vec::new(),
            };
            event_loop.run_app_on_demand(&mut harness).unwrap();
            if harness.failures.is_empty() {
                Ok(())
            } else {
                Err(libtest_mimic::Failed::from(harness.failures.join("\n")))
            }
        });
        // Similar to logic in [`winit::event_loop::EventLoop::new`][winit], but we do it
        // up front so we can mark the test as ignored if there is no display.
        //
        // [winit]: <https://github.com/rust-windowing/winit/blob/2fd05d48b521846c5ae22c6f0a66e10bc0c91ca6/winit/src/platform_impl/linux/mod.rs#L89>.
        #[cfg(any(
            target_os = "linux",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd"
        ))]
        let trial = {
            let have_display = ["WAYLAND_DISPLAY", "WAYLAND_SOCKET", "DISPLAY"]
                .iter()
                .any(|var| std::env::var(var).is_ok_and(|s| !s.is_empty()));
            trial.with_ignored_flag(!have_display)
        };

        libtest_mimic::run(&args, vec![trial]).exit_if_failed();
    }
}
