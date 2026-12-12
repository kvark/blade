### Testing VR examples (Android)

This folder contains three Android OpenXR sample crates:
- `examples-android/xr`
- `examples-android/asteroids`
- `examples-android/passthrough`, for Meta Quest: passthrough of the cameras
  tinted red with colored edges, the scene over it, and a HUD quad in front of
  the head that shows the depth of the environment

Prerequisites:
- Android SDK + NDK configured (`ANDROID_HOME`/`ANDROID_NDK_HOME`)
- `adb` available in `PATH`
- `cargo-apk` installed (`cargo install cargo-apk`)
- Rust Android target installed (`rustup target add aarch64-linux-android`)
- A connected OpenXR-capable Android HMD (for example Meta Quest) with developer mode enabled

Build and run (`xr`):
```bash
cargo apk run --manifest-path examples-android/xr/Cargo.toml --no-logcat
```

Build and run (`asteroids`):
```bash
cargo apk run --manifest-path examples-android/asteroids/Cargo.toml --no-logcat
```

Build (`xr`):
```bash
cargo apk build --manifest-path examples-android/xr/Cargo.toml
adb install -r target\debug\apk\xr.apk
```
`--release` builds require configuring a release keystore under `[package.metadata.android.signing.release]`.

Run:
```bash
adb shell am force-stop rust.xr
adb logcat -c
adb shell am start -n rust.xr/android.app.NativeActivity
```

Getting the logs:
```bash
adb shell pidof rust.xr
adb logcat -d --pid <pid>
```

Do everything in one command line (`xr`):
```bash
cargo apk build --manifest-path examples-android/xr/Cargo.toml --release && adb shell am force-stop rust.xr && adb install -r target/release/apk/xr.apk && adb shell am start -n rust.xr/android.app.NativeActivity &&  adb logcat -v time | grep -E "blade-xr|RustStdoutStderr|XR mark:"
```
Same for asteroids:
```bash
cargo apk build --manifest-path examples-android/asteroids/Cargo.toml --release && adb shell am force-stop rust.asteroids && adb install -r target/release/apk/asteroids.apk && adb logcat -c && adb shell am start -n rust.asteroids/android.app.NativeActivity &&  adb logcat -v time | grep -E "blade-asteroids|RustStdoutStderr|mark:|render pipeline|AdrenoVK-0"
```

Same for passthrough:
```bash
cargo apk build --manifest-path examples-android/passthrough/Cargo.toml --release && adb shell am force-stop rust.passthrough && adb install -r target/release/apk/passthrough.apk && adb shell pm grant rust.passthrough com.oculus.permission.USE_SCENE && adb logcat -c && adb shell am start -n rust.passthrough/android.app.NativeActivity && adb logcat -v time | grep -E "blade-passthrough|RustStdoutStderr"
```
The depth of the environment needs the `com.oculus.permission.USE_SCENE`
permission, which `pm grant` gives it above; without it, the HUD shows a dark
red window instead of the depth.

### Bunnymark on a phone or tablet (Android)

`examples-android/bunnymark` runs the desktop `bunnymark` example on an
ordinary Android device, driven by touch: touching the screen releases
bunnies under the finger, and holding it keeps them coming, for every finger
on the screen. The bunny count and frame time go to logcat. It needs neither
OpenXR nor a headset, but it needs `VK_KHR_dynamic_rendering`, which Vulkan
1.1 drivers such as those of Adreno 6xx phones lack; there it logs the error
and exits.

Prerequisites are those above, minus the headset. Build, install and start;
`--release` needs the release keystore described above, and without it the
debug APK is in `target/debug/apk`:
```bash
cargo apk build --manifest-path examples-android/bunnymark/Cargo.toml --release && adb shell am force-stop rust.bunnymark && adb install -r target/release/apk/bunnymark.apk && adb shell am start -n rust.bunnymark/android.app.NativeActivity
```

Logs:
```bash
adb logcat -v time --pid $(adb shell pidof rust.bunnymark) | grep -E "blade-bunnymark|RustStdoutStderr"
```
