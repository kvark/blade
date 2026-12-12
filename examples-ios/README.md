### Running on iOS

`runner.sh` runs `cargo run` and `cargo test` builds for `aarch64-apple-ios`
on a connected iPhone or iPad: `.cargo/config.toml` names it as the runner of
that target. The examples in `examples/` and the GPU tests run unchanged.

Prerequisites, once:
- Xcode, with the iOS platform installed (Xcode > Settings > Components, or
  `xcodebuild -downloadPlatform iOS`).
- An Apple ID signed in to Xcode (Settings > Accounts). A free Personal Team
  works. Xcode creates the signing certificate and the provisioning profile the
  first time the runner builds; the profile of a free team lasts a week, and the
  runner renews it when it runs out.
- The Rust target: `rustup target add aarch64-apple-ios`. Without rustup, a
  toolchain with `rust-src` can build the standard library itself:
  `RUSTC_BOOTSTRAP=1 cargo run -Zbuild-std=std,panic_abort --target aarch64-apple-ios ...`
- On the device: Developer Mode (Settings > Privacy & Security), and after the
  first install, trust for the developer certificate (Settings > General >
  VPN & Device Management). Keep it unlocked: iOS launches nothing on a locked
  device, so long test runs want Auto-Lock off.

Run an example:
```bash
cargo run --target aarch64-apple-ios --example bunnymark
```
Touch the screen to release bunnies under each finger.

Run the GPU tests, one at a time as on desktop:
```bash
cargo test --release --target aarch64-apple-ios --test gpu_examples -- --ignored --test-threads=1
```

The runner signs every executable as the same app, and launching an app
would end the one before, so runs take turns: each holds
`/tmp/ios-device-<udid>.lock` (with `lockf`) until its process exits. It forwards `RUST_*` variables,
and those under the prefixes in `BLADE_IOS_FORWARD`. `BLADE_IOS_DEVICE`
picks a device when several are connected; see the top of `runner.sh` for the
rest.

The process starts in a copy of the paths listed in `BLADE_IOS_RESOURCES`
(the examples, the tests and the renderer shaders), so relative paths work as
on the host. The copy lives in the app's `Documents`, which also keeps what the
run wrote, such as `tests/reference/*_actual.png` after a failed snapshot.
Fetch it with:
```bash
xcrun devicectl device copy from --device <name> --domain-type appDataContainer \
  --domain-identifier <bundle id> --source Documents/root --destination ios-output
```
The bundle identifier is `io.github.kvark.blade.runner.<team>`, in lower case,
unless `BLADE_IOS_BUNDLE_ID` sets one.

CI assembles the bundle without signing it, with `BLADE_IOS_BUNDLE_ONLY=1`:
the runner then prints the path of `Host.app` instead of installing it.
