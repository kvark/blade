#!/bin/sh
# Cargo runner for `aarch64-apple-ios`: runs an executable on a connected
# iPhone or iPad.
#
#   runner.sh <executable> [arguments...]
#
# Cargo calls it for `cargo run` and `cargo test` once `.cargo/config.toml`
# names it as `target.aarch64-apple-ios.runner`. The executable becomes the
# main binary of a small app bundle; Xcode signs the bundle with automatic
# provisioning, `devicectl` installs it, launches it with the console
# attached, and passes its exit status back.
#
# Environment:
#   BLADE_IOS_TEAM       Apple development team ID. Defaults to the team of
#                        the first "Apple Development" certificate in the
#                        keychain, which Xcode creates once an Apple ID is
#                        signed in under Settings > Accounts.
#   BLADE_IOS_DEVICE     Name, UDID or identifier of the device. Defaults to
#                        the first connected iOS device.
#   BLADE_IOS_BUNDLE_ID  Bundle identifier. Defaults to one derived from the
#                        team, so that one App ID serves every executable: a
#                        free team may register only ten App IDs a week.
#   BLADE_IOS_RESOURCES  Paths relative to the current directory to copy to
#                        the device; missing ones are skipped. The process
#                        starts in their copy, which it may write to, so
#                        relative paths resolve as they do on the host.
#   BLADE_IOS_FORWARD    Prefixes of environment variables to pass on to the
#                        process, besides `RUST_`.
#   BLADE_IOS_BUNDLE_ONLY  When set, only assemble an unsigned bundle for any
#                        device and print its path: no team or device needed.
set -eu

if [ $# -lt 1 ]; then
    echo "usage: $0 <executable> [arguments...]" >&2
    exit 2
fi
executable=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
shift
name=$(basename "$executable" | sed 's/-[0-9a-f]\{16\}$//')

# Keep the app project next to the target's build products.
work=$(dirname "$executable")
while [ "$work" != / ] && [ "$(basename "$work")" != aarch64-apple-ios ]; do
    work=$(dirname "$work")
done
if [ "$work" = / ]; then
    work=${TMPDIR:-/tmp}/blade-ios-runner
fi
work=$work/ios-host
mkdir -p "$work"

# The project has no sources: a build phase copies in the executable and the
# resources, and Xcode signs the result.
project=$work/Host.xcodeproj
mkdir -p "$project"
cat >"$project/project.pbxproj.new" <<'EOF'
// !$*UTF8*$!
{
	archiveVersion = 1;
	classes = {
	};
	objectVersion = 56;
	objects = {
		B1AD0000000000000000A001 = {isa = PBXFileReference; explicitFileType = wrapper.application; includeInIndex = 0; path = Host.app; sourceTree = BUILT_PRODUCTS_DIR; };
		B1AD0000000000000000A002 = {
			isa = PBXGroup;
			children = (
				B1AD0000000000000000A003,
			);
			sourceTree = "<group>";
		};
		B1AD0000000000000000A003 = {
			isa = PBXGroup;
			children = (
				B1AD0000000000000000A001,
			);
			name = Products;
			sourceTree = "<group>";
		};
		B1AD0000000000000000A004 = {
			isa = PBXNativeTarget;
			buildConfigurationList = B1AD0000000000000000A005;
			buildPhases = (
				B1AD0000000000000000A006,
			);
			buildRules = (
			);
			dependencies = (
			);
			name = Host;
			productName = Host;
			productReference = B1AD0000000000000000A001;
			productType = "com.apple.product-type.application";
		};
		B1AD0000000000000000A006 = {
			isa = PBXShellScriptBuildPhase;
			alwaysOutOfDate = 1;
			buildActionMask = 2147483647;
			files = (
			);
			inputPaths = (
			);
			name = "Copy the executable and the runner library";
			outputPaths = (
				"$(TARGET_BUILD_DIR)/$(EXECUTABLE_PATH)",
			);
			runOnlyForDeploymentPostprocessing = 0;
			shellPath = /bin/sh;
			shellScript = "set -e\nmkdir -p \"$TARGET_BUILD_DIR/$WRAPPER_NAME\"\ncp \"$RUNNER_EXECUTABLE\" \"$TARGET_BUILD_DIR/$EXECUTABLE_PATH\"\ncp \"$RUNNER_LIBRARY\" \"$TARGET_BUILD_DIR/$WRAPPER_NAME/runner.dylib\"\nif [ \"$CODE_SIGNING_ALLOWED\" = YES ]; then\n  codesign --force --sign \"$EXPANDED_CODE_SIGN_IDENTITY\" \"$TARGET_BUILD_DIR/$WRAPPER_NAME/runner.dylib\"\nfi\n";
		};
		B1AD0000000000000000A007 = {
			isa = PBXProject;
			attributes = {
				BuildIndependentTargetsInParallel = 1;
				LastUpgradeCheck = 1600;
			};
			buildConfigurationList = B1AD0000000000000000A008;
			compatibilityVersion = "Xcode 14.0";
			developmentRegion = en;
			hasScannedForEncodings = 0;
			knownRegions = (
				en,
				Base,
			);
			mainGroup = B1AD0000000000000000A002;
			productRefGroup = B1AD0000000000000000A003;
			projectDirPath = "";
			projectRoot = "";
			targets = (
				B1AD0000000000000000A004,
			);
		};
		B1AD0000000000000000A009 = {
			isa = XCBuildConfiguration;
			buildSettings = {
				ALWAYS_SEARCH_USER_PATHS = NO;
				ENABLE_USER_SCRIPT_SANDBOXING = NO;
				IPHONEOS_DEPLOYMENT_TARGET = 16.0;
				SDKROOT = iphoneos;
			};
			name = Debug;
		};
		B1AD0000000000000000A00A = {
			isa = XCBuildConfiguration;
			buildSettings = {
				CODE_SIGN_STYLE = Automatic;
				CURRENT_PROJECT_VERSION = 1;
				GENERATE_INFOPLIST_FILE = YES;
				INFOPLIST_KEY_CFBundleDisplayName = "$(RUNNER_NAME)";
				INFOPLIST_KEY_UIApplicationSupportsIndirectInputEvents = YES;
				INFOPLIST_KEY_UIFileSharingEnabled = YES;
				INFOPLIST_KEY_UILaunchScreen_Generation = YES;
				INFOPLIST_KEY_UISupportedInterfaceOrientations = "UIInterfaceOrientationPortrait UIInterfaceOrientationPortraitUpsideDown UIInterfaceOrientationLandscapeLeft UIInterfaceOrientationLandscapeRight";
				MARKETING_VERSION = 1.0;
				PRODUCT_NAME = Host;
				TARGETED_DEVICE_FAMILY = "1,2";
			};
			name = Debug;
		};
		B1AD0000000000000000A008 = {
			isa = XCConfigurationList;
			buildConfigurations = (
				B1AD0000000000000000A009,
			);
			defaultConfigurationIsVisible = 0;
			defaultConfigurationName = Debug;
		};
		B1AD0000000000000000A005 = {
			isa = XCConfigurationList;
			buildConfigurations = (
				B1AD0000000000000000A00A,
			);
			defaultConfigurationIsVisible = 0;
			defaultConfigurationName = Debug;
		};
	};
	rootObject = B1AD0000000000000000A007;
}
EOF
# Rewriting an unchanged project would make Xcode re-plan the build.
if cmp -s "$project/project.pbxproj.new" "$project/project.pbxproj"; then
    rm "$project/project.pbxproj.new"
else
    mv "$project/project.pbxproj.new" "$project/project.pbxproj"
fi

# The library inserted ahead of the executable makes up for what `devicectl`
# cannot do for it:
# - It enters the copy of the resources in the app's data container: the
#   working directory cannot be set at launch, and the bundle is read-only.
# - For an executable that never starts UIKit, such as a test, it runs the
#   application on the main thread and `main` on another one. Otherwise the
#   system would end the process 20 seconds in, for not finishing its launch.
cat >"$work/runner.c" <<'EOF'
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

extern int UIApplicationMain(int argc, char **argv, void *principal, void *delegate);

static int main_argc;
static char **main_argv;

static void *run_main(void *unused) {
    int (*main_function)(int, char **) = (int (*)(int, char **))dlsym(RTLD_MAIN_ONLY, "main");
    exit(main_function(main_argc, main_argv));
}

__attribute__((constructor)) static void start(int argc, char **argv) {
    const char *home = getenv("HOME");
    const char *directory = getenv("BLADE_IOS_DIRECTORY");
    if (home && directory && (chdir(home) != 0 || chdir(directory) != 0)) {
        perror("runner: chdir");
    }
    if (getenv("BLADE_IOS_APPLICATION")) {
        main_argc = argc;
        main_argv = argv;
        pthread_attr_t attributes;
        pthread_attr_init(&attributes);
        pthread_attr_setstacksize(&attributes, 8 << 20);
        pthread_t thread;
        pthread_create(&thread, &attributes, run_main, NULL);
        exit(UIApplicationMain(argc, argv, NULL, NULL));
    }
}
EOF
if [ ! "$work/runner.dylib" -nt "$work/runner.c" ]; then
    xcrun --sdk iphoneos clang -target arm64-apple-ios16.0 -dynamiclib -O2 \
        -framework UIKit -o "$work/runner.dylib" "$work/runner.c"
fi

if [ -n "${BLADE_IOS_BUNDLE_ONLY:-}" ]; then
    if ! xcodebuild -project "$project" -scheme Host -configuration Debug \
        -destination generic/platform=iOS -derivedDataPath "$work/derived" \
        CODE_SIGNING_ALLOWED=NO PRODUCT_BUNDLE_IDENTIFIER="${BLADE_IOS_BUNDLE_ID:-io.github.kvark.blade.runner}" \
        RUNNER_EXECUTABLE="$executable" RUNNER_LIBRARY="$work/runner.dylib" RUNNER_NAME="$name" \
        build >"$work/xcodebuild.log" 2>&1; then
        grep -E "error:" "$work/xcodebuild.log" >&2 || tail -n 20 "$work/xcodebuild.log" >&2
        echo "error: xcodebuild failed, see $work/xcodebuild.log" >&2
        exit 1
    fi
    echo "$work/derived/Build/Products/Debug-iphoneos/Host.app"
    exit 0
fi

team=${BLADE_IOS_TEAM:-$(security find-certificate -c "Apple Development" -p 2>/dev/null |
    openssl x509 -noout -subject 2>/dev/null |
    sed -n 's/.*OU *= *\([A-Z0-9]\{10\}\).*/\1/p')}
if [ -z "$team" ]; then
    echo "error: no Apple development team: sign in to Xcode (Settings > Accounts) or set BLADE_IOS_TEAM" >&2
    exit 1
fi
bundle_id=${BLADE_IOS_BUNDLE_ID:-io.github.kvark.blade.runner.$(echo "$team" | tr '[:upper:]' '[:lower:]')}

xcrun devicectl list devices --quiet --json-output "$work/devices.json" >/dev/null
udid=$(python3 -I - "$work/devices.json" "${BLADE_IOS_DEVICE:-}" <<'EOF'
import json, sys
wanted = sys.argv[2]
for device in json.load(open(sys.argv[1]))["result"]["devices"]:
    hardware = device["hardwareProperties"]
    names = (device["identifier"], device["deviceProperties"]["name"], hardware.get("udid"))
    if wanted and wanted not in names:
        continue
    if hardware.get("platform") != "iOS" or hardware.get("reality") != "physical":
        continue
    if device["connectionProperties"].get("pairingState") != "paired":
        continue
    print(hardware["udid"])
    break
EOF
)
if [ -z "$udid" ]; then
    echo "error: no paired iOS device ${BLADE_IOS_DEVICE:+named '$BLADE_IOS_DEVICE' }is connected" >&2
    exit 1
fi

# One run per device at a time, whichever checkout or tool it comes from:
# launching an app ends the one before, and they may share the bundle.
lock=/tmp/ios-device-$udid.lock
if [ "${BLADE_IOS_LOCK:-}" != "$lock" ]; then
    BLADE_IOS_LOCK=$lock exec /usr/bin/lockf -k "$lock" "$0" "$executable" "$@"
fi

if ! xcodebuild -project "$project" -scheme Host -configuration Debug \
    -destination "id=$udid" -derivedDataPath "$work/derived" \
    -allowProvisioningUpdates -allowProvisioningDeviceRegistration \
    DEVELOPMENT_TEAM="$team" PRODUCT_BUNDLE_IDENTIFIER="$bundle_id" \
    RUNNER_EXECUTABLE="$executable" RUNNER_LIBRARY="$work/runner.dylib" RUNNER_NAME="$name" \
    build >"$work/xcodebuild.log" 2>&1; then
    grep -E "error:" "$work/xcodebuild.log" >&2 || tail -n 20 "$work/xcodebuild.log" >&2
    echo "error: xcodebuild failed, see $work/xcodebuild.log" >&2
    exit 1
fi
app=$work/derived/Build/Products/Debug-iphoneos/Host.app

xcrun devicectl device install app --device "$udid" --quiet \
    --json-output "$work/install.json" "$app" >/dev/null
installed=$(python3 -I - "$work/install.json" <<'EOF'
import json, sys, urllib.parse
url = json.load(open(sys.argv[1]))["result"]["installedApplications"][0]["installationURL"]
print(urllib.parse.urlparse(url).path.rstrip("/"))
EOF
)

# `devicectl` creates the destination itself as root, and the files in it as
# the app's user: copy a folder into `Documents`, so that the app owns it.
# What earlier runs left there stays, like files in a checkout.
directory=Documents/root
rm -rf "$work/stage"
mkdir -p "$work/stage/root"
for resource in ${BLADE_IOS_RESOURCES:-}; do
    if [ -e "$resource" ]; then
        rsync -aR "$resource" "$work/stage/root/"
    fi
done
xcrun devicectl device copy to --device "$udid" --quiet \
    --domain-type appDataContainer --domain-identifier "$bundle_id" \
    --source "$work/stage" --destination Documents >/dev/null

for prefix in RUST_ ${BLADE_IOS_FORWARD:-}; do
    for variable in $(env | sed -n "s/^\($prefix[A-Za-z0-9_]*\)=.*/\1/p"); do
        eval "export DEVICECTL_CHILD_$variable=\"\$$variable\""
    done
done
export DEVICECTL_CHILD_DYLD_INSERT_LIBRARIES="$installed/runner.dylib"
export DEVICECTL_CHILD_BLADE_IOS_DIRECTORY="$directory"
if ! nm -u "$executable" | grep -q '^_UIApplicationMain$'; then
    export DEVICECTL_CHILD_BLADE_IOS_APPLICATION=1
fi

xcrun devicectl device process launch --device "$udid" --quiet \
    --console --terminate-existing --json-output "$work/launch.json" \
    "$bundle_id" "$@"
