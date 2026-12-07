#!/bin/bash
# =============================================================================
# AiTranscribe Production Build Script
# =============================================================================
#
# This script builds a production-ready version of AiTranscribe:
# 1. Builds the Python backend as a standalone executable
# 2. Builds the Swift app in Release configuration
# 3. Creates a DMG installer
#
# Usage:
#   ./build_production.sh           # Full build
#   ./build_production.sh --skip-backend  # Skip backend build (if already built)
#   ./build_production.sh --help    # Show help
#
# =============================================================================

set -e  # Exit on error

# Configuration
# Get the directory where this script is located (works even when called from different directory)
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$SCRIPT_DIR"
# Single source of truth: MARKETING_VERSION in the Xcode project (bump with ./bump_version.sh)
PBXPROJ="$PROJECT_ROOT/AiTranscribe/AiTranscribe.xcodeproj/project.pbxproj"
VERSION=$(grep -m1 'MARKETING_VERSION = ' "$PBXPROJ" | sed -E 's/.*MARKETING_VERSION = ([^;]+);.*/\1/')
if [ -z "$VERSION" ] || [ "$(grep 'MARKETING_VERSION = ' "$PBXPROJ" | sort -u | wc -l | tr -d ' ')" != "1" ]; then
    echo "Could not read a single MARKETING_VERSION from $PBXPROJ" >&2
    exit 1
fi
APP_NAME="AiTranscribe"
SKIP_BACKEND=false

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Helper functions
print_header() {
    echo ""
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}  $1${NC}"
    echo -e "${BLUE}========================================${NC}"
    echo ""
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

sync_backend_support_files() {
    local resources_dir="AiTranscribe/AiTranscribe/Resources"
    local nemo_script="backend/setup_nemo_venv.py"
    local nemo_reqs="backend/requirements-nemo.txt"
    local summary_script="backend/setup_summary_venv.py"
    local summary_reqs="backend/requirements-summary.txt"
    local summary_worker="backend/summary_worker.py"
    local cohere_files="backend/setup_cohere_venv.py backend/requirements-cohere.txt backend/cohere_worker.py"

    if [ ! -d "$resources_dir" ]; then
        print_error "Resources directory not found at $resources_dir"
        exit 1
    fi

    if [ -f "$nemo_script" ]; then
        cp "$nemo_script" "$resources_dir/"
        print_success "NeMo setup script copied to Resources"
    else
        print_warning "NeMo setup script not found at $nemo_script"
    fi

    if [ -f "$nemo_reqs" ]; then
        cp "$nemo_reqs" "$resources_dir/"
        print_success "NeMo requirements copied to Resources"
    else
        print_warning "NeMo requirements not found at $nemo_reqs"
    fi

    if [ -f "$summary_script" ]; then
        cp "$summary_script" "$resources_dir/"
        print_success "Summary setup script copied to Resources"
    else
        print_warning "Summary setup script not found at $summary_script"
    fi

    if [ -f "$summary_reqs" ]; then
        cp "$summary_reqs" "$resources_dir/"
        print_success "Summary requirements copied to Resources"
    else
        print_warning "Summary requirements not found at $summary_reqs"
    fi

    if [ -f "$summary_worker" ]; then
        cp "$summary_worker" "$resources_dir/"
        print_success "Summary worker copied to Resources"
    else
        print_warning "Summary worker not found at $summary_worker"
    fi

    for cohere_file in $cohere_files; do
        if [ -f "$cohere_file" ]; then
            cp "$cohere_file" "$resources_dir/"
            print_success "Copied $(basename "$cohere_file") to Resources"
        else
            print_warning "Cohere runtime file not found at $cohere_file"
        fi
    done

    for pyfile in server.py model_manager.py recorder.py batch_transcriber.py summary_manager.py cohere_manager.py; do
        if [ -f "backend/$pyfile" ]; then
            cp "backend/$pyfile" "$resources_dir/"
            print_success "Copied $pyfile to Resources"
        else
            print_warning "$pyfile not found in backend/"
        fi
    done
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-backend)
            SKIP_BACKEND=true
            shift
            ;;
        --help)
            echo "AiTranscribe Production Build Script"
            echo ""
            echo "Usage:"
            echo "  ./build_production.sh              Full build"
            echo "  ./build_production.sh --skip-backend   Skip backend build"
            echo "  ./build_production.sh --help       Show this help"
            echo ""
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Start
print_header "AiTranscribe Production Build v${VERSION}"

cd "$PROJECT_ROOT"

# =============================================================================
# Step 1: Build Backend
# =============================================================================

if [ "$SKIP_BACKEND" = true ]; then
    print_warning "Skipping backend build (--skip-backend flag)"
else
    print_header "Step 1: Building Backend Executable"

    # Check if venv exists
    if [ ! -d "venv" ]; then
        print_error "Virtual environment not found. Please run:"
        echo "  python3 -m venv venv"
        echo "  source venv/bin/activate"
        echo "  pip install -r backend/requirements.txt"
        exit 1
    fi

    # Activate venv and build
    source venv/bin/activate

    cd backend

    # Check if build script exists
    if [ ! -f "build_standalone.sh" ]; then
        print_error "build_standalone.sh not found in backend/"
        exit 1
    fi

    # Run build
    echo "Building backend (this may take 5-15 minutes)..."
    ./build_standalone.sh

    cd "$PROJECT_ROOT"

    # Verify backend was built
    BACKEND_PATH="AiTranscribe/AiTranscribe/Resources/AiTranscribeServer"
    if [ ! -f "$BACKEND_PATH" ]; then
        print_error "Backend executable not found at $BACKEND_PATH"
        exit 1
    fi

    # Ensure it's executable
    chmod +x "$BACKEND_PATH"

    BACKEND_SIZE=$(du -h "$BACKEND_PATH" | cut -f1)
    print_success "Backend built successfully (${BACKEND_SIZE})"

    # Copy whisper-cli binary (whisper.cpp Metal GPU transcription)
    WHISPER_CLI="backend/bin/whisper-cli"
    RESOURCES_DIR="AiTranscribe/AiTranscribe/Resources"
    if [ -f "$WHISPER_CLI" ]; then
        cp "$WHISPER_CLI" "$RESOURCES_DIR/"
        chmod +x "$RESOURCES_DIR/whisper-cli"
        print_success "whisper-cli copied to Resources"
    else
        print_warning "whisper-cli not found at $WHISPER_CLI"
        echo "  Whisper models will not work without this binary."
        echo "  Build it with: git clone https://github.com/ggml-org/whisper.cpp /tmp/whisper.cpp && cd /tmp/whisper.cpp && cmake -B build && cmake --build build -j --config Release && cp build/bin/whisper-cli $(pwd)/backend/bin/"
    fi
fi

print_header "Syncing Backend Support Files"
sync_backend_support_files

# =============================================================================
# Step 2: Build Xcode Project
# =============================================================================

print_header "Step 2: Building Xcode Project (Release)"

cd AiTranscribe

# Use a local build directory to avoid DerivedData cross-contamination
# Xcode's build database fails with disk I/O errors on the external volume
# (APFS mounted noowners). Allow relocating derived data to local disk.
BUILD_DIR="${AIT_BUILD_DIR:-$PROJECT_ROOT/build/xcode}"

# Clean and build
echo "Cleaning previous build..."
xcodebuild -project AiTranscribe.xcodeproj -scheme AiTranscribe -configuration Release \
    -derivedDataPath "$BUILD_DIR" clean 2>/dev/null || true

echo "Building Release configuration..."
xcodebuild -project AiTranscribe.xcodeproj -scheme AiTranscribe -configuration Release \
    -derivedDataPath "$BUILD_DIR" build

# Find the built app in our dedicated build directory
APP_PATH=$(find "$BUILD_DIR" -name "AiTranscribe.app" -path "*/Release/*" -type d 2>/dev/null | head -1)

if [ -z "$APP_PATH" ]; then
    print_error "Built app not found in build directory!"
    echo "Try building manually in Xcode: Product → Build"
    exit 1
fi

print_success "App built at: $APP_PATH"

cd "$PROJECT_ROOT"

# =============================================================================
# Step 3: Copy to Distribution Folder
# =============================================================================

print_header "Step 3: Preparing Distribution"

# Create dist folder
mkdir -p dist

# Remove old app if exists
rm -rf "dist/${APP_NAME}.app"

# Copy new app
echo "Copying app to dist folder..."
cp -R "$APP_PATH" "dist/"

# Verify backend is in bundle
BUNDLED_BACKEND="dist/${APP_NAME}.app/Contents/Resources/AiTranscribeServer"
if [ -f "$BUNDLED_BACKEND" ]; then
    print_success "Backend executable is bundled in app"
else
    print_warning "Backend executable NOT found in app bundle!"
    echo "You may need to add it to Xcode's 'Copy Bundle Resources' phase"
fi

# Verify NeMo setup script is in bundle
BUNDLED_NEMO="dist/${APP_NAME}.app/Contents/Resources/setup_nemo_venv.py"
if [ -f "$BUNDLED_NEMO" ]; then
    print_success "NeMo setup script is bundled in app"
else
    print_warning "NeMo setup script NOT found in app bundle!"
    echo "NeMo model installation may not work without this script."
fi

# Verify NeMo requirements is in bundle
BUNDLED_NEMO_REQS="dist/${APP_NAME}.app/Contents/Resources/requirements-nemo.txt"
if [ -f "$BUNDLED_NEMO_REQS" ]; then
    print_success "NeMo requirements is bundled in app"
else
    print_warning "NeMo requirements NOT found in app bundle!"
    echo "NeMo model installation may not work without this file."
fi

BUNDLED_SUMMARY_SCRIPT="dist/${APP_NAME}.app/Contents/Resources/setup_summary_venv.py"
if [ -f "$BUNDLED_SUMMARY_SCRIPT" ]; then
    print_success "Summary setup script is bundled in app"
else
    print_warning "Summary setup script NOT found in app bundle!"
fi

BUNDLED_SUMMARY_REQS="dist/${APP_NAME}.app/Contents/Resources/requirements-summary.txt"
if [ -f "$BUNDLED_SUMMARY_REQS" ]; then
    print_success "Summary requirements are bundled in app"
else
    print_warning "Summary requirements NOT found in app bundle!"
fi

BUNDLED_SUMMARY_WORKER="dist/${APP_NAME}.app/Contents/Resources/summary_worker.py"
if [ -f "$BUNDLED_SUMMARY_WORKER" ]; then
    print_success "Summary worker is bundled in app"
else
    print_warning "Summary worker NOT found in app bundle!"
fi

# Verify Cohere runtime files are in bundle
for cohere_file in setup_cohere_venv.py requirements-cohere.txt cohere_worker.py cohere_manager.py; do
    if [ -f "dist/${APP_NAME}.app/Contents/Resources/$cohere_file" ]; then
        print_success "$cohere_file is bundled in app"
    else
        print_warning "$cohere_file NOT found in app bundle!"
    fi
done

# Verify whisper-cli is in bundle
BUNDLED_WHISPER="dist/${APP_NAME}.app/Contents/Resources/whisper-cli"
if [ -f "$BUNDLED_WHISPER" ]; then
    print_success "whisper-cli is bundled in app"
else
    print_warning "whisper-cli NOT found in app bundle!"
    echo "Whisper model transcription will not work without this binary."
fi

# Verify batch_transcriber.py is in bundle
BUNDLED_BATCH="dist/${APP_NAME}.app/Contents/Resources/batch_transcriber.py"
if [ -f "$BUNDLED_BATCH" ]; then
    print_success "batch_transcriber.py is bundled in app"
else
    print_warning "batch_transcriber.py NOT found in app bundle!"
    echo "Session transcription may not work without this file."
fi

print_success "App copied to: dist/${APP_NAME}.app"

# =============================================================================
# Step 4: Create DMG
# =============================================================================

print_header "Step 4: Creating DMG Installer"

# Remove old DMG
rm -f "dist/${APP_NAME}-v${VERSION}.dmg"

# Create DMG
echo "Creating DMG..."
hdiutil create -volname "${APP_NAME}" \
    -srcfolder "dist/${APP_NAME}.app" \
    -ov -format UDZO \
    "dist/${APP_NAME}-v${VERSION}.dmg"

DMG_SIZE=$(du -h "dist/${APP_NAME}-v${VERSION}.dmg" | cut -f1)
print_success "DMG created: dist/${APP_NAME}-v${VERSION}.dmg (${DMG_SIZE})"

# =============================================================================
# Summary
# =============================================================================

print_header "Build Complete!"

echo "Output files:"
echo "  App: $PROJECT_ROOT/dist/${APP_NAME}.app"
echo "  DMG: $PROJECT_ROOT/dist/${APP_NAME}-v${VERSION}.dmg"
echo ""

# Check if signed
CODESIGN_STATUS=$(codesign -dv "dist/${APP_NAME}.app" 2>&1 | grep "Signature=" || echo "not signed")
if [[ "$CODESIGN_STATUS" == *"not signed"* ]]; then
    print_warning "App is NOT code signed"
    echo ""
    echo "For distribution, you should:"
    echo "  1. Sign with Developer ID"
    echo "  2. Notarize with Apple"
    echo ""
    echo "For local testing, remove quarantine:"
    echo "  xattr -cr dist/${APP_NAME}.app"
else
    print_success "App is code signed"
fi

echo ""
echo "To test the build:"
echo "  open dist/${APP_NAME}.app"
echo ""
