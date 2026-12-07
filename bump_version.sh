#!/bin/bash
# Set the app version in one go: ./bump_version.sh 0.3.2
#
# MARKETING_VERSION in the Xcode project is the single source of truth. The app
# (AppVersion.swift), the backend (AITRANSCRIBE_APP_VERSION) and the build script
# (DMG name) all read it from there. This script updates it plus the README badge.
set -e
NEW="$1"
if ! [[ "$NEW" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "Usage: $0 <major.minor.patch>   e.g. $0 0.3.2" >&2
    exit 1
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PBXPROJ="$ROOT/AiTranscribe/AiTranscribe.xcodeproj/project.pbxproj"
OLD=$(grep -m1 'MARKETING_VERSION = ' "$PBXPROJ" | sed -E 's/.*MARKETING_VERSION = ([^;]+);.*/\1/')

sed -i '' -E "s/MARKETING_VERSION = [^;]+;/MARKETING_VERSION = $NEW;/g" "$PBXPROJ"
sed -i '' -E "s#badge/version-[0-9]+\.[0-9]+\.[0-9]+-#badge/version-$NEW-#" "$ROOT/README.md"

echo "Version: $OLD -> $NEW"
grep -n 'MARKETING_VERSION = ' "$PBXPROJ" | sed 's/^/  project.pbxproj:/'
grep -n 'badge/version-' "$ROOT/README.md" | sed 's/^/  README.md:/'
