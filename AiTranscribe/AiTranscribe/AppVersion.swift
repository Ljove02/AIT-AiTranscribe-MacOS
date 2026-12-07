import Foundation

/// The app version, read from the bundle.
///
/// The only place the version is set is MARKETING_VERSION in the Xcode project
/// (target > General > Version). Bump it with `./bump_version.sh 0.3.2`, which
/// also updates the README badge; the build script, the backend and every
/// label in the app read it from here or from the project.
enum AppVersion {
    nonisolated static let current: String =
        Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "0.0.0"

    nonisolated static let build: String =
        Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "0"

    /// "v0.3.1"
    nonisolated static var display: String { "v\(current)" }
}
