/*
 CohereSetupManager.swift
 ========================

 Installs the Cohere Transcribe runtime (cohere-venv): PyTorch + a pinned
 transformers build that NeMo can't share. The backend runs Cohere models in
 a worker process from this environment.

 Mirrors SummarySetupManager: runs backend/setup_cohere_venv.py with a system
 Python and follows its JSON-lines progress events.
 */

import Foundation
import Combine

enum CohereSetupError: Error, LocalizedError {
    case pythonNotFound
    case pythonArchitectureUnsupported(found: String)
    case setupScriptNotFound
    case installationFailed(reason: String)
    case cancelled
    case unknown(Error)

    var errorDescription: String? {
        switch self {
        case .pythonNotFound:
            return "Python 3.12–3.15 is not installed. Install Python 3.12 or 3.13 from python.org, or run: brew install python@3.13"
        case .pythonArchitectureUnsupported(let found):
            return "The Cohere runtime requires Apple Silicon and a native arm64 Python. Found \(found)."
        case .setupScriptNotFound:
            return "Cohere setup script not found. The app may be corrupted."
        case .installationFailed(let reason):
            return "Failed to install the Cohere runtime: \(reason)"
        case .cancelled:
            return "Installation was cancelled"
        case .unknown(let error):
            return error.localizedDescription
        }
    }
}

enum CohereSetupStep: String, CaseIterable {
    case idle = "Idle"
    case checkingPython = "Checking Python"
    case creatingVenv = "Creating Runtime"
    case upgradingPip = "Upgrading pip"
    case installingPackages = "Installing Packages"
    case verifying = "Verifying"
    case complete = "Complete"
    case error = "Error"
}

struct CohereSetupProgressEvent: Decodable {
    let step: String
    let progress: Double
    let message: String
    let package: String?
    let details: String?
    let torchVersion: String?
    let transformersVersion: String?

    enum CodingKeys: String, CodingKey {
        case step, progress, message, package, details
        case torchVersion = "torch_version"
        case transformersVersion = "transformers_version"
    }
}

@MainActor
class CohereSetupManager: ObservableObject {
    nonisolated static let minimumPythonMinor = 12
    nonisolated static let maximumPythonMinor = 15

    @Published var isInstalling = false
    @Published var currentStep: CohereSetupStep = .idle
    @Published var progress: Double = 0.0
    @Published var statusMessage: String = ""
    @Published var currentPackage: String?
    @Published var error: CohereSetupError?
    @Published var cohereVenvExists: Bool = false
    @Published var installedTorchVersion: String?

    private var process: Process?

    static var appSupportURL: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("AiTranscribe")
    }

    var cohereVenvPath: URL {
        Self.appSupportURL.appendingPathComponent("cohere-venv")
    }

    var coherePythonPath: URL {
        cohereVenvPath.appendingPathComponent("bin").appendingPathComponent("python3")
    }

    private var installationLogURL: URL {
        Self.appSupportURL.appendingPathComponent("cohere-runtime-install.log")
    }

    @discardableResult
    func checkCohereVenvExists() -> Bool {
        let exists = FileManager.default.fileExists(atPath: coherePythonPath.path)
        cohereVenvExists = exists
        return exists
    }

    // MARK: - Python discovery

    nonisolated func findPython() -> PythonInstallationInfo? {
        Self.findSupportedPython()
    }

    /// Finds the best Python for the Cohere runtime.
    ///
    /// The pinned scipy/numpy/torch builds ship Apple Silicon wheels only for
    /// Python 3.12 through 3.15, so anything outside that range would fall back
    /// to source builds and fail. Scans python.org, Homebrew, /usr/local, pyenv
    /// and uv installs, then prefers the versions we tested (3.12, 3.13) and a
    /// native arm64 interpreter.
    nonisolated static func findSupportedPython() -> PythonInstallationInfo? {
        let candidates = pythonCandidatePaths()
        var seen = Set<String>()
        var found: [PythonInstallationInfo] = []
        for path in candidates {
            let resolved = (path as NSString).resolvingSymlinksInPath
            guard FileManager.default.isExecutableFile(atPath: path),
                  seen.insert(resolved).inserted,
                  let info = pythonInfo(at: path),
                  isPythonVersionOk(info.version) else {
                continue
            }
            found.append(info)
        }
        return found.min { lhs, rhs in
            let l = (lhs.machine == "arm64" ? 0 : 1, preferenceRank(lhs.version))
            let r = (rhs.machine == "arm64" ? 0 : 1, preferenceRank(rhs.version))
            return l < r
        }
    }

    nonisolated private static func pythonCandidatePaths() -> [String] {
        let fm = FileManager.default
        let home = fm.homeDirectoryForCurrentUser.path
        var paths: [String] = []

        func versionDirs(_ dir: String, child: String) {
            guard let entries = try? fm.contentsOfDirectory(atPath: dir) else { return }
            for entry in entries.sorted() where entry != "Current" {
                paths.append("\(dir)/\(entry)/\(child)")
            }
        }

        versionDirs("/Library/Frameworks/Python.framework/Versions", child: "bin/python3")
        for minor in minimumPythonMinor...maximumPythonMinor {
            paths.append("/opt/homebrew/bin/python3.\(minor)")
            paths.append("/opt/homebrew/opt/python@3.\(minor)/bin/python3.\(minor)")
            paths.append("/usr/local/bin/python3.\(minor)")
        }
        paths += ["/opt/homebrew/bin/python3", "/usr/local/bin/python3"]
        versionDirs("\(home)/.pyenv/versions", child: "bin/python3")
        versionDirs("\(home)/.local/share/uv/python", child: "bin/python3")
        paths.append("/usr/bin/python3")
        return paths
    }

    /// Lower is better: tested versions first, then newer supported ones.
    nonisolated private static func preferenceRank(_ version: String) -> Int {
        let minor = version.split(separator: ".").compactMap { Int($0) }.dropFirst().first ?? 0
        switch minor {
        case 12: return 0
        case 13: return 1
        default: return 2 + abs(minor - 13)
        }
    }

    nonisolated private static func pythonInfo(at pythonPath: String) -> PythonInstallationInfo? {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: pythonPath)
        process.arguments = [
            "-c",
            "import json, platform; print(json.dumps({'version': platform.python_version(), 'machine': platform.machine()}))",
        ]
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = Pipe()

        do {
            try process.run()
            process.waitUntilExit()
            guard process.terminationStatus == 0 else { return nil }
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let version = json["version"] as? String,
                  let machine = json["machine"] as? String else {
                return nil
            }
            return PythonInstallationInfo(path: pythonPath, version: version, machine: machine)
        } catch {
            return nil
        }
    }

    nonisolated static func isPythonVersionOk(_ version: String) -> Bool {
        let components = version.split(separator: ".").compactMap { Int($0) }
        guard components.count >= 2 else { return false }
        return components[0] == 3
            && components[1] >= minimumPythonMinor
            && components[1] <= maximumPythonMinor
    }

    // MARK: - Install log

    private func resetInstallationLog() {
        try? "Cohere runtime install log\n".write(to: installationLogURL, atomically: true, encoding: .utf8)
    }

    private func appendInstallationLog(_ line: String) {
        guard let data = line.data(using: .utf8) else { return }
        if let handle = try? FileHandle(forWritingTo: installationLogURL) {
            defer { try? handle.close() }
            _ = try? handle.seekToEnd()
            try? handle.write(contentsOf: data)
        } else {
            try? data.write(to: installationLogURL)
        }
    }

    // MARK: - Setup script lookup

    private func findSetupScript() -> String? {
        if let bundled = Bundle.main.path(forResource: "setup_cohere_venv", ofType: "py") {
            return bundled
        }

        if let envPath = ProcessInfo.processInfo.environment["AITRANSCRIBE_BACKEND_PATH"] {
            let path = (envPath as NSString).appendingPathComponent("setup_cohere_venv.py")
            if FileManager.default.fileExists(atPath: path) {
                return path
            }
        }

        let possiblePaths = [
            Bundle.main.bundlePath + "/../../../../backend/setup_cohere_venv.py",
            Bundle.main.bundlePath + "/../../../../../backend/setup_cohere_venv.py",
            Bundle.main.bundlePath + "/../../../../../../backend/setup_cohere_venv.py",
        ]
        for path in possiblePaths {
            let standardized = (path as NSString).standardizingPath
            if FileManager.default.fileExists(atPath: standardized) {
                return standardized
            }
        }
        return nil
    }

    // MARK: - Install

    func installRuntime() async throws {
        guard !isInstalling else { return }

        isInstalling = true
        error = nil
        progress = 0
        currentStep = .checkingPython
        currentPackage = nil
        defer { isInstalling = false }

        let python = await Task.detached { [self] in self.findPython() }.value
        guard let python else {
            throw CohereSetupError.pythonNotFound
        }
        guard python.machine == "arm64" else {
            throw CohereSetupError.pythonArchitectureUnsupported(found: python.machine)
        }
        guard let scriptPath = findSetupScript() else {
            throw CohereSetupError.setupScriptNotFound
        }

        try FileManager.default.createDirectory(at: Self.appSupportURL, withIntermediateDirectories: true)
        resetInstallationLog()
        appendInstallationLog("python_path=\(python.path)\npython_version=\(python.version)\n")
        appendInstallationLog("setup_script=\(scriptPath)\nvenv_path=\(cohereVenvPath.path)\n")

        statusMessage = "Installing Cohere runtime..."

        let process = Process()
        self.process = process
        process.executableURL = URL(fileURLWithPath: python.path)
        process.arguments = [scriptPath, cohereVenvPath.path]

        let stdout = Pipe()
        let stderr = Pipe()
        process.standardOutput = stdout
        process.standardError = stderr
        try process.run()

        var lastEvent: CohereSetupProgressEvent?
        let stream = AsyncThrowingStream<String, Error> { continuation in
            stdout.fileHandleForReading.readabilityHandler = { handle in
                let data = handle.availableData
                if data.isEmpty {
                    continuation.finish()
                } else if let text = String(data: data, encoding: .utf8) {
                    continuation.yield(text)
                }
            }
        }

        do {
            for try await chunk in stream {
                for line in chunk.split(separator: "\n") {
                    appendInstallationLog(String(line) + "\n")
                    guard let data = line.data(using: .utf8),
                          let event = try? JSONDecoder().decode(CohereSetupProgressEvent.self, from: data) else {
                        continue
                    }
                    lastEvent = event
                    update(with: event)
                }
            }
            process.waitUntilExit()
            if process.terminationStatus != 0 {
                let stderrText = String(data: stderr.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
                    .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                if !stderrText.isEmpty {
                    appendInstallationLog(stderrText + "\n")
                }
                let message = lastEvent.map { $0.details ?? $0.message }
                    ?? (stderrText.isEmpty ? "Unknown error. See \(installationLogURL.path)" : stderrText)
                throw CohereSetupError.installationFailed(reason: message)
            }
        } catch let setupError as CohereSetupError {
            self.error = setupError
            currentStep = .error
            throw setupError
        } catch {
            let wrapped = CohereSetupError.unknown(error)
            self.error = wrapped
            currentStep = .error
            throw wrapped
        }

        checkCohereVenvExists()
    }

    private func update(with event: CohereSetupProgressEvent) {
        progress = max(event.progress, 0)
        statusMessage = event.message
        currentPackage = event.package
        installedTorchVersion = event.torchVersion ?? installedTorchVersion

        switch event.step {
        case "checking_python": currentStep = .checkingPython
        case "creating_venv": currentStep = .creatingVenv
        case "upgrading_pip": currentStep = .upgradingPip
        case "installing_packages": currentStep = .installingPackages
        case "verifying": currentStep = .verifying
        case "complete": currentStep = .complete
        case "error":
            currentStep = .error
            error = .installationFailed(reason: event.details ?? event.message)
        default: break
        }
    }

    func cancelInstall() {
        process?.terminate()
        process = nil
        error = .cancelled
        currentStep = .error
        isInstalling = false
    }

    func removeRuntime() {
        guard checkCohereVenvExists() else { return }
        do {
            try FileManager.default.removeItem(at: cohereVenvPath)
            cohereVenvExists = false
            installedTorchVersion = nil
            currentStep = .idle
            progress = 0
            statusMessage = ""
        } catch {
            self.error = .unknown(error)
        }
    }
}
