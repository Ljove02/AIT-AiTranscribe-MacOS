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
            return "Python 3.11 or newer is not installed. Please install it from python.org."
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
    static let minimumPythonMinor = 11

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
        let pythonPaths = [
            "/Library/Frameworks/Python.framework/Versions/3.13/bin/python3",
            "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3",
            "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3",
            "/opt/homebrew/bin/python3.13",
            "/opt/homebrew/bin/python3.12",
            "/opt/homebrew/bin/python3.11",
            "/opt/homebrew/bin/python3",
            "/usr/local/bin/python3",
            "/usr/bin/python3",
        ]

        var fallback: PythonInstallationInfo?
        for path in pythonPaths {
            guard FileManager.default.fileExists(atPath: path),
                  let info = Self.pythonInfo(at: path),
                  Self.isPythonVersionOk(info.version) else {
                continue
            }
            if info.machine == "arm64" {
                return info
            }
            if fallback == nil {
                fallback = info
            }
        }
        return fallback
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
        return components[0] == 3 && components[1] >= minimumPythonMinor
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
