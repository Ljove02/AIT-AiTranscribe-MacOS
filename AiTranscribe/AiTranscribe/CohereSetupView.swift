/*
 CohereSetupView.swift
 =====================

 Sheet for installing the Cohere Transcribe runtime (PyTorch + transformers).
 Presented from the Models page when a Cohere model needs it.
 Same layout and behaviour as SummarySetupView.
 */

import SwiftUI

struct CohereSetupView: View {
    @EnvironmentObject var appState: AppState
    @ObservedObject var setupManager: CohereSetupManager
    @Environment(\.dismiss) var dismiss

    var onComplete: (() -> Void)?

    @State private var pythonInfo: PythonInstallationInfo?
    @State private var pythonChecked = false
    @State private var showRemoveConfirmation = false

    private let tint = Color.pink

    var body: some View {
        VStack(spacing: 0) {
            headerSection
            Divider()
            ScrollView {
                VStack(spacing: 20) {
                    if setupManager.isInstalling || setupManager.currentStep == .complete {
                        installationProgressView
                    } else if let error = setupManager.error {
                        errorView(error)
                    } else if appState.cohereRuntimeInstalled {
                        installedView
                    } else {
                        preInstallationView
                    }
                }
                .padding(24)
            }
            Divider()
            footerSection
        }
        .frame(width: 500, height: 470)
        .task {
            let info = await Task.detached { [setupManager] in
                setupManager.findPython()
            }.value
            pythonInfo = info
            pythonChecked = true
        }
    }

    // MARK: - Header

    private var headerSection: some View {
        HStack(spacing: 16) {
            Image(systemName: "waveform.badge.mic")
                .font(.system(size: 34))
                .foregroundStyle(tint.gradient)

            VStack(alignment: .leading, spacing: 4) {
                Text("Cohere Runtime")
                    .font(.title2)
                    .fontWeight(.semibold)
                Text("Runs Cohere Transcribe 2 on the Apple Silicon GPU")
                    .font(.subheadline)
                    .foregroundColor(.secondary)
            }
            Spacer()
        }
        .padding(20)
    }

    // MARK: - Installed

    private var installedView: some View {
        VStack(alignment: .leading, spacing: 20) {
            VStack(alignment: .leading, spacing: 12) {
                Label("Status", systemImage: "checkmark.shield")
                    .font(.headline)
                HStack(spacing: 8) {
                    Circle().fill(.green).frame(width: 8, height: 8)
                    Text("Runtime is installed")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                }
                .padding(.leading, 8)
            }

            Divider()

            VStack(alignment: .leading, spacing: 12) {
                Label("About", systemImage: "info.circle")
                    .font(.headline)
                VStack(alignment: .leading, spacing: 8) {
                    bulletPoint("Cohere Transcribe 2 and 2 Nano run in their own worker process")
                    bulletPoint("Works alongside the NeMo and Whisper backends")
                    bulletPoint("Audio never leaves your Mac")
                }
                .padding(.leading, 8)
            }

            Divider()

            locationSection

            Divider()

            VStack(alignment: .leading, spacing: 8) {
                Label("Remove Runtime", systemImage: "trash")
                    .font(.headline)
                    .foregroundStyle(.red)
                Text("Deletes the runtime environment. Downloaded Cohere models stay in the Hugging Face cache.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Button("Remove Runtime") {
                    showRemoveConfirmation = true
                }
                .foregroundStyle(.red)
                .font(.system(size: 12, weight: .medium))
                .padding(.leading, 8)
                .disabled(appState.loadedModelRequiresCohere)
                .confirmationDialog("Remove Cohere Runtime?", isPresented: $showRemoveConfirmation) {
                    Button("Remove", role: .destructive) {
                        setupManager.removeRuntime()
                        appState.refreshCohereRuntimeState()
                        Task { await appState.fetchAvailableModels() }
                    }
                    Button("Cancel", role: .cancel) {}
                } message: {
                    Text("You can reinstall it later from the Models page.")
                }
                if appState.loadedModelRequiresCohere {
                    Text("Unload the Cohere model first.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .padding(.leading, 8)
                }
            }
        }
    }

    // MARK: - Pre-installation

    private var preInstallationView: some View {
        VStack(alignment: .leading, spacing: 20) {
            VStack(alignment: .leading, spacing: 12) {
                Label("What will be installed", systemImage: "shippingbox")
                    .font(.headline)
                VStack(alignment: .leading, spacing: 8) {
                    bulletPoint("PyTorch with Apple Silicon GPU (MPS) support")
                    bulletPoint("Hugging Face Transformers with Cohere Transcribe 2")
                    bulletPoint("Audio libraries (soundfile, SciPy)")
                    bulletPoint("Requires Apple Silicon and a native arm64 Python 3.12–3.15")
                }
                .padding(.leading, 8)
                HStack(spacing: 4) {
                    Image(systemName: "arrow.down.circle")
                    Text("Runtime download: ~1 GB. Models are downloaded separately.")
                }
                .font(.caption)
                .foregroundColor(.secondary)
                .padding(.leading, 8)
            }

            Divider()

            VStack(alignment: .leading, spacing: 12) {
                Label("Requirements", systemImage: "checklist")
                    .font(.headline)
                pythonStatusView
            }

            Divider()

            locationSection
        }
    }

    private var locationSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label("Installation location", systemImage: "folder")
                .font(.headline)
            Text(setupManager.cohereVenvPath.path)
                .font(.caption)
                .foregroundColor(.secondary)
                .textSelection(.enabled)
        }
    }

    private func bulletPoint(_ text: String) -> some View {
        HStack(alignment: .top, spacing: 8) {
            Text("\u{2022}").foregroundColor(.secondary)
            Text(text).foregroundColor(.secondary)
        }
        .font(.subheadline)
    }

    private var pythonStatusView: some View {
        HStack(spacing: 8) {
            if !pythonChecked {
                ProgressView().scaleEffect(0.7)
                Text("Checking Python...").foregroundStyle(.secondary)
            } else if let python = pythonInfo, python.machine == "arm64" {
                Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
                Text("Python \(python.version) (arm64) found").foregroundStyle(.secondary)
            } else if let python = pythonInfo {
                Image(systemName: "xmark.circle.fill").foregroundStyle(.red)
                VStack(alignment: .leading, spacing: 4) {
                    Text("Python \(python.version) found, but \(python.machine) is unsupported")
                        .foregroundStyle(.red)
                    Text("The Cohere runtime needs a native arm64 Python on Apple Silicon.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            } else {
                Image(systemName: "xmark.circle.fill").foregroundStyle(.red)
                VStack(alignment: .leading, spacing: 4) {
                    Text("Python 3.12–3.15 not found").foregroundStyle(.red)
                    Link("Download from python.org", destination: URL(string: "https://www.python.org/downloads/")!)
                        .font(.caption)
                }
            }
        }
        .font(.subheadline)
        .padding(.leading, 8)
    }

    // MARK: - Progress

    private var visibleSteps: [CohereSetupStep] {
        CohereSetupStep.allCases.filter { $0 != .idle && $0 != .error }
    }

    private var installationProgressView: some View {
        VStack(spacing: 24) {
            VStack(alignment: .leading, spacing: 16) {
                ForEach(visibleSteps, id: \.self) { step in
                    stepRow(step)
                }
            }

            if setupManager.isInstalling {
                VStack(spacing: 8) {
                    ProgressView(value: setupManager.progress)
                        .progressViewStyle(.linear)
                        .tint(tint)
                    Text(setupManager.statusMessage)
                        .font(.caption)
                        .foregroundColor(.secondary)
                        .lineLimit(2)
                        .multilineTextAlignment(.center)
                    if setupManager.currentPackage != nil {
                        Text("PyTorch is the largest download and can take a few minutes.")
                            .font(.caption2)
                            .foregroundColor(.secondary)
                    }
                }
            }

            if setupManager.currentStep == .complete {
                VStack(spacing: 12) {
                    Image(systemName: "checkmark.circle.fill")
                        .font(.system(size: 48))
                        .foregroundColor(.green)
                    Text("Cohere runtime installed!")
                        .font(.headline)
                    if let torch = setupManager.installedTorchVersion {
                        Text("PyTorch \(torch)")
                            .font(.caption)
                            .foregroundColor(.secondary)
                    }
                    Text("You can now download and load Cohere Transcribe models.")
                        .font(.subheadline)
                        .foregroundColor(.secondary)
                        .multilineTextAlignment(.center)
                }
                .padding(.top, 8)
            }
        }
    }

    private func stepRow(_ step: CohereSetupStep) -> some View {
        let currentIndex = visibleSteps.firstIndex(of: setupManager.currentStep) ?? 0
        let stepIndex = visibleSteps.firstIndex(of: step) ?? 0
        let done = setupManager.currentStep == .complete || stepIndex < currentIndex
        let active = stepIndex == currentIndex && setupManager.isInstalling

        return HStack(spacing: 12) {
            Image(systemName: done ? "checkmark.circle.fill" : (active ? "circle.fill" : "circle"))
                .foregroundColor(done ? .green : (active ? tint : .secondary))
                .frame(width: 24)
            Text(step.rawValue)
                .foregroundColor(done || stepIndex <= currentIndex ? .primary : .secondary)
            Spacer()
            if active {
                ProgressView().scaleEffect(0.7)
            }
        }
    }

    // MARK: - Error

    private func errorView(_ error: CohereSetupError) -> some View {
        VStack(spacing: 16) {
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.system(size: 48))
                .foregroundColor(.red)
            Text("Installation Failed")
                .font(.headline)
            Text(error.localizedDescription)
                .font(.subheadline)
                .foregroundColor(.secondary)
                .multilineTextAlignment(.center)
                .lineLimit(8)
                .padding(.horizontal)
            Button("Try Again") {
                setupManager.error = nil
                startInstallation()
            }
            .buttonStyle(.borderedProminent)
            .tint(tint)
        }
        .padding()
    }

    // MARK: - Footer

    private var footerSection: some View {
        HStack {
            Button("Cancel") {
                if setupManager.isInstalling {
                    setupManager.cancelInstall()
                }
                dismiss()
            }
            .keyboardShortcut(.cancelAction)

            Spacer()

            if setupManager.currentStep == .complete || appState.cohereRuntimeInstalled {
                Button("Done") {
                    onComplete?()
                    dismiss()
                }
                .buttonStyle(.borderedProminent)
                .tint(tint)
                .keyboardShortcut(.defaultAction)
            } else if !setupManager.isInstalling && setupManager.error == nil {
                Button("Install Runtime") {
                    startInstallation()
                }
                .buttonStyle(.borderedProminent)
                .tint(tint)
                .keyboardShortcut(.defaultAction)
                .disabled(!pythonChecked || pythonInfo?.machine != "arm64")
            }
        }
        .padding(20)
    }

    // MARK: - Actions

    private func startInstallation() {
        Task {
            do {
                try await setupManager.installRuntime()
                appState.refreshCohereRuntimeState()
                await appState.fetchAvailableModels()
            } catch {
                setupManager.error = (error as? CohereSetupError) ?? .unknown(error)
            }
        }
    }
}

#Preview {
    CohereSetupView(setupManager: CohereSetupManager())
        .environmentObject(AppState())
}
