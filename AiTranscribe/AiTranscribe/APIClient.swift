/*
 APIClient.swift
 ===============

 This file handles HTTP communication with our Python backend.

 WHAT IS HTTP?
 -------------
 HTTP (HyperText Transfer Protocol) is how computers talk over the internet.

 Key concepts:
 - URL: The address (like http://127.0.0.1:8770/status)
 - Methods: GET (read), POST (create/action), PUT (update), DELETE (remove)
 - Headers: Metadata about the request
 - Body: The actual data being sent

 WHAT IS async/await?
 --------------------
 Network requests take time. We don't want to freeze the app while waiting.

 Old way (callbacks):
   fetchData { result in
       // handle result
   }

 New way (async/await):
   let result = await fetchData()  // Waits without blocking

 async = "this function might pause"
 await = "pause here until done"

 WHAT IS Codable?
 ----------------
 Codable is Swift's way to convert between:
 - Swift objects <-> JSON

 Example:
   struct Person: Codable {
       let name: String
       let age: Int
   }

   // JSON: {"name": "John", "age": 30}
   // Swift: Person(name: "John", age: 30)

 The compiler auto-generates conversion code!
 */

import Foundation

/// Errors that can occur when talking to the API
enum APIError: Error, LocalizedError {
    case serverNotRunning
    case invalidResponse
    case decodingError(Error)
    case serverError(String)

    var errorDescription: String? {
        switch self {
        case .serverNotRunning:
            return "Backend server is not running"
        case .invalidResponse:
            return "Invalid response from server"
        case .decodingError(let error):
            return "Failed to decode response: \(error.localizedDescription)"
        case .serverError(let message):
            return message
        }
    }
}

/// Client for communicating with the AiTranscribe Python backend
enum BackendPort {
    static let value = 8770
}

class APIClient {

    // =========================================================================
    // CONFIGURATION
    // =========================================================================

    /// Base URL for the API
    private let baseURL: URL

    /// Shared URLSession for making requests
    private let session: URLSession

    /// JSON decoder configured for our API
    private let decoder: JSONDecoder

    /// JSON encoder for sending data
    private let encoder: JSONEncoder

    // =========================================================================
    // INITIALIZATION
    // =========================================================================

    init(host: String = "127.0.0.1", port: Int = BackendPort.value) {
        /*
         URL(string:) can fail, so it returns Optional.
         We use ! here because we know this URL is valid.
         In production code, you'd handle this more gracefully.
         */
        self.baseURL = URL(string: "http://\(host):\(port)")!

        /*
         URLSession is Apple's networking API.
         .shared is a pre-configured singleton.
         */
        self.session = URLSession.shared

        self.decoder = JSONDecoder()
        self.encoder = JSONEncoder()
    }


    // =========================================================================
    // HELPER METHODS
    // =========================================================================

    /// Make a GET request and decode the response
    private func get<T: Decodable>(_ endpoint: String) async throws -> T {
        let url = baseURL.appendingPathComponent(endpoint)

        /*
         session.data(from:) makes the HTTP request.
         It returns a tuple: (data, response)
         - data = the response body (JSON)
         - response = metadata (status code, headers, etc.)

         'try await' because:
         - 'try' = this can throw an error (network failed, etc.)
         - 'await' = this is async, wait for it
         */
        let (data, response) = try await session.data(from: url)

        // Check for HTTP errors
        try checkResponse(response, data: data, context: endpoint)

        // Decode JSON to Swift object
        do {
            return try decoder.decode(T.self, from: data)
        } catch {
            throw APIError.decodingError(error)
        }
    }

    /// Make a POST request and decode the response
    private func post<T: Decodable>(_ endpoint: String, body: Data? = nil, timeoutInterval: TimeInterval? = nil) async throws -> T {
        let url = baseURL.appendingPathComponent(endpoint)

        /*
         URLRequest lets us customize the request.
         For POST, we need to set:
         - HTTP method
         - Content-Type header
         - Body (if any)
         */
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = body
        if let timeoutInterval {
            request.timeoutInterval = timeoutInterval
        }

        let (data, response) = try await session.data(for: request)

        try checkResponse(response, data: data, context: endpoint)

        do {
            return try decoder.decode(T.self, from: data)
        } catch {
            throw APIError.decodingError(error)
        }
    }

    /// Check if the HTTP response indicates success
    private func checkResponse(_ response: URLResponse, data: Data? = nil, context: String? = nil) throws {
        /*
         URLResponse is generic. HTTPURLResponse has HTTP-specific info.
         We cast to access the statusCode.
         */
        guard let httpResponse = response as? HTTPURLResponse else {
            throw APIError.invalidResponse
        }

        /*
         HTTP status codes:
         - 200-299 = Success
         - 400-499 = Client error (your fault)
         - 500-599 = Server error (server's fault)
         */
        guard (200...299).contains(httpResponse.statusCode) else {
            let message = buildServerErrorMessage(
                statusCode: httpResponse.statusCode,
                data: data,
                context: context
            )
            print("APIClient: \(message)")
            throw APIError.serverError(message)
        }
    }

    private func buildServerErrorMessage(statusCode: Int, data: Data?, context: String? = nil) -> String {
        let prefix = context.map { "\($0) returned status \(statusCode)" } ?? "Server returned status \(statusCode)"

        guard let data, !data.isEmpty else {
            return prefix
        }

        if let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let detail = json["detail"] {
            if let detailString = detail as? String, !detailString.isEmpty {
                return "\(prefix): \(detailString)"
            }

            if let detailItems = detail as? [[String: Any]], !detailItems.isEmpty {
                let messages = detailItems.prefix(4).map { item in
                    let location = (item["loc"] as? [Any])?
                        .map { String(describing: $0) }
                        .joined(separator: ".")
                    let description = (item["msg"] as? String)
                        ?? (item["type"] as? String)
                        ?? "validation error"
                    if let location, !location.isEmpty {
                        return "\(location): \(description)"
                    }
                    return description
                }
                return "\(prefix): \(messages.joined(separator: "; "))"
            }
        }

        if let body = String(data: data, encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !body.isEmpty {
            return "\(prefix): \(body)"
        }

        return prefix
    }

    private func readErrorBody(from asyncBytes: URLSession.AsyncBytes, maxBytes: Int = 8192) async throws -> Data {
        var bodyData = Data()
        for try await byte in asyncBytes {
            bodyData.append(contentsOf: [byte])
            if bodyData.count >= maxBytes {
                break
            }
        }
        return bodyData
    }

    private func logJSONPayload(_ data: Data, label: String) {
        guard let body = String(data: data, encoding: .utf8) else {
            print("APIClient: \(label) payload is not valid UTF-8 (\(data.count) bytes)")
            return
        }
        print("APIClient: \(label) payload: \(body)")
    }


    // =========================================================================
    // API ENDPOINTS
    // =========================================================================

    // MARK: - Health & Status

    /// Check if server is running
    func healthCheck() async throws -> Bool {
        let _: HealthResponse = try await get("/health")
        return true
    }

    /// Get server status
    func getStatus() async throws -> StatusResponse {
        return try await get("/status")
    }


    // MARK: - Model Management

    /// List all available ASR models
    func listModels() async throws -> [ModelInfoResponse] {
        return try await get("/models")
    }

    /// Get info about a specific model
    func getModelInfo(modelId: String) async throws -> ModelInfoResponse {
        return try await get("/models/\(modelId)")
    }

    /// Load a specific ASR model (large models like whisper-large-v3 can take minutes)
    func loadModel(modelId: String = "parakeet-v2") async throws -> MessageResponse {
        let request = LoadModelRequest(modelId: modelId)
        let body = try encoder.encode(request)
        return try await post("/load", body: body, timeoutInterval: 600)
    }

    /// Unload the ASR model
    func unloadModel() async throws -> MessageResponse {
        return try await post("/unload")
    }


    // MARK: - Storage & Downloads

    /// Get storage information
    func getStorageInfo() async throws -> StorageInfoResponse {
        return try await get("/storage")
    }

    /// Download a model with progress updates via SSE
    func downloadModel(modelId: String, onProgress: @escaping (DownloadProgressEvent) -> Void) async throws {
        let url = baseURL.appendingPathComponent("/models/\(modelId)/download")

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.timeoutInterval = 3600  // 1 hour max for large downloads

        let (asyncBytes, response) = try await session.bytes(for: request)

        try checkResponse(response)

        // Process SSE stream
        for try await line in asyncBytes.lines {
            if line.hasPrefix("data: ") {
                let jsonString = String(line.dropFirst(6))
                if let data = jsonString.data(using: .utf8),
                   let event = try? decoder.decode(DownloadProgressEvent.self, from: data) {
                    await MainActor.run {
                        onProgress(event)
                    }
                }
            }
        }
    }

    /// Delete a downloaded model
    func deleteModel(modelId: String) async throws -> MessageResponse {
        let url = baseURL.appendingPathComponent("/models/\(modelId)")

        var request = URLRequest(url: url)
        request.httpMethod = "DELETE"

        let (data, response) = try await session.data(for: request)

        try checkResponse(response)

        do {
            return try decoder.decode(MessageResponse.self, from: data)
        } catch {
            throw APIError.decodingError(error)
        }
    }


    // MARK: - Audio Devices

    /// Get available audio input devices
    func getDevices() async throws -> [AudioDevice] {
        return try await get("/devices")
    }


    // MARK: - Recording

    /// Start recording
    func startRecording() async throws -> MessageResponse {
        return try await post("/recording/start")
    }

    /// Stop recording and get transcription
    func stopRecording() async throws -> TranscriptionResponse {
        return try await post("/recording/stop")
    }

    /// Cancel recording
    func cancelRecording() async throws -> MessageResponse {
        return try await post("/recording/cancel")
    }

    /// Get current recording status
    func getRecordingStatus() async throws -> RecordingStatusResponse {
        return try await get("/recording/status")
    }

    /// Transcribe audio data (WAV format)
    /// Used when Swift records audio directly and sends to backend
    func transcribeAudioData(_ wavData: Data) async throws -> TranscriptionResponse {
        let url = baseURL.appendingPathComponent("/transcribe")

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 600  // 10 minutes safety net for long transcriptions

        // Create multipart form data for file upload
        let boundary = UUID().uuidString
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        var body = Data()

        // Add audio file - the /transcribe endpoint expects a file field named "file"
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n".data(using: .utf8)!)
        body.append("Content-Type: audio/wav\r\n\r\n".data(using: .utf8)!)
        body.append(wavData)
        body.append("\r\n".data(using: .utf8)!)

        body.append("--\(boundary)--\r\n".data(using: .utf8)!)

        request.httpBody = body

        let (data, response) = try await session.data(for: request)

        try checkResponse(response)

        do {
            return try decoder.decode(TranscriptionResponse.self, from: data)
        } catch {
            throw APIError.decodingError(error)
        }
    }


    /// Transcribe audio data with SSE progress updates
    /// Sends audio to /transcribe-stream and reads heartbeat events until completion
    func transcribeAudioDataWithProgress(
        _ wavData: Data,
        onProgress: @escaping (Double, Double) -> Void  // (progress, elapsed)
    ) async throws -> TranscriptionResponse {
        let url = baseURL.appendingPathComponent("/transcribe-stream")

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.timeoutInterval = 600  // 10 minutes safety net

        // Build multipart body (same format as transcribeAudioData)
        let boundary = UUID().uuidString
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        var body = Data()
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n".data(using: .utf8)!)
        body.append("Content-Type: audio/wav\r\n\r\n".data(using: .utf8)!)
        body.append(wavData)
        body.append("\r\n".data(using: .utf8)!)
        body.append("--\(boundary)--\r\n".data(using: .utf8)!)

        request.httpBody = body

        let (asyncBytes, response) = try await session.bytes(for: request)
        try checkResponse(response)

        // Process SSE stream (same pattern as downloadModel and startStreamingRecording)
        for try await line in asyncBytes.lines {
            if line.hasPrefix("data: ") {
                let jsonString = String(line.dropFirst(6))
                if let data = jsonString.data(using: .utf8),
                   let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let type = json["type"] as? String {

                    switch type {
                    case "heartbeat":
                        let progress = json["progress"] as? Double ?? 0.0
                        let elapsed = json["elapsed"] as? Double ?? 0.0
                        await MainActor.run {
                            onProgress(progress, elapsed)
                        }

                    case "complete":
                        let text = json["text"] as? String ?? ""
                        let duration = json["duration_seconds"] as? Double ?? 0.0
                        let processingTime = json["processing_time"] as? Double ?? 0.0
                        let realtimeFactor = json["realtime_factor"] as? Double ?? 0.0
                        return TranscriptionResponse(
                            text: text,
                            durationSeconds: duration,
                            processingTime: processingTime,
                            realtimeFactor: realtimeFactor
                        )

                    case "error":
                        let message = json["message"] as? String ?? "Unknown error"
                        throw APIError.serverError(message)

                    default:
                        break
                    }
                }
            }
        }

        // If stream ends without a complete event
        throw APIError.serverError("Transcription stream ended unexpectedly")
    }

    /// Transcribe uploaded audio through the batch pipeline.
    /// Used by normal recordings once they are long enough to benefit from chunking.
    func transcribeAudioDataInBatches(
        _ wavData: Data,
        modelId: String,
        ramBudgetMB: Int,
        onEvent: @escaping (SessionTranscriptionEvent) -> Void
    ) async throws -> TranscriptionResponse {
        let url = baseURL.appendingPathComponent("/transcribe-batch-stream")

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.timeoutInterval = 7200

        let boundary = UUID().uuidString
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        var body = Data()
        appendFormField(name: "model_id", value: modelId, boundary: boundary, to: &body)
        appendFormField(name: "ram_budget_mb", value: String(ramBudgetMB), boundary: boundary, to: &body)
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n".data(using: .utf8)!)
        body.append("Content-Type: audio/wav\r\n\r\n".data(using: .utf8)!)
        body.append(wavData)
        body.append("\r\n".data(using: .utf8)!)
        body.append("--\(boundary)--\r\n".data(using: .utf8)!)

        request.httpBody = body

        let (asyncBytes, response) = try await session.bytes(for: request)
        try checkResponse(response, context: "/transcribe-batch-stream")

        var totalAudioSeconds = 0.0

        for try await line in asyncBytes.lines {
            guard line.hasPrefix("data: ") else { continue }

            let jsonString = String(line.dropFirst(6))
            guard let data = jsonString.data(using: .utf8),
                  let event = try? decoder.decode(SessionTranscriptionEvent.self, from: data) else {
                continue
            }

            await MainActor.run {
                onEvent(event)
            }

            switch event.event {
            case "started":
                totalAudioSeconds = event.totalAudioSeconds ?? totalAudioSeconds

            case "done":
                let processingTime = event.totalTime ?? 0
                let realtimeFactor = processingTime > 0 && totalAudioSeconds > 0
                    ? totalAudioSeconds / processingTime
                    : 0
                return TranscriptionResponse(
                    text: event.fullText ?? "",
                    durationSeconds: totalAudioSeconds,
                    processingTime: processingTime,
                    realtimeFactor: realtimeFactor
                )

            case "error":
                throw APIError.serverError(event.message ?? "Batch transcription failed")

            case "cancelled":
                throw APIError.serverError("Batch transcription cancelled")

            default:
                break
            }
        }

        throw APIError.serverError("Batch transcription stream ended unexpectedly")
    }

    private func appendFormField(name: String, value: String, boundary: String, to body: inout Data) {
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n".data(using: .utf8)!)
        body.append("\(value)\r\n".data(using: .utf8)!)
    }


    // MARK: - Streaming Transcription

    /// Start streaming transcription session
    /// Returns an AsyncThrowingStream that yields transcription events
    func startStreamingRecording(onPartial: @escaping (String) -> Void, onFinal: @escaping (String) -> Void) async throws {
        let url = baseURL.appendingPathComponent("/recording/stream")

        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.timeoutInterval = 300  // 5 minutes max for streaming

        let (asyncBytes, response) = try await session.bytes(for: request)

        try checkResponse(response)

        // Process SSE stream
        for try await line in asyncBytes.lines {
            // SSE format: "data: {...json...}"
            if line.hasPrefix("data: ") {
                let jsonString = String(line.dropFirst(6))
                if let data = jsonString.data(using: .utf8),
                   let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let type = json["type"] as? String,
                   let text = json["text"] as? String {

                    await MainActor.run {
                        if type == "partial" {
                            onPartial(text)
                        } else if type == "final" {
                            onFinal(text)
                        }
                    }
                }
            }
        }
    }

    /// Stop the streaming transcription session
    func stopStreamingRecording() async throws -> MessageResponse {
        return try await post("/recording/stream/stop")
    }


    // MARK: - NeMo Status

    /// Get NeMo availability status
    func getNemoStatus() async throws -> NemoStatusResponse {
        return try await get("/nemo/status")
    }

    // MARK: - Session Transcription

    /// Start batch transcription of a session recording with SSE progress updates.
    func transcribeSession(
        sessionDir: String,
        modelId: String,
        ramBudgetMB: Int,
        onEvent: @escaping (SessionTranscriptionEvent) -> Void
    ) async throws {
        let url = baseURL.appendingPathComponent("/session/transcribe")

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.timeoutInterval = 7200  // 2 hours max for long recordings

        let body: [String: Any] = [
            "session_dir": sessionDir,
            "model_id": modelId,
            "ram_budget_mb": ramBudgetMB,
        ]
        request.httpBody = try JSONSerialization.data(withJSONObject: body)

        let (asyncBytes, response) = try await session.bytes(for: request)
        try checkResponse(response)

        for try await line in asyncBytes.lines {
            if line.hasPrefix("data: ") {
                let jsonString = String(line.dropFirst(6))
                if let data = jsonString.data(using: .utf8),
                   let event = try? decoder.decode(SessionTranscriptionEvent.self, from: data) {
                    await MainActor.run {
                        onEvent(event)
                    }
                }
            }
        }
    }

    /// Cancel an active batch transcription
    func cancelSessionTranscription() async throws -> MessageResponse {
        return try await post("/session/cancel-transcription")
    }

    /// Estimate batch count and processing time
    func estimateSessionBatches(
        audioDuration: Double,
        modelId: String,
        ramBudgetMB: Int
    ) async throws -> SessionEstimateResponse {
        let url = baseURL.appendingPathComponent("/session/estimate")

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")

        let body: [String: Any] = [
            "audio_duration_seconds": audioDuration,
            "model_id": modelId,
            "ram_budget_mb": ramBudgetMB,
        ]
        request.httpBody = try JSONSerialization.data(withJSONObject: body)

        let (data, response) = try await session.data(for: request)
        try checkResponse(response)
        return try decoder.decode(SessionEstimateResponse.self, from: data)
    }

    // MARK: - Summary Runtime & Models

    func getSummaryRuntimeStatus() async throws -> SummaryRuntimeStatusResponse {
        return try await get("/summary/runtime/status")
    }

    func listSummaryModels() async throws -> [SummaryModelInfoResponse] {
        return try await get("/summary/models")
    }

    func downloadSummaryModel(modelId: String, onProgress: @escaping (DownloadProgressEvent) -> Void) async throws {
        let url = baseURL.appendingPathComponent("/summary/models/\(modelId)/download")

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.timeoutInterval = 3600

        let (asyncBytes, response) = try await session.bytes(for: request)
        try checkResponse(response)

        for try await line in asyncBytes.lines {
            if line.hasPrefix("data: ") {
                let jsonString = String(line.dropFirst(6))
                if let data = jsonString.data(using: .utf8),
                   let event = try? decoder.decode(DownloadProgressEvent.self, from: data) {
                    await MainActor.run {
                        onProgress(event)
                    }
                }
            }
        }
    }

    func deleteSummaryModel(modelId: String) async throws -> MessageResponse {
        let url = baseURL.appendingPathComponent("/summary/models/\(modelId)")
        var request = URLRequest(url: url)
        request.httpMethod = "DELETE"
        let (data, response) = try await session.data(for: request)
        try checkResponse(response)
        return try decoder.decode(MessageResponse.self, from: data)
    }

    func summarizeSession(
        sessionDir: String,
        modelId: String,
        presets: [SummaryGenerationPresetRequest],
        onEvent: @escaping (SessionSummaryEvent) -> Void
    ) async throws {
        let url = baseURL.appendingPathComponent("/session/summarize")

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.timeoutInterval = 7200

        let body: [String: Any] = [
            "session_dir": sessionDir,
            "model_id": modelId,
            "presets": try presets.map { preset in
                let data = try encoder.encode(preset)
                return try JSONSerialization.jsonObject(with: data)
            },
        ]
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        if let httpBody = request.httpBody {
            logJSONPayload(httpBody, label: "/session/summarize")
        }

        let (asyncBytes, response) = try await session.bytes(for: request)
        if let httpResponse = response as? HTTPURLResponse,
           !(200...299).contains(httpResponse.statusCode) {
            let errorData = try await readErrorBody(from: asyncBytes)
            let message = buildServerErrorMessage(
                statusCode: httpResponse.statusCode,
                data: errorData,
                context: "/session/summarize"
            )
            print("APIClient: \(message)")
            throw APIError.serverError(message)
        }
        try checkResponse(response, context: "/session/summarize")

        var sawTerminalEvent = false
        for try await line in asyncBytes.lines {
            if line.hasPrefix("data: ") {
                let jsonString = String(line.dropFirst(6))
                if let data = jsonString.data(using: .utf8),
                   let event = try? decoder.decode(SessionSummaryEvent.self, from: data) {
                    if ["batch_complete", "error", "cancelled"].contains(event.event) {
                        sawTerminalEvent = true
                    }
                    await MainActor.run {
                        onEvent(event)
                    }
                }
            }
        }

        if !sawTerminalEvent {
            throw NSError(
                domain: "AiTranscribe.APIClient",
                code: -102,
                userInfo: [NSLocalizedDescriptionKey: "Summary stream ended unexpectedly."]
            )
        }
    }

    func polishLocally(
        inputText: String,
        modelId: String,
        presetId: String,
        displayName: String,
        systemPrompt: String,
        maxOutputTokens: Int,
        screenshotDataURL: String? = nil,
        onEvent: @escaping (SessionSummaryEvent) -> Void
    ) async throws {
        let url = baseURL.appendingPathComponent("/polish/local")

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.timeoutInterval = 7200

        var body: [String: Any] = [
            "model_id": modelId,
            "input_text": inputText,
            "preset_id": presetId,
            "display_name": displayName,
            "system_prompt": systemPrompt,
            "max_output_tokens": maxOutputTokens,
        ]
        if let screenshotDataURL {
            body["screenshot_data_url"] = screenshotDataURL
        }
        request.httpBody = try JSONSerialization.data(withJSONObject: body)

        let (asyncBytes, response) = try await session.bytes(for: request)
        if let httpResponse = response as? HTTPURLResponse,
           !(200...299).contains(httpResponse.statusCode) {
            let errorData = try await readErrorBody(from: asyncBytes)
            let message = buildServerErrorMessage(
                statusCode: httpResponse.statusCode,
                data: errorData,
                context: "/polish/local"
            )
            print("APIClient: \(message)")
            throw APIError.serverError(message)
        }
        try checkResponse(response, context: "/polish/local")

        var sawTerminalEvent = false
        for try await line in asyncBytes.lines {
            if line.hasPrefix("data: ") {
                let jsonString = String(line.dropFirst(6))
                if let data = jsonString.data(using: .utf8),
                   let event = try? decoder.decode(SessionSummaryEvent.self, from: data) {
                    if ["done", "error", "cancelled", "batch_complete"].contains(event.event) {
                        sawTerminalEvent = true
                    }
                    await MainActor.run {
                        onEvent(event)
                    }
                }
            }
        }

        if !sawTerminalEvent {
            throw NSError(
                domain: "AiTranscribe.APIClient",
                code: -103,
                userInfo: [NSLocalizedDescriptionKey: "Local polish stream ended unexpectedly."]
            )
        }
    }

    func cancelSessionSummary() async throws -> MessageResponse {
        return try await post("/session/cancel-summary")
    }
}


// =============================================================================
// RESPONSE MODELS
// =============================================================================
/*
 These structs match the JSON responses from our Python API.
 Codable auto-generates the JSON parsing code.

 CodingKeys let us map Python's snake_case to Swift's camelCase:
   Python: "model_loaded" -> Swift: modelLoaded
 */

struct HealthResponse: Codable {
    let status: String
    let service: String
}

struct StatusResponse: Codable {
    let status: String
    let modelLoaded: Bool
    let modelId: String?
    let modelName: String?
    let device: String?

    enum CodingKeys: String, CodingKey {
        case status
        case modelLoaded = "model_loaded"
        case modelId = "model_id"
        case modelName = "model_name"
        case device
    }
}

struct ModelInfoResponse: Codable, Identifiable {
    let id: String
    let name: String
    let displayName: String
    let author: String
    let type: String           // "nemo", "whisper" or "cohere"
    let languages: [String]
    let languageNames: [String]
    let description: String
    let multilingual: Bool
    let sizeMB: Int            // Download size in MB
    let ramMB: Int             // RAM usage in MB
    let streamingNative: Bool  // Is model optimized for streaming?
    let downloaded: Bool       // Is model downloaded?
    let downloadUrl: String?   // URL for download (Whisper only)
    let modelUrl: String?      // URL to model page (HuggingFace/GitHub)
    let path: String?          // Path to model file
    let nemoRequired: Bool     // Does this model require NeMo?
    let cohereRequired: Bool?  // Does this model run in the Cohere runtime? (nil on older backends)

    enum CodingKeys: String, CodingKey {
        case id, name, languages, description, multilingual, author, type, downloaded, path
        case displayName = "display_name"
        case languageNames = "language_names"
        case sizeMB = "size_mb"
        case ramMB = "ram_mb"
        case streamingNative = "streaming_native"
        case downloadUrl = "download_url"
        case modelUrl = "model_url"
        case nemoRequired = "nemo_required"
        case cohereRequired = "cohere_required"
    }

    /// True for Cohere Transcribe models, which need the Cohere runtime (cohere-venv)
    var requiresCohere: Bool {
        cohereRequired ?? (type == "cohere")
    }

    /// Models that support batch/session transcription (Whisper, Cohere + batch-capable NeMo)
    var sessionCompatible: Bool {
        type == "whisper" || type == "cohere" || ["parakeet-v2", "parakeet-v3"].contains(id)
    }

    /// Size in GB for display
    var sizeGB: Double {
        return Double(sizeMB) / 1024.0
    }

    /// RAM in GB for display
    var ramGB: Double {
        return Double(ramMB) / 1024.0
    }
}

/// Storage information response
struct StorageInfoResponse: Codable {
    let storagePath: String
    let whisperPath: String
    let huggingfaceCache: String
    let totalSizeMB: Int
    let modelCount: Int

    enum CodingKeys: String, CodingKey {
        case storagePath = "storage_path"
        case whisperPath = "whisper_path"
        case huggingfaceCache = "huggingface_cache"
        case totalSizeMB = "total_size_mb"
        case modelCount = "model_count"
    }
}

/// Download progress event
struct DownloadProgressEvent: Codable {
    let status: String         // "downloading", "verifying", "complete", "error"
    let progress: Double?
    let downloadedMB: Int?
    let totalMB: Int?
    let path: String?
    let message: String?

    enum CodingKeys: String, CodingKey {
        case status, progress, path, message
        case downloadedMB = "downloaded_mb"
        case totalMB = "total_mb"
    }
}

struct LoadModelRequest: Codable {
    let modelId: String

    enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
    }
}

struct MessageResponse: Codable {
    let message: String
    let success: Bool
}

struct TranscriptionResponse: Codable {
    let text: String
    let durationSeconds: Double
    let processingTime: Double
    let realtimeFactor: Double

    enum CodingKeys: String, CodingKey {
        case text
        case durationSeconds = "duration_seconds"
        case processingTime = "processing_time"
        case realtimeFactor = "realtime_factor"
    }
}

struct RecordingStatusResponse: Codable {
    let isRecording: Bool
    let durationSeconds: Double
    let volume: Double

    enum CodingKeys: String, CodingKey {
        case isRecording = "is_recording"
        case durationSeconds = "duration_seconds"
        case volume
    }
}

/// NeMo availability status response
struct NemoStatusResponse: Codable {
    let nemoAvailable: Bool
    let nemoVersion: String?
    let torchVersion: String?
    let device: String
    let backendMode: String

    enum CodingKeys: String, CodingKey {
        case device
        case nemoAvailable = "nemo_available"
        case nemoVersion = "nemo_version"
        case torchVersion = "torch_version"
        case backendMode = "backend_mode"
    }
}

/// SSE event from batch session transcription
struct SessionTranscriptionEvent: Codable {
    let event: String                // started, batch_progress, batch_complete, stats, done, error, cancelled
    let batch: Int?
    let total: Int?
    let totalBatches: Int?
    let percent: Double?
    let batchText: String?
    let cpuPercent: Double?
    let memoryMb: Double?
    let etaSeconds: Double?
    let avgBatchTime: Double?
    let fullText: String?
    let totalTime: Double?
    let wordCount: Int?
    let partialText: String?
    let batchesCompleted: Int?
    let message: String?
    let chunkDuration: Int?
    let totalAudioSeconds: Double?

    enum CodingKeys: String, CodingKey {
        case event, batch, total, percent, message
        case totalBatches = "total_batches"
        case batchText = "batch_text"
        case cpuPercent = "cpu_percent"
        case memoryMb = "memory_mb"
        case etaSeconds = "eta_seconds"
        case avgBatchTime = "avg_batch_time"
        case fullText = "full_text"
        case totalTime = "total_time"
        case wordCount = "word_count"
        case partialText = "partial_text"
        case batchesCompleted = "batches_completed"
        case chunkDuration = "chunk_duration"
        case totalAudioSeconds = "total_audio_seconds"
    }
}

struct SummaryRuntimeStatusResponse: Codable {
    let installed: Bool
    let ready: Bool
    let venvPath: String
    let pythonPath: String?
    let workerPath: String?
    let requirementsPath: String?
    let mlxVlmAvailable: Bool

    enum CodingKeys: String, CodingKey {
        case installed, ready
        case venvPath = "venv_path"
        case pythonPath = "python_path"
        case workerPath = "worker_path"
        case requirementsPath = "requirements_path"
        case mlxVlmAvailable = "mlx_vlm_available"
    }
}

struct SummaryModelInfoResponse: Codable, Identifiable {
    let id: String
    let displayName: String
    let provider: String
    let engine: String
    let quantization: String
    let contextTokens: Int
    let downloadSizeMB: Int
    let residentModelRamMB: Int
    let downloaded: Bool
    let supportsVision: Bool
    let recommended: Bool
    let path: String?
    let modelUrl: String?
    let kvBytesPerTokenDefault: Int
    let kvBytesPerTokenQuantized: Int

    enum CodingKeys: String, CodingKey {
        case id, provider, engine, quantization, downloaded, recommended, path
        case displayName = "display_name"
        case contextTokens = "context_tokens"
        case downloadSizeMB = "download_size_mb"
        case residentModelRamMB = "resident_model_ram_mb"
        case supportsVision = "supports_vision"
        case modelUrl = "model_url"
        case kvBytesPerTokenDefault = "kv_bytes_per_token_default"
        case kvBytesPerTokenQuantized = "kv_bytes_per_token_quantized"
    }
}

struct SummaryMemoryEstimateResponse: Codable, Equatable {
    let estimatedPromptTokens: Int
    let estimatedTranscriptTokens: Int
    let reservedOutputTokens: Int
    let requiredContextTokens: Int
    let contextUtilization: Double
    let residentModelRamMB: Int
    let estimatedKVCacheRamMB: Int
    let estimatedTotalRamMB: Int
    let physicalRamMB: Int
    let memoryBudgetMB: Int
    let willQuantizeKV: Bool
    let fitsMemoryBudget: Bool

    enum CodingKeys: String, CodingKey {
        case contextUtilization = "context_utilization"
        case estimatedPromptTokens = "estimated_prompt_tokens"
        case estimatedTranscriptTokens = "estimated_transcript_tokens"
        case reservedOutputTokens = "reserved_output_tokens"
        case requiredContextTokens = "required_context_tokens"
        case residentModelRamMB = "resident_model_ram_mb"
        case estimatedKVCacheRamMB = "estimated_kv_cache_ram_mb"
        case estimatedTotalRamMB = "estimated_total_ram_mb"
        case physicalRamMB = "physical_ram_mb"
        case memoryBudgetMB = "memory_budget_mb"
        case willQuantizeKV = "will_quantize_kv"
        case fitsMemoryBudget = "fits_memory_budget"
    }
}

struct SessionSummaryEvent: Codable {
    let event: String
    let presetId: String?
    let presetIds: [String]?
    let displayName: String?
    let fileName: String?
    let modelId: String?
    let modelName: String?
    let text: String?
    let message: String?
    let memoryEstimate: SummaryMemoryEstimateResponse?
    let kvQuantized: Bool?
    let kvBits: Double?
    let kvQuantScheme: String?
    let processingTimeSeconds: Double?
    let outputWordCount: Int?
    let targetWords: Int?
    let maxOutputTokens: Int?
    let batchIndex: Int?
    let totalPresets: Int?

    enum CodingKeys: String, CodingKey {
        case event, text, message
        case presetId = "preset_id"
        case presetIds = "preset_ids"
        case displayName = "display_name"
        case fileName = "file_name"
        case modelId = "model_id"
        case modelName = "model_name"
        case memoryEstimate = "memory_estimate"
        case kvQuantized = "kv_quantized"
        case kvBits = "kv_bits"
        case kvQuantScheme = "kv_quant_scheme"
        case processingTimeSeconds = "processing_time_seconds"
        case outputWordCount = "output_word_count"
        case targetWords = "target_words"
        case maxOutputTokens = "max_output_tokens"
        case batchIndex = "batch_index"
        case totalPresets = "total_presets"
    }
}

/// Response from /session/estimate
struct SessionEstimateResponse: Codable {
    let numBatches: Int
    let chunkDurationSeconds: Int
    let estimatedTimeSeconds: Double
    let availableRamMb: Int
    let modelRamMb: Int

    enum CodingKeys: String, CodingKey {
        case numBatches = "num_batches"
        case chunkDurationSeconds = "chunk_duration_seconds"
        case estimatedTimeSeconds = "estimated_time_seconds"
        case availableRamMb = "available_ram_mb"
        case modelRamMb = "model_ram_mb"
    }
}
