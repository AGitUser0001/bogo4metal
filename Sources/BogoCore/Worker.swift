import Foundation

public struct Credentials: Sendable {
    let uuid: String
    let nickname: String
    let code: String

    /// Reads BOGO_UUID, BOGO_NICK and BOGO_CODE; the environment wins over the file.
    public init(environment: [String: String], envFile: String?) throws {
        var values: [String: String] = [:]
        if let envFile {
            for line in try String(contentsOfFile: envFile, encoding: .utf8).split(whereSeparator: \.isNewline) {
                let pair = line.split(separator: "=", maxSplits: 1).map { $0.trimmingCharacters(in: .whitespaces) }
                guard pair.count == 2, !pair[0].hasPrefix("#") else { continue }
                values[pair[0]] = pair[1].trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
            }
        }
        func value(_ key: String) throws -> String {
            guard let value = environment[key] ?? values[key], !value.isEmpty else {
                throw ScannerError("\(key) is not set")
            }
            return value
        }
        uuid = try value("BOGO_UUID")
        nickname = try value("BOGO_NICK")
        code = try value("BOGO_CODE")
    }
}

public struct WorkerOptions: Sendable {
    public var seconds: Double?
    public var duty = 1.0
    public var chunkSize = MetalScanner.defaultCount
    /// Stop once more reports than this have been rejected within one lease.
    /// A network or server hiccup can cost a report now and then; the next one
    /// covers the same shuffles, so only repeated rejections mean trouble.
    public var maxRejected = 10
    /// Host of the server, with an http(s) scheme.
    public var server = URL(string: "https://bogo.swapjs.dev")!
    public init() {}
}

/// Connects to the server, scans leases and reports about once a second.
///
/// Socket callbacks only update the state behind `lock`; the calling thread
/// does the scanning and picks up new leases from there.
public final class Worker {
    /// The server build whose protocol this client was written against.
    static let expectedVersion = 1_780_587_689_532
    static let reportInterval = 1.0
    /// The official client never reports sooner than this after a new lease.
    static let minimumLeaseAge = 0.9
    static let maxReconnects = 10

    private struct Lease {
        let id: Int
        let seed: String
        let count: UInt64
        let assignedAt: Double
    }

    private struct State {
        var socket: URLSessionWebSocketTask?
        var lease: Lease?
        var leases = 0
        var connected = false
        var disconnectedReason: String?
        var stopReason: String?
        var welcomed = false
        var reports = 0
        var accepted = 0
        var rejected = 0
        var rejectedInLease = 0
        var reportedShuffles: UInt64 = 0
        var creditedShuffles: UInt64 = 0
        var bestCounts: [Int: Int] = [:]
        var failedConnections = 0
    }

    private let scanner: MetalScanner
    private let credentials: Credentials
    private let options: WorkerOptions
    private let session = URLSession(configuration: .ephemeral)
    private let lock = NSCondition()
    private var state = State()
    private var scanned: UInt64 = 0
    /// Time and total at the previous status line. Only used on the timer queue.
    private var lastStatus = (time: 0.0, scanned: UInt64(0))

    public init(scanner: MetalScanner, credentials: Credentials, options: WorkerOptions) {
        self.scanner = scanner
        self.credentials = credentials
        self.options = options
    }

    private func locked<T>(_ body: (inout State) throws -> T) rethrows -> T {
        lock.lock()
        defer {
            lock.broadcast()
            lock.unlock()
        }
        return try body(&state)
    }

    public func stop(_ reason: String) {
        locked { if $0.stopReason == nil { $0.stopReason = reason } }
    }

    /// Runs until stopped. Returns false if any report was rejected or the server refused us.
    public func run() throws -> Bool {
        let activity = ProcessInfo.processInfo.beginActivity(
            options: .userInitiatedAllowingIdleSystemSleep, reason: "Scanning shuffles")
        defer { ProcessInfo.processInfo.endActivity(activity) }

        guard let version = fetchVersion() else { throw ScannerError("could not fetch the server version") }
        guard version == Self.expectedVersion else {
            throw ScannerError("server version is \(version), expected \(Self.expectedVersion)")
        }

        let start = monotonicSeconds()
        let timers = DispatchQueue(label: "bogo4metal.timers")
        lastStatus = (start, 0)
        let status = every(10, on: timers) { [self] in
            let (now, total) = (monotonicSeconds(), locked { _ in scanned })
            let recent = Double(total - lastStatus.scanned) / (now - lastStatus.time)
            lastStatus = (now, total)
            printStatus(since: start, recentRate: recent)
        }
        let ping = every(20, on: timers) { [self] in locked { $0.socket }?.sendPing { _ in } }
        let poll = every(30, on: timers) { [self] in
            // A failed request is ignored; only a changed version is a reason to stop.
            if let version = fetchVersion(), version != Self.expectedVersion {
                stop("server version changed to \(version)")
            }
        }
        var deadline: DispatchSourceTimer?
        if let seconds = options.seconds {
            deadline = every(seconds, on: timers) { [self] in stop("time limit reached") }
        }
        defer { [status, ping, poll, deadline].forEach { $0?.cancel() } }

        connect()
        while let lease = try nextLease() {
            let tracker = LeaseTracker(
                seed: UInt64(lease.seed)!, count: lease.count, chunkSize: options.chunkSize,
                interval: Self.reportInterval, now: monotonicSeconds())
            try runLease(
                scanner, tracker, duty: options.duty,
                shouldContinue: { isCurrent(lease) },
                onChunk: { chunk in locked { _ in scanned += chunk.count } },
                onReport: { try send($0, for: lease) })
            locked { if $0.lease?.id == lease.id { $0.lease = nil } }
        }

        settle()
        printStatus(since: start)
        return locked { $0.rejected == 0 && $0.accepted > 0 }
    }

    // MARK: Leases and reports

    private func isCurrent(_ lease: Lease) -> Bool {
        locked { $0.stopReason == nil && $0.connected && $0.lease?.id == lease.id }
    }

    /// Blocks until there is a lease to work on, reconnecting as needed. Nil means stop.
    private func nextLease() throws -> Lease? {
        var waitingSince = monotonicSeconds()
        while true {
            lock.lock()
            if state.stopReason == nil, state.disconnectedReason == nil, state.lease == nil {
                _ = lock.wait(until: Date(timeIntervalSinceNow: 1))
            }
            let (stop, dropped, lease) = (state.stopReason, state.disconnectedReason, state.lease)
            lock.unlock()

            if let stop {
                log("stopping: \(stop)")
                return nil
            }
            if let dropped {
                let attempt = locked { state -> Int in
                    state.failedConnections += 1
                    return state.failedConnections
                }
                guard attempt <= Self.maxReconnects else { throw ScannerError("gave up reconnecting: \(dropped)") }
                let delay = min(30, 1.5 * pow(2, Double(attempt - 1)))
                log("disconnected (\(dropped)), reconnecting in \(delay)s")
                let until = monotonicSeconds() + delay
                while monotonicSeconds() < until, locked({ $0.stopReason == nil }) { Thread.sleep(forTimeInterval: 0.1) }
                if locked({ $0.stopReason == nil }) { connect() }
                waitingSince = monotonicSeconds()
            } else if let lease {
                return lease
            } else if monotonicSeconds() - waitingSince > 30 {
                let socket = locked { $0.socket }
                disconnected(socket, "no lease for 30 seconds")
            }
        }
    }

    private func send(_ report: Report, for lease: Lease) throws {
        let deck = try report.verifiedPermutation(seed: UInt64(lease.seed)!)
        // Only a tiny lease can finish this early.
        let age = monotonicSeconds() - lease.assignedAt
        if age < Self.minimumLeaseAge { Thread.sleep(forTimeInterval: Self.minimumLeaseAge - age) }

        let message = ResultMessage(
            seed: lease.seed, total_done: report.totalDone, best_correct: report.best.score,
            best_arr: deck.map(Int.init), best_index: report.best.index)
        // Checking the lease and sending under one lock keeps a best from being
        // sent after its seed has been replaced.
        try locked { state in
            guard state.connected, state.lease?.id == lease.id, let socket = state.socket else { return }
            try post(message, on: socket)
            state.reports += 1
            state.reportedShuffles += report.totalDone - report.previousDone
            state.bestCounts[report.best.score, default: 0] += 1
        }
    }

    /// Gives the last reports a moment to be answered, then says goodbye.
    private func settle() {
        let until = monotonicSeconds() + 3
        while monotonicSeconds() < until,
              locked({ $0.connected && $0.accepted + $0.rejected < $0.reports }) {
            Thread.sleep(forTimeInterval: 0.05)
        }
        let socket = locked { state -> URLSessionWebSocketTask? in
            defer {
                state.connected = false
                state.socket = nil
            }
            return state.socket
        }
        guard let socket else { return }
        let sent = DispatchSemaphore(value: 0)
        socket.send(.string(#"{"type":"stop"}"#)) { _ in sent.signal() }
        _ = sent.wait(timeout: .now() + 1)
        socket.cancel(with: .normalClosure, reason: nil)
    }

    // MARK: Socket

    private func connect() {
        var address = URLComponents(url: options.server.appending(path: "ws"), resolvingAgainstBaseURL: false)!
        address.scheme = options.server.scheme == "http" ? "ws" : "wss"
        let socket = session.webSocketTask(with: address.url!)
        locked {
            $0.socket = socket
            $0.lease = nil
            $0.disconnectedReason = nil
            $0.connected = true
            $0.welcomed = false
        }
        socket.resume()
        receive(on: socket)
        do {
            try post(Hello(uuid: credentials.uuid, nickname: credentials.nickname, code: credentials.code), on: socket)
        } catch {
            disconnected(socket, "could not encode hello")
        }
    }

    private func post(_ message: some Encodable, on socket: URLSessionWebSocketTask) throws {
        let text = String(decoding: try JSONEncoder().encode(message), as: UTF8.self)
        socket.send(.string(text)) { [weak self] error in
            if let error { self?.disconnected(socket, error.localizedDescription) }
        }
    }

    private func receive(on socket: URLSessionWebSocketTask) {
        socket.receive { [weak self] result in
            guard let self else { return }
            switch result {
            case .failure(let error):
                disconnected(socket, error.localizedDescription)
            case .success(let message):
                let data: Data
                switch message {
                case .string(let text): data = Data(text.utf8)
                case .data(let bytes): data = bytes
                @unknown default: data = Data()
                }
                do {
                    handle(try ServerMessage.decode(data), from: socket)
                } catch {
                    // The payload is not printed: a welcome can contain the account code.
                    log("ignoring an unreadable server message (\(data.count) bytes)")
                }
                receive(on: socket)
            }
        }
    }

    private func handle(_ message: ServerMessage, from socket: URLSessionWebSocketTask) {
        locked { state in
            guard state.socket === socket else { return }
            switch message {
            case .welcome(let lifetime):
                state.welcomed = true
                log("signed in, lifetime \(Self.short(Double(lifetime)))")
            case .job(let seed, let count):
                state.leases += 1
                state.failedConnections = 0
                state.rejectedInLease = 0
                state.lease = Lease(id: state.leases, seed: seed, count: count, assignedAt: monotonicSeconds())
                log("lease \(state.leases): \(Self.short(Double(count))) shuffles")
            case .credited(let credit):
                state.accepted += 1
                state.creditedShuffles += credit
            case .rejected(let reason):
                log("REJECTED: \(reason)")
                if !state.welcomed {
                    state.stopReason = "sign-in was rejected"
                } else {
                    state.rejected += 1
                    state.rejectedInLease += 1
                    if state.rejectedInLease > options.maxRejected {
                        state.stopReason = "too many rejected reports in one lease"
                    }
                }
            case .fatal(let reason):
                state.stopReason = reason
            case .other:
                break
            }
        }
    }

    private func disconnected(_ socket: URLSessionWebSocketTask?, _ reason: String) {
        let wasCurrent = locked { state -> Bool in
            guard let socket, state.socket === socket else { return false }
            state.socket = nil
            state.connected = false
            state.lease = nil
            state.disconnectedReason = reason
            return true
        }
        if wasCurrent { socket?.cancel() }
    }

    private func fetchVersion() -> Int? {
        struct Version: Decodable { let version: Int }
        var request = URLRequest(url: options.server.appending(path: "api/version"), timeoutInterval: 10)
        request.cachePolicy = .reloadIgnoringLocalCacheData
        let done = DispatchSemaphore(value: 0)
        var version: Int?
        session.dataTask(with: request) { data, _, _ in
            version = data.flatMap { try? JSONDecoder().decode(Version.self, from: $0) }?.version
            done.signal()
        }.resume()
        done.wait()
        return version
    }

    // MARK: Status

    private func every(_ seconds: Double, on queue: DispatchQueue, _ body: @escaping () -> Void) -> DispatchSourceTimer {
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + seconds, repeating: seconds)
        timer.setEventHandler(handler: body)
        timer.resume()
        return timer
    }

    /// The average hides changes on long runs, so the rate since the previous line comes first.
    private func printStatus(since start: Double, recentRate: Double? = nil) {
        let (state, scanned) = locked { ($0, self.scanned) }
        let elapsed = monotonicSeconds() - start
        let bests = state.bestCounts.sorted { $0.key < $1.key }.map { "\($0.key)x\($0.value)" }.joined(separator: " ")
        log(String(
            format: "%.0fs  %@avg %@/s  reports %d  accepted %d  rejected %d  credited %@ of %@  bests %@",
            elapsed, recentRate.map { "now \(Self.short($0))/s  " } ?? "",
            Self.short(Double(scanned) / elapsed), state.reports, state.accepted, state.rejected,
            Self.short(Double(state.creditedShuffles)), Self.short(Double(state.reportedShuffles)),
            bests.isEmpty ? "-" : bests))
    }

    static func short(_ value: Double) -> String {
        for (scale, suffix) in [(1e12, "T"), (1e9, "B"), (1e6, "M")] where value >= scale {
            return String(format: "%.2f%@", value / scale, suffix)
        }
        return String(format: "%.0f", value)
    }
}

/// Prints a line that starts with the local date and time.
private func log(_ line: String) {
    print("\(Date.now.formatted(logTime))  \(line)")
}

private let logTime = Date.VerbatimFormatStyle(
    format: "\(year: .defaultDigits)-\(month: .twoDigits)-\(day: .twoDigits) \(hour: .twoDigits(clock: .twentyFourHour, hourCycle: .zeroBased)):\(minute: .twoDigits):\(second: .twoDigits)",
    timeZone: .autoupdatingCurrent, calendar: Calendar(identifier: .gregorian))
