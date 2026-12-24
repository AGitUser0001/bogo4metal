import BogoCore
import Foundation

setvbuf(stdout, nil, _IOLBF, 0)

let usage = """
usage: bogo4metal bench [--seconds N] [--floor N] [--duty 0-1] [--chunk-bits N]
                        [--screen-last N] [--run N] [--simd-groups N]
       bogo4metal run   [--seconds N] [--env-file PATH] [--duty 0-1] [--chunk-bits N]
                        [--max-rejected N] [--server URL]

bench  measures speed offline, using the same one-second report windows as a
       live run. With --floor it scans at one fixed floor instead.
run    connects to bogo.swapjs.dev. Needs BOGO_UUID, BOGO_NICK and BOGO_CODE
       in the environment or in a file (default: .env in the current folder).
"""

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

var arguments = Array(CommandLine.arguments.dropFirst())
guard let command = arguments.first, ["bench", "run"].contains(command) else { fail(usage) }
arguments.removeFirst()
let known = command == "bench"
    ? ["--seconds", "--floor", "--duty", "--chunk-bits", "--screen-last", "--run", "--simd-groups"]
    : ["--seconds", "--env-file", "--duty", "--chunk-bits", "--max-rejected", "--server"]
var flags: [String: String] = [:]
while !arguments.isEmpty {
    guard arguments.count >= 2, known.contains(arguments[0]) else { fail(usage) }
    flags[arguments[0]] = arguments[1]
    arguments.removeFirst(2)
}

func number(_ flag: String, _ range: ClosedRange<Double>) -> Double? {
    guard let text = flags[flag] else { return nil }
    guard let value = Double(text), range.contains(value) else { fail("\(flag) must be in \(range)") }
    return value
}
func integer(_ flag: String, _ range: ClosedRange<Int>) -> Int? {
    guard let text = flags[flag] else { return nil }
    guard let value = Int(text), range.contains(value) else { fail("\(flag) must be a whole number in \(range)") }
    return value
}

let seconds = number("--seconds", 0.1...1e9)
let duty = number("--duty", 0.05...1) ?? 1
let chunkSize = integer("--chunk-bits", 16...27).map { UInt64(1) << $0 } ?? MetalScanner.defaultCount

func bench() throws {
    var tuning = KernelTuning()
    if let value = integer("--screen-last", 1...23) { tuning.screenLast = value }
    if let value = integer("--run", 16...65536) {
        guard value % 2 == 0 else { fail("--run must be even") }
        tuning.run = value
    }
    if let value = integer("--simd-groups", 1...32) { tuning.simdGroups = value }
    let scanner = try MetalScanner(tuning: tuning)
    let limit = seconds ?? 10
    let seed = UInt64(99)
    // Warm up so that compilation and clock ramp-up are not measured.
    for i in 0..<20 { _ = try scanner.wait(scanner.submit(seed: seed, base: UInt64(i) << 27, count: 1 << 27, floor: 12)) }

    let start = monotonicSeconds()
    let gpuStart = scanner.gpuSeconds
    var total: UInt64 = 0
    var reports = 0
    if let floor = integer("--floor", 0...24) {
        var base: UInt64 = 0
        while monotonicSeconds() - start < limit {
            let tickets = (0..<2).map { scanner.submit(seed: seed, base: base + UInt64($0) * chunkSize, count: chunkSize, floor: floor) }
            for ticket in tickets { _ = try scanner.wait(ticket) }
            base += 2 * chunkSize
            total += 2 * chunkSize
        }
    } else {
        var mark = start, markTotal: UInt64 = 0
        let lease = LeaseTracker(seed: seed, count: 100_000_000_000_000, chunkSize: chunkSize, interval: 1, now: start)
        try runLease(scanner, lease, duty: duty, shouldContinue: { monotonicSeconds() - start < limit }, onChunk: { chunk in
            total += chunk.count
            let now = monotonicSeconds()
            if now - mark >= 10 {
                print(String(format: "%3.0fs  %.2f B/s", now - start, Double(total - markTotal) / (now - mark) / 1e9))
                (mark, markTotal) = (now, total)
            }
        }, onReport: { report in
            _ = try report.verifiedPermutation(seed: seed)
            reports += 1
        })
    }
    let elapsed = monotonicSeconds() - start
    print(String(format: "%@: %.2f B/s over %.1fs, GPU busy %.0f%%, %d verified reports",
                 scanner.deviceName, Double(total) / elapsed / 1e9, elapsed,
                 (scanner.gpuSeconds - gpuStart) / elapsed * 100, reports))
}

func run() throws -> Bool {
    var options = WorkerOptions()
    options.seconds = seconds
    options.duty = duty
    options.chunkSize = chunkSize
    if let value = integer("--max-rejected", 0...1000) { options.maxRejected = value }
    if let text = flags["--server"] {
        guard let url = URL(string: text), ["http", "https"].contains(url.scheme) else { fail("--server must be an http(s) URL") }
        options.server = url
    }
    let envFile = flags["--env-file"] ?? (FileManager.default.fileExists(atPath: ".env") ? ".env" : nil)
    let credentials = try Credentials(environment: ProcessInfo.processInfo.environment, envFile: envFile)
    let worker = Worker(scanner: try MetalScanner(), credentials: credentials, options: options)
    let signals = [SIGINT, SIGTERM].map { number in
        signal(number, SIG_IGN)
        let source = DispatchSource.makeSignalSource(signal: number, queue: .global())
        source.setEventHandler { worker.stop("interrupted") }
        source.resume()
        return source
    }
    defer { signals.forEach { $0.cancel() } }
    return try worker.run()
}

do {
    if command == "bench" {
        try bench()
    } else if try !run() {
        exit(2)
    }
} catch {
    fail("error: \(error)")
}
