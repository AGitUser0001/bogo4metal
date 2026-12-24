import Foundation

struct Hello: Encodable {
    let type = "hello"
    let v = 5
    let uuid: String
    let nickname: String
    let code: String
}

struct ResultMessage: Encodable {
    let type = "result"
    let seed: String
    let total_done: UInt64
    let best_correct: Int
    let best_arr: [Int]
    let best_index: UInt64
}

enum ServerMessage: Equatable {
    case welcome(lifetime: UInt64)
    case job(seed: String, count: UInt64)
    case credited(credit: UInt64)
    case rejected(reason: String)
    /// The server wants this client gone; reconnecting will not help.
    case fatal(String)
    case other

    private struct Raw: Decodable {
        let type: String
        let seed: String?
        let count: UInt64?
        let credit: UInt64?
        let lifetime_shuffles: UInt64?
        let reason: String?
        let message: String?
    }

    static func decode(_ data: Data) throws -> ServerMessage {
        let raw = try JSONDecoder().decode(Raw.self, from: data)
        switch raw.type {
        case "welcome": return .welcome(lifetime: raw.lifetime_shuffles ?? 0)
        case "job":
            guard let seed = raw.seed, let count = raw.count, UInt64(seed) != nil, count > 0 else {
                throw ScannerError("malformed job message")
            }
            return .job(seed: seed, count: count)
        case "credited": return .credited(credit: raw.credit ?? 0)
        case "rejected": return .rejected(reason: raw.reason ?? "no reason given")
        case "client_outdated": return .fatal("client outdated: \(raw.message ?? "no details")")
        case "banned": return .fatal("banned: \(raw.reason ?? "no reason given")")
        case "contributions_closed": return .fatal("contributions are closed")
        default: return .other
        }
    }
}
