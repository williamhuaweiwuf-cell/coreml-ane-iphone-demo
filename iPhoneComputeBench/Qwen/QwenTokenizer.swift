import Foundation

/// App 内置端侧大模型规格（支持在界面一键切换对比）
enum LocalLLMModel: String, CaseIterable, Identifiable, Sendable {
    case minicpm4 = "面壁 MiniCPM4-0.5B"
    case qwen3 = "千问 Qwen3-0.6B"

    var id: String { rawValue }

    var shortName: String {
        switch self {
        case .minicpm4: return "MiniCPM4-0.5B"
        case .qwen3: return "Qwen3-0.6B"
        }
    }

    var part1Name: String {
        switch self {
        case .minicpm4: return "MiniCPM4_Part1"
        case .qwen3: return "Qwen3_Part1"
        }
    }

    var part2Name: String {
        switch self {
        case .minicpm4: return "MiniCPM4_Part2"
        case .qwen3: return "Qwen3_Part2"
        }
    }

    var tokenizerResource: String {
        switch self {
        case .minicpm4: return "minicpm4_tokenizer"
        case .qwen3: return "qwen3_tokenizer"
        }
    }

    var isMetaspaceBPE: Bool {
        switch self {
        case .minicpm4: return true
        case .qwen3: return false
        }
    }

    var badgeText: String {
        switch self {
        case .minicpm4: return "24层 · 7.3万词 · INT8 ANE"
        case .qwen3: return "28层 · 15万词 · INT8 ANE"
        }
    }

    func formatPrompt(_ userMessage: String) -> String {
        switch self {
        case .minicpm4:
            return "<|im_start|>user\n\(userMessage)<|im_end|>\n<|im_start|>assistant\n"
        case .qwen3:
            return "<|im_start|>user\n\(userMessage)<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        }
    }
}

/// 零外部依赖的纯 Swift BPE 分词器，同时兼容 Qwen3 (Byte-Level BPE) 与 MiniCPM4 (SentencePiece Metaspace BPE)
final class QwenTokenizer: @unchecked Sendable {
    enum TokenizerError: LocalizedError {
        case fileNotFound(String)
        case invalidFormat

        var errorDescription: String? {
            switch self {
            case .fileNotFound(let name): return "未在 Bundle 中找到 \(name).json"
            case .invalidFormat: return "tokenizer.json 格式解析失败"
            }
        }
    }

    private let isMetaspace: Bool
    private let vocab: [String: Int32]
    private let idToToken: [Int32: String]
    private let bpeRanks: [String: Int]
    private let specialTokens: [String: Int32]
    private let sortedSpecialKeys: [String]
    private let byteEncoder: [UInt8: Character]
    private let byteDecoder: [Character: UInt8]

    let eosTokenIds: Set<Int32>

    init(resourceName: String = "qwen3_tokenizer", isMetaspace: Bool = false) throws {
        guard let url = Bundle.main.url(forResource: resourceName, withExtension: "json") else {
            throw TokenizerError.fileNotFound(resourceName)
        }
        let data = try Data(contentsOf: url)
        guard
            let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
            let model = root["model"] as? [String: Any],
            let rawVocab = model["vocab"] as? [String: Int]
        else {
            throw TokenizerError.invalidFormat
        }

        var v: [String: Int32] = [:]
        var rev: [Int32: String] = [:]
        v.reserveCapacity(rawVocab.count)
        rev.reserveCapacity(rawVocab.count)
        for (k, id) in rawVocab {
            let i32 = Int32(id)
            v[k] = i32
            rev[i32] = k
        }

        var specials: [String: Int32] = [:]
        if let added = root["added_tokens"] as? [[String: Any]] {
            for item in added {
                if let content = item["content"] as? String, let id = item["id"] as? Int {
                    let i32 = Int32(id)
                    specials[content] = i32
                    v[content] = i32
                    rev[i32] = content
                }
            }
        }

        var ranks: [String: Int] = [:]
        if let merges = model["merges"] as? [String] {
            ranks.reserveCapacity(merges.count)
            for (idx, line) in merges.enumerated() {
                ranks[line] = idx
            }
        } else if let merges = model["merges"] as? [[String]] {
            ranks.reserveCapacity(merges.count)
            for (idx, pair) in merges.enumerated() where pair.count == 2 {
                ranks["\(pair[0]) \(pair[1])"] = idx
            }
        }

        let (enc, dec) = Self.buildByteMaps()

        self.isMetaspace = isMetaspace
        self.vocab = v
        self.idToToken = rev
        self.bpeRanks = ranks
        self.specialTokens = specials
        self.sortedSpecialKeys = specials.keys.sorted { $0.count > $1.count }
        self.byteEncoder = enc
        self.byteDecoder = dec

        var eos: Set<Int32> = []
        for key in ["<|im_end|>", "<|endoftext|>", "</s>"] {
            if let id = specials[key] ?? v[key] {
                eos.insert(id)
            }
        }
        self.eosTokenIds = eos
    }

    func encode(_ text: String) -> [Int32] {
        var result: [Int32] = []
        var cursor = text.startIndex

        while cursor < text.endIndex {
            var matchedSpecial: (String, Int32)?
            for key in sortedSpecialKeys {
                if text[cursor...].hasPrefix(key), let id = specialTokens[key] {
                    matchedSpecial = (key, id)
                    break
                }
            }
            if let (key, id) = matchedSpecial {
                result.append(id)
                cursor = text.index(cursor, offsetBy: key.count)
                continue
            }

            var nextSpecialIdx = text.endIndex
            for key in sortedSpecialKeys {
                if let range = text.range(of: key, range: cursor..<text.endIndex), range.lowerBound < nextSpecialIdx {
                    nextSpecialIdx = range.lowerBound
                }
            }

            let segment = String(text[cursor..<nextSpecialIdx])
            if isMetaspace {
                result.append(contentsOf: encodeMetaspaceSegment(segment))
            } else {
                result.append(contentsOf: encodeByteLevelSegment(segment))
            }
            cursor = nextSpecialIdx
        }
        return result
    }

    func decode(_ ids: [Int32], skipSpecialTokens: Bool = true) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(ids.count * 3)

        for id in ids {
            if skipSpecialTokens, specialTokens.values.contains(id) { continue }
            guard let tok = idToToken[id] else { continue }

            if isMetaspace {
                // 处理 SentencePiece ByteFallback (<0xE4> 形式)
                if tok.count == 6, tok.hasPrefix("<0x"), tok.hasSuffix(">") {
                    let hex = tok.dropFirst(3).dropLast(1)
                    if let b = UInt8(hex, radix: 16) {
                        bytes.append(b)
                        continue
                    }
                }
                let replaced = tok.replacingOccurrences(of: "▁", with: " ")
                bytes.append(contentsOf: replaced.utf8)
            } else {
                if specialTokens[tok] != nil {
                    bytes.append(contentsOf: tok.utf8)
                } else {
                    for ch in tok {
                        if let b = byteDecoder[ch] {
                            bytes.append(b)
                        }
                    }
                }
            }
        }
        var out = String(decoding: bytes, as: UTF8.self)
        if isMetaspace, out.hasPrefix(" ") {
            out.removeFirst()
        }
        return out
    }

    // MARK: - SentencePiece Metaspace BPE (MiniCPM4)

    private func encodeMetaspaceSegment(_ segment: String) -> [Int32] {
        guard !segment.isEmpty else { return [] }
        // 按换行切分以保留精确的 \n token
        let normalized = segment.replacingOccurrences(of: " ", with: "▁")
        var out: [Int32] = []
        for token in bpe(normalized) {
            if let id = vocab[token] {
                out.append(id)
            } else {
                // ByteFallback: 逐字节转 <0xXX>
                for b in token.utf8 {
                    let hexKey = String(format: "<0x%02X>", b)
                    if let bid = vocab[hexKey] {
                        out.append(bid)
                    }
                }
            }
        }
        return out
    }

    // MARK: - GPT-2 / Qwen3 Byte-Level BPE

    private func encodeByteLevelSegment(_ segment: String) -> [Int32] {
        let chunks = preTokenize(segment)
        var out: [Int32] = []
        for chunk in chunks {
            let encodedChars = chunk.utf8.compactMap { byteEncoder[$0] }
            let word = String(encodedChars)
            for token in bpe(word) {
                if let id = vocab[token] {
                    out.append(id)
                }
            }
        }
        return out
    }

    private func preTokenize(_ text: String) -> [String] {
        let pattern = #"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"#
        guard let regex = try? NSRegularExpression(pattern: pattern) else {
            return [text]
        }
        let ns = text as NSString
        let matches = regex.matches(in: text, range: NSRange(location: 0, length: ns.length))
        return matches.map { ns.substring(with: $0.range) }
    }

    private func bpe(_ token: String) -> [String] {
        var word = token.map { String($0) }
        if word.count <= 1 { return word }

        while true {
            var bestRank = Int.max
            var bestPairIndex = -1
            for i in 0..<(word.count - 1) {
                let pair = "\(word[i]) \(word[i + 1])"
                if let rank = bpeRanks[pair], rank < bestRank {
                    bestRank = rank
                    bestPairIndex = i
                }
            }
            if bestPairIndex == -1 { break }

            let first = word[bestPairIndex]
            let second = word[bestPairIndex + 1]
            var newWord: [String] = []
            var i = 0
            while i < word.count {
                if i < word.count - 1, word[i] == first, word[i + 1] == second {
                    newWord.append(first + second)
                    i += 2
                } else {
                    newWord.append(word[i])
                    i += 1
                }
            }
            word = newWord
            if word.count == 1 { break }
        }
        return word
    }

    private static func buildByteMaps() -> ([UInt8: Character], [Character: UInt8]) {
        var bs: [Int] = []
        bs.append(contentsOf: 33...126)
        bs.append(contentsOf: 161...172)
        bs.append(contentsOf: 174...255)
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
        var enc: [UInt8: Character] = [:]
        var dec: [Character: UInt8] = [:]
        for (b, c) in zip(bs, cs) {
            if let scalar = UnicodeScalar(c) {
                let ch = Character(scalar)
                enc[UInt8(b)] = ch
                dec[ch] = UInt8(b)
            }
        }
        return (enc, dec)
    }
}
