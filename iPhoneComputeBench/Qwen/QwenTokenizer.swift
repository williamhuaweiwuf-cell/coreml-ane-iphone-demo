import Foundation

/// 零外部依赖的纯 Swift Qwen3 Byte-Level BPE 分词器（解析 HuggingFace tokenizer.json）
final class QwenTokenizer: @unchecked Sendable {
    enum TokenizerError: LocalizedError {
        case fileNotFound
        case invalidFormat

        var errorDescription: String? {
            switch self {
            case .fileNotFound: return "未在 Bundle 中找到 qwen3_tokenizer.json"
            case .invalidFormat: return "qwen3_tokenizer.json 格式解析失败"
            }
        }
    }

    private let vocab: [String: Int32]
    private let idToToken: [Int32: String]
    private let bpeRanks: [String: Int]
    private let specialTokens: [String: Int32]
    private let sortedSpecialKeys: [String]
    private let byteEncoder: [UInt8: Character]
    private let byteDecoder: [Character: UInt8]

    let imStartId: Int32
    let imEndId: Int32
    let eosTokenIds: Set<Int32>

    init(resourceName: String = "qwen3_tokenizer") throws {
        guard let url = Bundle.main.url(forResource: resourceName, withExtension: "json") else {
            throw TokenizerError.fileNotFound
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

        self.vocab = v
        self.idToToken = rev
        self.bpeRanks = ranks
        self.specialTokens = specials
        self.sortedSpecialKeys = specials.keys.sorted { $0.count > $1.count }
        self.byteEncoder = enc
        self.byteDecoder = dec

        self.imStartId = specials["<|im_start|>"] ?? 151644
        self.imEndId = specials["<|im_end|>"] ?? 151645
        let endo = specials["<|endoftext|>"] ?? 151643
        self.eosTokenIds = [self.imEndId, endo]
    }

    /// 构造 Qwen3 ChatML 提示词（默认关闭冗长思考过程，直接简洁回答）
    func buildChatPrompt(userMessage: String, enableThinking: Bool = false) -> String {
        if enableThinking {
            return "<|im_start|>system\n你是简洁专业的端侧 AI 助手，请用中文简短回答。<|im_end|>\n<|im_start|>user\n\(userMessage)<|im_end|>\n<|im_start|>assistant\n"
        } else {
            return "<|im_start|>system\n你是简洁专业的端侧 AI 助手，请用中文简短回答。<|im_end|>\n<|im_start|>user\n\(userMessage)<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        }
    }

    /// 编码文本为 Token ID 序列（识别特殊 token + Byte-Level BPE）
    func encode(_ text: String) -> [Int32] {
        var result: [Int32] = []
        var cursor = text.startIndex

        while cursor < text.endIndex {
            // 优先匹配特殊 token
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

            // 找到下一个特殊 token 之前的普通文本片段
            var nextSpecialIdx = text.endIndex
            for key in sortedSpecialKeys {
                if let range = text.range(of: key, range: cursor..<text.endIndex), range.lowerBound < nextSpecialIdx {
                    nextSpecialIdx = range.lowerBound
                }
            }

            let segment = String(text[cursor..<nextSpecialIdx])
            result.append(contentsOf: encodePlainSegment(segment))
            cursor = nextSpecialIdx
        }
        return result
    }

    /// 解码 Token ID 序列为 UTF-8 字符串（正确处理跨 token 的多字节中文 UTF-8）
    func decode(_ ids: [Int32], skipSpecialTokens: Bool = true) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(ids.count * 3)
        for id in ids {
            if skipSpecialTokens, specialTokens.values.contains(id) { continue }
            guard let tok = idToToken[id] else { continue }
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
        return String(decoding: bytes, as: UTF8.self)
    }

    // MARK: - Byte-Level BPE 内部实现

    private func encodePlainSegment(_ segment: String) -> [Int32] {
        // 按轻量空白/标点/中文字块切分，降低 BPE 合并长度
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
        // 兼容英文单词、数字、换行与中文片段的轻量预切分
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

    /// GPT-2 / Qwen 标准 256 字节 <-> Unicode 映射表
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
