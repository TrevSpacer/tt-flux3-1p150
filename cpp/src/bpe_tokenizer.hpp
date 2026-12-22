// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <pcre2.h>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>

namespace ttflux3 {

class BpeTokenizer {
public:
    BpeTokenizer() = default;
    ~BpeTokenizer() {
        if (re_) pcre2_code_free(re_);
        if (md_) pcre2_match_data_free(md_);
    }
    BpeTokenizer(const BpeTokenizer&) = delete;
    BpeTokenizer& operator=(const BpeTokenizer&) = delete;

    void load(const std::string& tokenizer_json_path) {
        std::ifstream f(tokenizer_json_path);
        if (!f) throw std::runtime_error("Cannot open tokenizer.json: " + tokenizer_json_path);
        nlohmann::json j = nlohmann::json::parse(f);

        init_byte_tables();

        // 1. Vocab
        const auto& vocab = j.at("model").at("vocab");
        int max_id = -1;
        for (auto it = vocab.begin(); it != vocab.end(); ++it) {
            int id = it.value().get<int>();
            tok2id_[it.key()] = id;
            if (id > max_id) max_id = id;
        }
        // Added tokens (special tokens like <|im_start|>, <|im_end|>, <|image_pad|>, etc.)
        if (j.contains("added_tokens")) {
            for (const auto& at : j.at("added_tokens")) {
                int id = at.at("id").get<int>();
                std::string content = at.at("content").get<std::string>();
                tok2id_[content] = id;
                added_tokens_.push_back({content, id});
                if (id > max_id) max_id = id;
            }
            // Longest-match-first for special tokens!
            std::sort(added_tokens_.begin(), added_tokens_.end(),
                      [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
        }
        id2tok_.assign(static_cast<size_t>(max_id + 1), "");
        for (const auto& kv : tok2id_) {
            if (kv.second >= 0 && static_cast<size_t>(kv.second) < id2tok_.size()) {
                id2tok_[kv.second] = kv.first;
            }
        }
        // Mark special token IDs so decode skips byte-level unmapping on them (or keeps text cleanly)
        for (const auto& at : added_tokens_) is_special_[at.second] = true;

        // 2. Merges (handle BOTH "a b" string format and ["a", "b"] array format!)
        const auto& merges = j.at("model").at("merges");
        merges_.reserve(merges.size() * 2);
        int rank = 0;
        for (const auto& m : merges) {
            std::string key;
            if (m.is_string()) {
                key = m.get<std::string>();
                auto sp = key.find(' ');
                if (sp != std::string::npos) key[sp] = '\0';
            } else if (m.is_array() && m.size() == 2) {
                key = m[0].get<std::string>();
                key.push_back('\0');
                key += m[1].get<std::string>();
            }
            merges_[std::move(key)] = rank++;
        }

        // 3. Extract PCRE2 regex from pre_tokenizer
        std::string pattern = R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
        if (j.contains("pre_tokenizer") && j["pre_tokenizer"].contains("pretokenizers")) {
            for (const auto& pt : j["pre_tokenizer"]["pretokenizers"]) {
                if (pt.value("type", "") == "Split" && pt.contains("pattern") && pt["pattern"].contains("Regex")) {
                    pattern = pt["pattern"]["Regex"].get<std::string>();
                    break;
                }
            }
        }
        int errcode = 0;
        PCRE2_SIZE erroff = 0;
        re_ = pcre2_compile(
            reinterpret_cast<PCRE2_SPTR>(pattern.c_str()),
            pattern.size(),
            PCRE2_UTF | PCRE2_UCP,
            &errcode, &erroff, nullptr);
        if (!re_) throw std::runtime_error("PCRE2 compile failed for tokenizer regex");
        pcre2_jit_compile(re_, PCRE2_JIT_COMPLETE);
        md_ = pcre2_match_data_create_from_pattern(re_, nullptr);
    }

    int token_id(const std::string& tok) const {
        auto it = tok2id_.find(tok);
        if (it == tok2id_.end()) throw std::runtime_error("Token not in vocab: " + tok);
        return it->second;
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> ids;
        size_t pos = 0;
        size_t n = text.size();
        while (pos < n) {
            // Find earliest special token match at or after pos
            size_t best_pos = n;
            size_t best_len = 0;
            int best_id = -1;
            for (const auto& at : added_tokens_) {
                size_t f = text.find(at.first, pos);
                if (f != std::string::npos && (f < best_pos || (f == best_pos && at.first.size() > best_len))) {
                    best_pos = f;
                    best_len = at.first.size();
                    best_id = at.second;
                }
            }
            if (best_pos > pos) {
                encode_plain_segment(text.data() + pos, best_pos - pos, ids);
            }
            if (best_id >= 0) {
                ids.push_back(best_id);
                pos = best_pos + best_len;
            } else {
                break;
            }
        }
        return ids;
    }

    std::string decode(const std::vector<int>& ids, bool skip_special = true) const {
        std::string out;
        for (int id : ids) {
            if (id < 0 || static_cast<size_t>(id) >= id2tok_.size()) continue;
            bool sp = is_special_.count(id) > 0;
            if (sp && skip_special) continue;
            const std::string& tok = id2tok_[id];
            if (sp) {
                out += tok;
                continue;
            }
            // Reverse GPT-2 ByteLevel unicode -> raw UTF-8 bytes
            size_t i = 0;
            while (i < tok.size()) {
                uint32_t cp = decode_utf8_cp(tok, i);
                auto it = unicode2byte_.find(cp);
                if (it != unicode2byte_.end()) out.push_back(static_cast<char>(it->second));
            }
        }
        return out;
    }

private:
    static std::string encode_utf8_cp(uint32_t cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    static uint32_t decode_utf8_cp(const std::string& s, size_t& i) {
        uint8_t c = static_cast<uint8_t>(s[i++]);
        if (c < 0x80) return c;
        if ((c & 0xE0) == 0xC0 && i < s.size()) {
            uint32_t cp = (c & 0x1F) << 6;
            cp |= (static_cast<uint8_t>(s[i++]) & 0x3F);
            return cp;
        }
        if ((c & 0xF0) == 0xE0 && i + 1 < s.size()) {
            uint32_t cp = (c & 0x0F) << 12;
            cp |= (static_cast<uint8_t>(s[i++]) & 0x3F) << 6;
            cp |= (static_cast<uint8_t>(s[i++]) & 0x3F);
            return cp;
        }
        return c;
    }

    void init_byte_tables() {
        bool direct[256] = {};
        for (int b = '!'; b <= '~'; ++b) direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
            byte2str_[b] = encode_utf8_cp(cp);
            unicode2byte_[cp] = static_cast<uint8_t>(b);
        }
    }

    void encode_plain_segment(const char* data, size_t len, std::vector<int>& out) const {
        PCRE2_SIZE offset = 0;
        while (offset < len) {
            int rc = pcre2_match(
                re_, reinterpret_cast<PCRE2_SPTR>(data), len, offset,
                0, md_, nullptr);
            if (rc < 0) break;
            PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md_);
            PCRE2_SIZE s = ov[0], e = ov[1];
            if (e <= s) { offset = s + 1; continue; }
            bpe_encode_piece(data + s, e - s, out);
            offset = e;
        }
    }

    void bpe_encode_piece(const char* data, size_t len, std::vector<int>& out) const {
        // Map each byte to its GPT-2 ByteLevel unicode token
        std::vector<std::string> word;
        word.reserve(len);
        for (size_t i = 0; i < len; ++i) {
            word.push_back(byte2str_[static_cast<uint8_t>(data[i])]);
        }
        if (word.size() > 1) {
            std::string key;
            while (word.size() > 1) {
                int best_rank = std::numeric_limits<int>::max();
                size_t best_idx = std::numeric_limits<size_t>::max();
                for (size_t i = 0; i + 1 < word.size(); ++i) {
                    key.clear();
                    key.append(word[i]);
                    key.push_back('\0');
                    key.append(word[i + 1]);
                    auto it = merges_.find(key);
                    if (it != merges_.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_idx = i;
                    }
                }
                if (best_idx == std::numeric_limits<size_t>::max()) break;
                std::string merged = word[best_idx] + word[best_idx + 1];
                std::string first = word[best_idx];
                std::string second = word[best_idx + 1];
                std::vector<std::string> next;
                next.reserve(word.size());
                size_t i = 0;
                while (i < word.size()) {
                    if (i + 1 < word.size() && word[i] == first && word[i + 1] == second) {
                        next.push_back(merged);
                        i += 2;
                    } else {
                        next.push_back(std::move(word[i]));
                        i += 1;
                    }
                }
                word.swap(next);
            }
        }
        for (const auto& w : word) {
            auto it = tok2id_.find(w);
            if (it != tok2id_.end()) out.push_back(it->second);
        }
    }

    std::string byte2str_[256];
    std::unordered_map<uint32_t, uint8_t> unicode2byte_;
    std::unordered_map<std::string, int> tok2id_;
    std::vector<std::string> id2tok_;
    std::unordered_map<std::string, int> merges_;
    std::vector<std::pair<std::string, int>> added_tokens_;
    std::unordered_map<int, bool> is_special_;
    pcre2_code* re_ = nullptr;
    pcre2_match_data* md_ = nullptr;
};

} // namespace ttflux3
