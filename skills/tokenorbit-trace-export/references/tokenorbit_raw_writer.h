#pragma once
// tokenorbit-raw-v1, C++17. One writer per request, on a single producer thread.
// Supply an existing empty directory. All buffers must be contiguous and host-visible.
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

namespace tokenorbit {

enum class DType { f32, f16, bf16, int8, uint8, int16, uint16 };

inline std::string quote(const std::string& utf8) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string s = "\"";
    for (unsigned char c : utf8) {
        if (c == '\\' || c == '"') s += '\\';
        if (c < 0x20) {
            s += "\\u00";
            s += hex[c >> 4];
            s += hex[c & 15];
        } else {
            s += static_cast<char>(c);
        }
    }
    return s + '"';
}

inline std::string manifest(const std::string& name, std::size_t hidden,
                            std::size_t layers, std::size_t vocab,
                            const std::string& prompt = "",
                            const std::string& device_json = "{}") {
    const std::uint16_t one = 1;
    const bool little = *reinterpret_cast<const unsigned char*>(&one) == 1;
    return "{\"raw_schema_version\":\"1.0.0\",\"model\":{\"name\":" + quote(name)
        + ",\"hidden_size\":" + std::to_string(hidden)
        + ",\"num_layers\":" + std::to_string(layers)
        + ",\"vocab_size\":" + std::to_string(vocab)
        + "},\"default_dtype\":\"f32\",\"endianness\":\"" + (little ? "little" : "big")
        + "\",\"prompt\":" + quote(prompt) + ",\"device_info\":" + device_json + "}";
}

struct Layer {
    std::string after_attn, after_ffn;  // JSON references returned by put()
    std::string extra = "";            // Optional additional JSON members, no leading comma
};

class Writer {
    std::FILE* bin_ = nullptr;
    std::FILE* lines_ = nullptr;
    std::uint64_t offset_ = 0;
    std::uint64_t step_ = 0;
    bool good_ = false;

    static bool write(std::FILE* f, const std::string& text) {
        return std::fwrite(text.data(), 1, text.size(), f) == text.size();
    }

    static std::string number(double x) {
        char buf[64];
        const int n = std::snprintf(buf, sizeof(buf), "%.17g", x);
        if (n <= 0 || n >= static_cast<int>(sizeof(buf))) return {};
        for (int i = 0; i < n; ++i) {
            char& c = buf[i];
            if (c == ',') c = '.';  // Decimal-comma locales
            if ((c < '0' || c > '9') && c != '.' && c != '-' && c != '+' && c != 'e')
                return {};          // Includes NaN and Inf
        }
        return buf;
    }

public:
    Writer(const std::string& dir, const std::string& manifest_json) {
        if (dir.empty()) return;
        auto* file = std::fopen((dir + "/manifest.json").c_str(), "wbx");
        if (!file) return;
        const bool written = write(file, manifest_json);
        if (std::fclose(file) != 0 || !written) return;
        bin_ = std::fopen((dir + "/tensors.bin").c_str(), "wbx");
        if (bin_) lines_ = std::fopen((dir + "/steps.jsonl").c_str(), "wbx");
        good_ = bin_ && lines_;
    }
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;
    ~Writer() {
        if (lines_) std::fclose(lines_);
        if (bin_) std::fclose(bin_);
    }

    bool good() const { return good_; }

    // elements includes tail padding. Pass raw fp16/bf16 bits and native integers.
    // Persist only references in memory. The source buffer may be reused on return.
    std::string put(const void* data, DType dtype, std::size_t elements,
                    double scale = 0, double zero_point = 0) {
        static constexpr const char* names[] = {
            "f32", "f16", "bf16", "int8", "uint8", "int16", "uint16"
        };
        static constexpr unsigned sizes[] = {4, 2, 2, 1, 1, 2, 2};
        const unsigned i = static_cast<unsigned>(dtype);
        if (!good_ || !data || !elements || i >= 7 ||
            elements > (UINT64_MAX - offset_) / sizes[i]) {
            good_ = false;
            return {};
        }
        std::string quant;
        if (i >= 3) {
            const auto s = number(scale), z = number(zero_point);
            if (!(scale > 0) || s.empty() || z.empty()) {
                good_ = false;
                return {};
            }
            quant = ",\"quant\":{\"scale\":" + s + ",\"zero_point\":" + z + "}";
        }
        if (std::fwrite(data, sizes[i], elements, bin_) != elements) {
            good_ = false;
            return {};
        }
        const auto bytes = static_cast<std::uint64_t>(elements) * sizes[i];
        const auto start = offset_;
        offset_ += bytes;
        return "{\"offset\":" + std::to_string(start) + ",\"nbytes\":" + std::to_string(bytes)
            + ",\"dtype\":\"" + names[i] + "\",\"padded_dim\":" + std::to_string(elements)
            + quant + "}";
    }

    // For delta-only or custom captures, pass one complete compact JSON object.
    // The newline is the commit marker. Never advertise bytes before flushing them.
    bool commit(const std::string& row) {
        good_ = good_ && !row.empty() && row.find_first_of("\r\n") == std::string::npos
            && std::fflush(bin_) == 0 && write(lines_, row)
            && std::fputc('\n', lines_) != EOF && std::fflush(lines_) == 0;
        if (good_) ++step_;
        return good_;
    }

    bool step(std::uint64_t token_id, const std::string& h0, const std::vector<Layer>& layers,
              const char* token = nullptr, const std::string& extra = "") {
        std::string row = "{\"step_index\":" + std::to_string(step_)
            + ",\"token_id\":" + std::to_string(token_id)
            + ",\"token\":" + (token ? quote(token) : "null") + ",\"h_0\":" + h0
            + ",\"layers\":[";
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const auto& l = layers[i];
            if (i) row += ',';
            row += "{\"layer_idx\":" + std::to_string(i) + ",\"h_after_attn\":" + l.after_attn
                + ",\"h_after_ffn\":" + l.after_ffn;
            if (!l.extra.empty()) row += "," + l.extra;
            row += '}';
        }
        row += ']';
        if (!extra.empty()) row += "," + extra;
        return commit(row + "}");
    }
};

}  // namespace tokenorbit
