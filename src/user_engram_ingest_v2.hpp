#pragma once
// Stage 3: Structure-Aware Document Preprocessor (--ingest v2)
//   - Preserves PDF page boundaries (\f from `pdftotext -layout`) as explicit `[Str. N]` markers
//   - Compacts wide multi-column PDF table spacing (>= 3 spaces) into clean ` | ` columns
//   - Tracks active table headers and periodically repeats `[Str. N | Tabela: <hdr>]` across
//     long multi-page tables so every retrieved window keeps full column semantics!
//   - 100% backward compatible with existing UED1 `.engram_delta` files.

#include <cctype>
#include <string>
#include <vector>

namespace n100 {

inline bool is_likely_heading_line(const std::string &line) {
    if (line.size() < 4 || line.size() > 76) return false;
    if (line.find(" | ") != std::string::npos) return false;
    if (line[0] == '#') return true;
    int letters = 0, upper = 0;
    for (unsigned char c : line) {
        if (std::isalpha(c)) {
            ++letters;
            if (std::isupper(c)) ++upper;
        }
    }
    return (letters >= 4 && upper * 100 >= letters * 75);
}

inline bool is_likely_table_header(const std::string &line) {
    if (line.find(" | ") == std::string::npos) return false;
    int letters = 0, digits = 0;
    for (unsigned char c : line) {
        if (std::isalpha(c)) ++letters;
        else if (std::isdigit(c)) ++digits;
    }
    return (letters >= 6 && digits <= 2);
}

// Processes raw text (from `pdftotext -layout` with \f page breaks, or plain UTF-8/Markdown)
// into a structure-annotated stream with `[Str. N]` page tags, clean ` | ` table rows,
// and periodic table-header reinforcement on multi-page tables.
inline std::string structure_aware_preprocess_document(const std::string &raw, bool has_pages) {
    std::string out;
    out.reserve(raw.size() + raw.size() / 16 + 256);

    int page_num = 1;
    bool page_marker_emitted = false;
    std::string active_table_header;
    int table_rows_since_hdr = 0;
    int blank_lines = 0;

    auto emit_page_marker = [&]() {
        if (has_pages && !page_marker_emitted) {
            out += "[Str. " + std::to_string(page_num) + "]\n";
            page_marker_emitted = true;
        }
    };

    std::size_t i = 0;
    while (i < raw.size()) {
        if (raw[i] == '\f') {
            ++page_num;
            page_marker_emitted = false;
            blank_lines = 0;
            ++i;
            continue;
        }
        std::size_t nl = raw.find_first_of("\n\f", i);
        if (nl == std::string::npos) nl = raw.size();
        const bool hit_ff = (nl < raw.size() && raw[nl] == '\f');

        std::string line = raw.substr(i, nl - i);
        if (!line.empty() && line.back() == '\r') line.pop_back();

        // Trim leading/trailing spaces and compact >=3 internal spaces into " | "
        std::size_t a = 0;
        while (a < line.size() && (line[a] == ' ' || line[a] == '\t')) ++a;
        std::size_t b = line.size();
        while (b > a && (line[b - 1] == ' ' || line[b - 1] == '\t')) --b;

        if (a == b) {
            if (++blank_lines <= 1 && !out.empty()) out.push_back('\n');
            if (blank_lines >= 2) {
                active_table_header.clear();
                table_rows_since_hdr = 0;
            }
        } else {
            blank_lines = 0;
            std::string compact;
            compact.reserve(b - a);
            int sp_run = 0;
            for (std::size_t k = a; k < b; ++k) {
                if (line[k] == ' ' || line[k] == '\t') {
                    ++sp_run;
                } else {
                    if (sp_run >= 3) compact += " | ";
                    else if (sp_run > 0) compact.push_back(' ');
                    sp_run = 0;
                    compact.push_back(line[k]);
                }
            }

            emit_page_marker();

            const bool is_table_row = (compact.find(" | ") != std::string::npos);
            if (is_table_row) {
                if (active_table_header.empty() && is_likely_table_header(compact)) {
                    active_table_header = compact;
                    table_rows_since_hdr = 0;
                } else if (!active_table_header.empty()) {
                    ++table_rows_since_hdr;
                    if (table_rows_since_hdr >= 24) {
                        out += "[Tabela: " + active_table_header + "]\n";
                        table_rows_since_hdr = 0;
                    }
                }
            } else {
                if (is_likely_heading_line(compact)) {
                    active_table_header.clear();
                    table_rows_since_hdr = 0;
                }
            }

            out += compact;
            out.push_back('\n');
        }

        if (hit_ff) {
            ++page_num;
            page_marker_emitted = false;
            blank_lines = 0;
            i = nl + 1;
        } else {
            i = (nl < raw.size()) ? (nl + 1) : raw.size();
        }
    }
    return out;
}

} // namespace n100
