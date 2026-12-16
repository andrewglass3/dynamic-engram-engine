#pragma once

#include <string>

namespace n100 {

// Compact Polish + Markdown + C++/Python/Bash warm-start seed dictionary for the
// Suffix Automaton (SAM-First / MTP extension). Tokenized once at startup (< 4 KiB RAM),
// never injected into the model's KV Cache or prompt context, and strictly verified by
// exact target logits (100% lossless).
inline const char *qwen4_sam_seed_corpus() {
    return
        "Oto krótkie podsumowanie najważniejszych informacji:\n"
        "Najważniejsze punkty:\n"
        "- Pierwszy krok polega na\n"
        "- Kolejnym krokiem jest\n"
        "- Warto zwrócić uwagę na\n"
        "Podsumowując, najlepsze rozwiązanie to\n"
        "W skrócie:\n"
        "Krok po kroku:\n"
        "Zalety i wady:\n"
        "Przykładowe rozwiązanie:\n"
        "Różnica między nimi polega na tym, że\n"
        "W zależności od tego, czego potrzebujesz,\n"
        "Jeśli chcesz, mogę przygotować szczegółowy przykład lub wyjaśnić to dokładniej.\n"
        "Daj znać, czy chcesz rozwinąć któryś z tych punktów.\n"
        "Suma wynosi\n"
        "Wynik to\n"
        "Odpowiedź:\n"
        "```cpp\n"
        "#include <algorithm>\n"
        "#include <cstdint>\n"
        "#include <iostream>\n"
        "#include <string>\n"
        "#include <vector>\n"
        "int main() {\n"
        "    std::vector<int> data;\n"
        "    for (std::size_t i = 0; i < data.size(); ++i) {\n"
        "        std::cout << data[i] << '\\n';\n"
        "    }\n"
        "    return 0;\n"
        "}\n"
        "```\n"
        "```python\n"
        "def main():\n"
        "    result = []\n"
        "    for item in items:\n"
        "        result.append(item)\n"
        "    return result\n"
        "if __name__ == \"__main__\":\n"
        "    main()\n"
        "```\n"
        "```bash\n"
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "```\n";
}

} // namespace n100
