# Dynamic Engram Engine — Podsumowanie Projektu

## 1. Cel projektu
**Dynamic Engram Engine** to w pełni lokalny, działający w 100% offline silnik inferencji i bazy wiedzy dla dużego modelu językowego klasy 57B (`Qwen4-35B-A3B` z tablicą wiedzy `20.5B Engram`), uruchomiony na energooszczędnym mini-PC **Intel N100** (16 GB RAM, zintegrowana grafika Intel UHD, dysk NVMe, budżet mocy 6–10 W).

Projekt powstał jako odizolowane środowisko badawczo-rozwojowe, którego celem było połączenie:
- **pełnej prywatności i pracy offline** (zero chmury, zero zewnętrznych API, zero osobnych modeli embeddingów),
- **stałego, bezpiecznego zużycia pamięci RAM** (~6,7–7,3 GiB, znacznie poniżej limitu 16 GB),
- **błyskawicznego korzystania z własnych dokumentów i notatek** bez wielokrotnego, długiego wczytywania tych samych plików przy każdym pytaniu.

---

## 2. Kluczowe możliwości
- **Praca z wieloma formatami dokumentów (100% offline):**
  - Obsługa plików `.txt`, `.md`, `.pdf` (z zachowaniem układu stron i tabel oraz automatycznym fallbackiem OCR, jeśli w systemie dostępny jest `tesseract`), `.docx`, `.odt`, `.epub` oraz `.csv`.
  - Możliwość dodawania dokumentów w trakcie rozmowy komendą `/ingest <ścieżka>` lub przez wrzucenie pliku do folderu `~/engrams/inbox/` (automatyczne przetworzenie i archiwizacja).
- **Trwała pamięć użytkownika i notatki sesyjne:**
  - Ręczne zapamiętywanie ustaleń komendą `/remember <fakt>` z natychmiastową dostępnością w kolejnych pytaniach i po restarcie.
  - Automatyczne wyłapywanie i utrwalanie nowych, konkretnych faktów deklaratywnych w trakcie rozmowy (`auto_learned`), z pełną kontrolą użytkownika przez `/notes`, `/notes rm <nr>` i `/notes clear`.
- **Inteligentny wybór źródeł i wyszukiwanie wielojęzyczne:**
  - Automatyczne dopasowanie właściwego dokumentu i fragmentu w trybie `AUTO` (z priorytetem dla notatek użytkownika i ochroną przed fałszywymi trafieniami na ogólnych pytaniach).
  - Wyszukiwanie semantyczne i międzyjęzykowe bez dodatkowego modelu embeddingów (np. pytanie po angielsku trafia w odpowiednią polską instrukcję serwisową przy zerowej liczbie wspólnych słów kluczowych).
- **Błyskawiczne odpytywanie zapisanych dokumentów:**
  - Ponowne pytania o wcześniej przetworzone fragmenty omijają długie wczytywanie tekstu — zamiast kilkudziesięciu sekund oczekiwania kontekst jest gotowy w ułamku milisekundy, a cała odpowiedź rusza po 2–3 sekundach.
- **Wygodne CLI z pełną kontrolą:**
  - Komendy sesyjne (`/help`, `/ingest`, `/notes`, `/engrams`, `/engram <nazwa|auto|off>`, `/remember`, `/think`, `/temp`, `/status`, `/save`, `/reset`), historia strzałkami, wklejanie wieloliniowe i zwięzły pasek statystyk.

---

## 3. Najważniejsze zweryfikowane wyniki (Intel N100)
Wszystkie pomiary przeprowadzono na fizycznym komputerze Intel N100 (bez symulacji):

| Obszar | Wynik zweryfikowany na N100 |
|---|---|
| **Zużycie RAM na starcie** | **~6,72–6,90 GiB** (stały profil pamięci dla modelu 57B + baza wiedzy) |
| **Czas startu i ładowania promptu systemowego** | Start silnika ~16–17 s; odczyt zapisanego kontekstu systemowego z NVMe **~29–35 ms** |
| **Czas wczytywania kontekstu dokumentu (prefill)** | Spadek z **33,05 s → 2,55 s** (**12,95× szybciej**) dla instrukcji technicznej `stiga_3256p` oraz z **20,84 s → 2,12 s** (**9,8× szybciej**) na teście krzyżowym EN→PL |
| **Dokładność odzysku faktów z pamięci dokumentu** | **14/15 faktów (93,3%)** w teście wielodomenowym (sprzęt, serwer/IP/port, laboratorium, bateria, harmonogram) przy średnim czasie wklejenia **0,40 ms** |
| **Wyszukiwanie międzyjęzykowe i parafrazy (0% wspólnych słów)** | **10/10 (100% Top-1)** między różnymi domenami; **7/8 Top-1 (87,5%)** i **8/8 Top-3 (100%)** między 8 sekcjami jednego podręcznika technicznego; **0** fałszywych trafień na pytaniach niezwiązanych |
| **Prędkość generowania odpowiedzi** | Średnio **~8,5–10,5 tok/s**, szczytowo do **16,8 tok/s** dzięki przyspieszaniu podpowiedzi z historii rozmów i aktywnych dokumentów |
| **Jakość i regresja** | **18/18** automatycznych testów `ctest` (100% PASS), kompilacja z flagami `-Wall -Wextra -Wpedantic` bez ani jednego ostrzeżenia |

---

## 4. Kamienie milowe rozwoju
- **`v0.1-dynamic-engram`** — Pierwsza działająca wersja przetwarzania dokumentów w stałym RAM i wyszukiwania fragmentów z filtrem trafności.
- **`v0.2-dynamic-engram`** — Obsługa katalogu wielu dokumentów, dywersyfikacja wybieranych fragmentów, słownik synonimów technicznych (PL/EN/IT/DE) i przełączanie źródeł bez restartu.
- **`v0.3-dynamic-engram` / `v0.3.3`** — Świadomość stron i tabel w dokumentach, trwałe notatki `/remember`, łączenie notatek z instrukcjami oraz poprawki ergonomii CLI i zabezpieczenia przed fałszywym dopasowaniem.
- **`v0.4-zero-friction-kb` / `v0.4.1`** — Komendy `/ingest`, `/notes`, automatyczny folder `inbox/`, obsługa `.docx`/`.odt`/`.epub`/`.csv` + fallback OCR, przyspieszenie prefillu o 35% i obniżenie RAM do ~6,72 GiB.
- **`v0.5-surprise-delta`** — Pasywne, automatyczne utrwalanie ważnych nowych faktów z rozmowy z ochroną przed zapisywaniem haseł i duplikatów.
- **`v0.6-qsa-kv-splice`** — Pamięć podręczna dokumentów eliminująca powtórne wczytywanie tekstu (**~13× szybszy start odpowiedzi**).
- **`v0.7-cross-sam`** — Międzysesyjna pamięć fraz przyspieszająca generowanie odpowiedzi (szczytowo **16,8 tok/s**).
- **`v0.8-moe-semantic-rag`** — Wbudowane wyszukiwanie semantyczne i międzyjęzykowe bez dodatkowego modelu embeddingów (zaledwie ~168 B metadanych na fragment).

---

## 5. Czego nauczyły nas testy badawcze (uczciwa weryfikacja)
Projekt obejmował serię kontrolowanych eksperymentów walidacyjnych — zarówno udanych, jak i odrzuconych:
- **Potwierdzone i wdrożone:** szybkie wklejanie pamięci dokumentów (12,95× szybciej), międzysesyjne przyspieszanie generacji oraz zero-modelowe wyszukiwanie międzyjęzykowe.
- **Odrzucone na podstawie twardych pomiarów:** agresywne usuwanie pojedynczych tokenów z pamięci dokumentu (niszczyło kody techniczne i liczby — spadek odzysku z 3/3 do 0/3) oraz uproszczona kolejność wklejania dokumentu po pytaniu użytkownika (wymagała wycofania stanu i wklejenia dokumentu przed pytaniem).
- **Ważna korekta metodologiczna:** test z grupą kontrolną wykazał, że zwięzła, 19-tokenowa instrukcja systemowa wystarcza do pełnego odblokowania odpowiedzi faktograficznych (3/3) bez konieczności ładowania ciężkiego stanu sesyjnego.

---

## 6. Szybki start
```bash
# Uruchomienie interaktywnego czatu z katalogiem bazy wiedzy:
~/projekty/dynamic-engram-engine/ui/chat_dynamic.sh --user-engram-dir ~/engrams

# Dodanie nowego dokumentu z linii poleceń (opcjonalnie z prekompilacją pamięci podręcznej):
~/projekty/dynamic-engram-engine/ui/chat_dynamic.sh \
  --ingest /sciezka/do/instrukcji.pdf \
  --save-engram ~/engrams/instrukcja.engram_delta \
  --precompile-qsa-kv
```
