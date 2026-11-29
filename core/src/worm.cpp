// worm.cpp — the hash chain, and the reason each decision was made.

#include "winnex/worm.hpp"

#include <fcntl.h>
#include <sys/file.h>   // flock: serializa o append entre processos
#include <unistd.h>

#include <openssl/evp.h>

#include <cstdint>   // std::uint64_t: explicito, nao herdado de outro header
#include <algorithm>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>

#include <nlohmann/json.hpp>

namespace fs = std::filesystem;
using nlohmann::json;

namespace winnex {

std::string Worm::sha3_hex(const std::string& text) {
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int length = 0;
    EVP_MD_CTX* context = EVP_MD_CTX_new();
    if (context == nullptr) return "";
    EVP_DigestInit_ex(context, EVP_sha3_256(), nullptr);
    EVP_DigestUpdate(context, text.data(), text.size());
    EVP_DigestFinal_ex(context, digest, &length);
    EVP_MD_CTX_free(context);

    static const char* kHex = "0123456789abcdef";
    std::string out;
    out.reserve(length * 2);
    for (unsigned int i = 0; i < length; ++i) {
        out += kHex[digest[i] >> 4];
        out += kHex[digest[i] & 0x0f];
    }
    return out;
}

Worm::Worm(std::string base) : base_(std::move(base)) {}

std::string Worm::daily_path_for_today() const {
    const std::time_t now = std::time(nullptr);
    std::tm utc{};
    gmtime_r(&now, &utc);
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%04d/%02d/%02d", utc.tm_year + 1900,
                  utc.tm_mon + 1, utc.tm_mday);
    return (fs::path(base_) / buffer / "records.jsonl").string();
}

namespace {

// Every daily file, oldest first. Sorting by path gives chronological order
// because the path is YYYY/MM/DD — the same property tracer-gov relies on.
std::vector<std::string> daily_files(const std::string& base) {
    std::vector<std::string> files;
    std::error_code ec;
    if (!fs::exists(base, ec)) return files;
    for (const auto& entry : fs::recursive_directory_iterator(base, ec)) {
        if (ec) break;
        if (entry.is_regular_file() && entry.path().filename() == "records.jsonl") {
            files.push_back(entry.path().string());
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

}  // namespace

void Worm::load_tail() {
    loaded_ = true;
    last_seq_ = 0;
    last_hash_.clear();

    const auto files = daily_files(base_);
    // The tail is in the last file that has a line. Reading the whole log to
    // find it would make the first append O(history) — the same mistake the
    // checkpoint index made before it was changed to append.
    for (auto it = files.rbegin(); it != files.rend(); ++it) {
        std::ifstream input(*it);
        if (!input) continue;
        std::string line;
        std::string last;
        while (std::getline(input, line)) {
            if (!line.empty()) last = line;
        }
        if (last.empty()) continue;

        const json block = json::parse(last, nullptr, /*allow_exceptions=*/false);
        if (block.is_discarded() || !block.is_object()) continue;
        last_seq_ = block.value("seq", static_cast<std::uint64_t>(0));
        last_hash_ = block.value("block_hash", "");
        return;
    }
}

std::string Worm::append(const std::string& kind, const std::string& payload) {
    if (!loaded_) load_tail();

    // A TRAVA VEM ANTES DO `seq`, E ISSO É O PONTO.
    //
    // MEASURED 2026-11-18, na trilha real: 2.235 blocos, e a cadeia QUEBRADA.
    // Dois blocos com o MESMO `seq=1031`, ambos com o mesmo `prev_hash`, e
    // 10 números de sequência duplicados no total.
    //
    // A causa: `load_tail()` roda UMA VEZ por processo, e `last_seq_` /
    // `last_hash_` passam a viver em memória. Dois processos do agente — e há
    // vários ao mesmo tempo no serviço — leem a mesma cauda, calculam o mesmo
    // `seq`, e ambos gravam. A cadeia se bifurca, e a partir daí o `verify`
    // falha para sempre.
    //
    // Uma trava de arquivo em `<base>/.lock` serializa a seção crítica. O
    // `seq` é derivado DENTRO dela, então dois escritores nunca veem a mesma
    // cauda. O custo é um `flock` por registro — microssegundos ao lado do
    // `fsync` que já existe.
    //
    // Sem a trava, um produto que se vende por prova produz uma trilha que não
    // prova nada: o primeiro `--auditar` a acusa, e não há como saber se o
    // registro foi adulterado ou apenas escrito em paralelo.
    const fs::path caminho_trava = fs::path(base_) / ".lock";
    std::error_code ec_trava;
    fs::create_directories(caminho_trava.parent_path(), ec_trava);
    const int fd_trava = ::open(caminho_trava.c_str(), O_CREAT | O_RDWR, 0600);
    bool travado = false;
    if (fd_trava >= 0) {
        travado = ::flock(fd_trava, LOCK_EX) == 0;
    }
    // A trava é liberada em TODOS os caminhos de saída, inclusive os de erro:
    // uma trava presa por um `return ""` deixaria o WORM morto até o processo
    // terminar.
    struct SoltaTrava {
        int fd;
        ~SoltaTrava() {
            if (fd >= 0) {
                ::flock(fd, LOCK_UN);
                ::close(fd);
            }
        }
    } solta{fd_trava};

    // RELÊ A CAUDA DENTRO DA TRAVA: outro processo pode ter escrito desde o
    // último `load_tail`. É esta releitura que faz a trava valer.
    loaded_ = false;
    load_tail();

    WormBlock block;
    block.seq = last_seq_ + 1;
    block.kind = kind;
    block.payload = payload;
    block.prev_hash = last_hash_;
    block.timestamp = static_cast<double>(std::time(nullptr));

    // The hash covers the block WITHOUT its own hash field, which is the only
    // way the value can be recomputed later. Field order does not matter to
    // nlohmann's parser but does matter to the serialisation, so the same
    // object is written and hashed.
    json body = {{"seq", block.seq},
                 {"kind", block.kind},
                 {"payload", block.payload},
                 {"prev_hash", block.prev_hash},
                 {"timestamp", block.timestamp}};
    block.block_hash = sha3_hex(body.dump());
    body["block_hash"] = block.block_hash;

    const fs::path path = daily_path_for_today();
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    if (ec) return "";

    // Appended, flushed and fsynced before returning: a record present in the
    // log survived a crash, and one absent from it was never claimed. One
    // fsync per tool call is not measurable next to a model round-trip.
    {
        std::ofstream output(path, std::ios::app);
        if (!output) return "";
        // `replace`: the payload is whatever the caller recorded — a tool
        // output, a file name, a snippet. One invalid byte must not abort the
        // audit write, which would lose the record entirely.
        output << body.dump(-1, ' ', false,
                            nlohmann::json::error_handler_t::replace) << '\n';
        output.flush();
        if (!output) return "";
    }
    // std::ofstream cannot fsync, so the file is reopened read-only and fsynced
    // through a file descriptor. The alternative — keep a FILE* open for the
    // session — costs a descriptor for a log that is written once per tool.
    {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd >= 0) {
            ::fsync(fd);
            ::close(fd);
        }
    }

    last_seq_ = block.seq;
    last_hash_ = block.block_hash;
    return block.block_hash;
}

bool Worm::verify(std::string* details) const {
    auto files = daily_files(base_);
    if (files.empty()) {
        if (details) *details = "no records: the log is empty";
        return true;
    }

    std::string expected_prev;
    std::uint64_t expected_seq = 1;
    std::uint64_t seen = 0;

    for (const auto& file : files) {
        std::ifstream input(file);
        if (!input) {
            if (details) *details = "cannot read " + file;
            return false;
        }
        std::string line;
        while (std::getline(input, line)) {
            if (line.empty()) continue;
            const json block = json::parse(line, nullptr, false);
            if (block.is_discarded()) {
                if (details) *details = "block " + std::to_string(seen) + " is not JSON";
                return false;
            }
            ++seen;

            const std::string prev = block.value("prev_hash", "");
            if (prev != expected_prev) {
                if (details) {
                    *details = "block " + std::to_string(seen) + " does not link: prev_hash is " +
                               (prev.empty() ? "(empty)" : prev.substr(0, 16)) +
                               ", expected " +
                               (expected_prev.empty() ? "(empty)" : expected_prev.substr(0, 16));
                }
                return false;
            }

            const std::uint64_t seq = block.value("seq", static_cast<std::uint64_t>(0));
            if (seq != expected_seq) {
                if (details) {
                    *details = "block " + std::to_string(seen) + " has seq " +
                               std::to_string(seq) + ", expected " +
                               std::to_string(expected_seq) +
                               " — a record is missing or was reordered";
                }
                return false;
            }

            // Recompute over the same shape append() hashed.
            const std::string stored = block.value("block_hash", "");
            json body = {{"seq", block.value("seq", static_cast<std::uint64_t>(0))},
                         {"kind", block.value("kind", "")},
                         {"payload", block.value("payload", "")},
                         {"prev_hash", prev},
                         {"timestamp", block.value("timestamp", 0.0)}};
            const std::string recomputed = sha3_hex(body.dump());
            if (recomputed != stored) {
                if (details) {
                    *details = "block " + std::to_string(seen) +
                               " was altered: its content hashes to " +
                               recomputed.substr(0, 16) + ", the log says " +
                               stored.substr(0, 16);
                }
                return false;
            }

            expected_prev = stored;
            ++expected_seq;
        }
    }

    // The chain is intact only if it ends where the stored tail says it does.
    // Bumping last_seq_ on load and never verifying it would let a truncated
    // log verify against itself.
    // verify() is const, so it cannot load; the caller (or a prior append)
    // has already done it. When nothing was appended in this process the
    // stored tail is empty, and that is the correct expectation for a fresh
    // reader: the chain must end at the last block in the files.
    if (!last_hash_.empty() && last_hash_ != expected_prev) {
        if (details) {
            *details = "the last block in the files does not match the recorded tail; "
                       "the log may have been truncated after the fact";
        }
        return false;
    }

    if (details) *details = "chain intact: " + std::to_string(seen) + " blocks";
    return true;
}

std::uint64_t Worm::size() const {
    std::uint64_t count = 0;
    for (const auto& file : daily_files(base_)) {
        std::ifstream input(file);
        if (!input) continue;
        std::string line;
        while (std::getline(input, line)) {
            if (!line.empty()) ++count;
        }
    }
    return count;
}

}  // namespace winnex
