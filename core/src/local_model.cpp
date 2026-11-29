// local_model.cpp — calls to a small OpenAI-compatible server.

#include "winnex/local_model.hpp"

#include <algorithm>
#include <cctype>
#include <vector>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <mutex>

#include <nlohmann/json.hpp>

#include "winnex/http.hpp"

namespace fs = std::filesystem;

namespace winnex {
namespace {

using json = nlohmann::json;

std::string strip_code_fence(const std::string& text) {
    // Models wrap JSON in ```json fences despite being asked not to. Removing
    // the fence is cheaper than a retry and does not change the content.
    std::string out = text;
    const auto fence = out.find("```");
    if (fence != std::string::npos) {
        const auto content = out.find('\n', fence);
        if (content != std::string::npos) out = out.substr(content + 1);
        const auto close = out.rfind("```");
        if (close != std::string::npos) out = out.substr(0, close);
    }
    return out;
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return s;
}

}  // namespace

bool local_model_available(const LocalModelConfig& config) {
    if (config.base_url.empty()) return false;

    // Probed once per URL. Caching the result across different URLs would
    // lock the answer to whichever config was tried first, and a run that
    // starts without a local model could never enable one later.
    static std::mutex guard;
    static std::string probed_url;
    static bool available = false;

    std::lock_guard<std::mutex> lock(guard);
    if (probed_url == config.base_url) return available;
    probed_url = config.base_url;

    try {
        const auto response = post(config.base_url + "/v1/models", "{}",
                                   {{"content-type", "application/json"}},
                                   std::min(config.timeout_seconds, 5));
        available = response.ok() || response.status == 405;
    } catch (const std::exception&) {
        available = false;
    }
    return available;
}

bool local_generate(const LocalModelConfig& config, const std::string& prompt,
                    int max_tokens, std::string* output, std::string* error) {
    if (config.base_url.empty()) {
        *error = "local model not configured";
        return false;
    }

    const json body = {{"model", config.model},
                       {"messages", json::array({{{"role", "user"}, {"content", prompt}}})},
                       {"max_tokens", max_tokens},
                       {"temperature", config.temperature}};

    // The base URL is a SERVER root, not the API root: `post` appends
    // `/v1/chat/completions`. Configuring `http://host:30001/v1` — the form
    // every OpenAI example shows — produced `/v1/v1/chat/completions`, a 404,
    // and a fallback that looked exactly like "the feature does nothing".
    //
    // MEASURED 2026-11-16: the first attempt at the narration used the `/v1`
    // form and silently kept the deterministic sentence for every tool call.
    // So the two spellings are accepted rather than documented as different.
    std::string raiz = config.base_url;
    while (!raiz.empty() && raiz.back() == '/') raiz.pop_back();
    if (raiz.size() > 3 && raiz.compare(raiz.size() - 3, 3, "/v1") == 0) {
        raiz.erase(raiz.size() - 3);
    }

    try {
        const auto response = post(raiz + "/v1/chat/completions",
                                   body.dump(), {{"content-type", "application/json"}},
                                   config.timeout_seconds);
        if (!response.ok()) {
            *error = "local model HTTP " + std::to_string(response.status);
            return false;
        }
        const auto parsed = json::parse(response.body);
        *output = parsed["choices"][0]["message"]["content"].get<std::string>();
        return true;
    } catch (const std::exception& exception) {
        *error = std::string("local model failed: ") + exception.what();
        return false;
    }
}

bool classify_tool_result(const LocalModelConfig& config, const std::string& tool_name,
                          const std::string& output, bool* keep) {
    // Short results are always kept: the call would cost more than the saving.
    if (output.size() < 2'000) {
        *keep = true;
        return true;
    }

    std::string text;
    std::string error;
    const std::string prompt =
        "An agent read the output of a tool. Must it stay whole in the\n"
        "conversation context, or can it be summarised?\n\n"
        "Answer only YES (keep) or NO (can summarise).\n\n"
        "Keep (YES) when the output contains: measured numbers, file paths,\n"
        "code excerpts, error messages, test results.\n"
        "Can summarise (NO) when the output is: a directory listing, repetitive\n"
        "output, text with no concrete data.\n\n"
        "Tool: " + tool_name + "\n"
        "Output (first 3000 characters):\n" + output.substr(0, 3000) + "\n";

    if (!local_generate(config, prompt, 8, &text, &error)) return false;

    const std::string answer = lower(strip_code_fence(text));
    // The prompt asks YES/NO in English; the parse matches what it asks. Keeping
    // the Portuguese words here would parse an answer the prompt no longer
    // requests — measured: a model answering "yes" fell through to the
    // unparseable path and every result was kept.
    if (answer.find("yes") != std::string::npos) { *keep = true; return true; }
    if (answer.find("no") != std::string::npos) { *keep = false; return true; }
    return false;   // unparseable: caller keeps the result
}

CitationCheck verify_citation(const LocalModelConfig& config, const std::string& file,
                              int line, const std::string& claim, const std::string& root) {
    CitationCheck check;

    // Resolve under the root so a citation cannot read outside the project.
    fs::path path(file);
    if (path.is_relative()) path = fs::path(root) / path;
    std::error_code ec;
    path = fs::weakly_canonical(path, ec);
    if (ec || !fs::exists(path, ec)) {
        check.detail = "file not found: " + path.string();
        return check;
    }

    std::ifstream input(path);
    if (!input) {
        check.detail = "cannot read " + path.string();
        return check;
    }

    std::string actual;
    for (int number = 1; number <= line; ++number) {
        if (!std::getline(input, actual)) {
            check.detail = "file has fewer than " + std::to_string(line) + " lines";
            return check;
        }
    }
    check.detail = actual;

    // Exact substring match is the mechanical case and needs no model.
    const std::string needle = lower(claim);
    const std::string haystack = lower(actual);
    if (!needle.empty() && haystack.find(needle) != std::string::npos) {
        check.verdict = CitationCheck::Verdict::Exact;
        return check;
    }

    // The quote may be a paraphrase, or a different line. Only this case uses
    // the model, because it is the one that needs judgement.
    if (!local_model_available(config)) {
        check.verdict = CitationCheck::Verdict::Wrong;
        check.detail += "\n(the quote does not appear verbatim; no local model to judge paraphrase)";
        return check;
    }

    std::string text;
    std::string error;
    const std::string prompt =
        "A linha abaixo foi citada como fonte de uma afirmacao.\n\n"
        "LINHA: " + actual + "\n\n"
        "AFIRMACAO: " + claim + "\n\n"
        "A afirmacao e sustentada por esta linha? Responda apenas:\n"
        "EXATO - a afirmacao aparece na linha\n"
        "PARAFRASE - a linha sustenta a afirmacao com outras palavras\n"
        "ERRADO - a linha nao sustenta a afirmacao\n";

    if (!local_generate(config, prompt, 16, &text, &error)) {
        check.verdict = CitationCheck::Verdict::Wrong;
        return check;
    }

    const std::string answer = lower(strip_code_fence(text));
    if (answer.find("exato") != std::string::npos) check.verdict = CitationCheck::Verdict::Exact;
    else if (answer.find("parafrase") != std::string::npos) check.verdict = CitationCheck::Verdict::Paraphrase;
    else check.verdict = CitationCheck::Verdict::Wrong;
    return check;
}

// --- memory enrichment -----------------------------------------------------

std::string extract_subject(const LocalModelConfig& config, const std::string& text) {
    if (text.empty()) return "";

    std::string output;
    std::string error;
    const std::string prompt =
        "Em no maximo 3 palavras, qual o assunto deste texto?\n"
        "Responda apenas as palavras, sem pontuacao.\n\n"
        "Texto: " + text.substr(0, 800) + "\n"
        "Assunto:";

    if (!local_generate(config, prompt, 20, &output, &error)) return "";

    // Keep it to one short line: the model sometimes answers with a sentence
    // even when asked for three words.
    std::string subject = strip_code_fence(output);
    const auto newline = subject.find('\n');
    if (newline != std::string::npos) subject = subject.substr(0, newline);
    while (!subject.empty() && (subject.back() == '.' || subject.back() == ' ')) {
        subject.pop_back();
    }
    if (subject.size() > 80) subject = subject.substr(0, 80);
    return subject;
}

bool subjects_related(const std::string& a, const std::string& b) {
    if (a.empty() || b.empty()) return true;   // no information: do not discard

    // LIMIT, MEASURED: this is a lexical comparison, and the model produces
    // synonyms. "VRAM memory" and "Hardware" share no token and are judged
    // unrelated, though they are. Lexical overlap therefore cannot decide
    // relevance — it can only confirm that two subjects are clearly about the
    // same thing.
    //
    // Which is enough for what it is used for: keeping the obviously-unrelated
    // out of a comparison that a semantic index then settles. It is not a
    // replacement for that index.
    //
    // Token overlap, weighted toward content words. The threshold is low on
    // purpose.
    auto tokens = [](const std::string& text) {
        std::vector<std::string> out;
        std::string current;
        for (unsigned char c : text) {
            if (std::isalnum(c) || c >= 0x80) {
                current += static_cast<char>(std::tolower(c));
            } else if (!current.empty()) {
                if (current.size() >= 3) out.push_back(current);
                current.clear();
            }
        }
        if (current.size() >= 3) out.push_back(current);
        return out;
    };

    const auto left = tokens(a);
    const auto right = tokens(b);
    if (left.empty() || right.empty()) return true;

    int shared = 0;
    for (const auto& word : left) {
        for (const auto& other : right) {
            if (word == other) { ++shared; break; }
        }
    }
    return shared > 0;
}

FactKind classify_fact(const LocalModelConfig& config, const std::string& fact) {
    std::string output;
    std::string error;
    const std::string prompt =
        "Classify the item as MEASUREMENT, DECISION or ACTION.\n"
        "MEASUREMENT: a measured number\n"
        "DECISION: a choice that was made\n"
        "ACTION: something that was carried out\n\n"
        "Answer with one word only.\n\n"
        "Item: " + fact.substr(0, 500) + "\n"
        "Class:";

    if (!local_generate(config, prompt, 10, &output, &error)) return FactKind::Unknown;

    // The parse matches what the prompt asks for. Leaving the Portuguese stems
    // here would classify nothing: the model answers in the language it was
    // asked in.
    const std::string answer = lower(strip_code_fence(output));
    if (answer.find("measure") != std::string::npos) return FactKind::Measurement;
    if (answer.find("decision") != std::string::npos) return FactKind::Decision;
    if (answer.find("action") != std::string::npos) return FactKind::Action;
    return FactKind::Unknown;
}

std::string summarise_turns(const LocalModelConfig& config,
                            const std::vector<std::string>& lines, int max_words) {
    if (lines.empty()) return "";

    std::string transcript;
    for (const auto& line : lines) {
        if (transcript.size() > 12000) break;   // the local window is small
        transcript += line + "\n";
    }
    if (transcript.empty()) return "";

    std::string output;
    std::string error;
    const std::string prompt =
        "Summarise the conversation below in at most " + std::to_string(max_words) +
        " words. Preserve decisions taken, problems found and what is still "
        "open. Do not invent anything that is not in the text.\n\n"
        "CONVERSATION:\n" + transcript + "\n"
        "RESUMO:";

    if (!local_generate(config, prompt, max_words * 3, &output, &error)) return "";

    std::string summary = strip_code_fence(output);
    if (summary.size() < 40) return "";   // too short to carry anything
    if (summary.size() > 4000) summary = summary.substr(0, 4000);
    return summary;
}

std::string narrate_step(const LocalModelConfig& config, const std::string& fact,
                         const std::string& fallback) {
    // No server, no fact, or a disabled local path: the caller's sentence
    // stands. Checked before building a prompt so a disabled config costs
    // nothing at all — this runs on every tool call.
    if (fact.empty() || config.base_url.empty()) return fallback;

    const std::string prompt =
        "Reescreva o FATO abaixo em UMA frase curta e natural, em portugues do "
        "Brasil, comecando com gerundio. Use SOMENTE o que esta no fato. Sem "
        "aspas, sem preambulo, sem caminho absoluto. No maximo 12 palavras.\n\n"
        "FATO: " + fact + "\n"
        "FRASE:";

    std::string output;
    std::string error;
    // 48 tokens is a sentence with room; the model is told at most 12 words.
    // Lower and a sentence gets cut mid-clause, which reads worse than the
    // fact it was meant to improve.
    if (!local_generate(config, prompt, 48, &output, &error)) return fallback;

    std::string frase = strip_code_fence(output);
    // One line only: this goes into a terminal progress line and into an SSE
    // field, and a newline in either breaks the framing.
    const auto quebra = frase.find('\n');
    if (quebra != std::string::npos) frase = frase.substr(0, quebra);
    const auto inicio = frase.find_first_not_of(" \t\r\n\"'");
    if (inicio == std::string::npos) return fallback;
    frase = frase.substr(inicio);
    while (!frase.empty() &&
           (frase.back() == ' ' || frase.back() == '\t' || frase.back() == '\r' ||
            frase.back() == '"' || frase.back() == '\'')) {
        frase.pop_back();
    }

    // An answer too short carries nothing; one much longer than the fact is
    // the model inventing. Both fall back rather than replace a correct
    // sentence with a worse one.
    if (frase.size() < 8) return fallback;
    if (frase.size() > fact.size() * 3 + 40) return fallback;

    // It must not have swallowed an absolute path. The progress line travels
    // to the browser, and `/home/<user>/...` is exactly the leak the
    // gateway's `_sem_caminho` exists to prevent. Deterministic check.
    if (frase.find("/home/") != std::string::npos ||
        frase.find("/usr/") != std::string::npos) {
        return fallback;
    }

    return frase;
}

}  // namespace winnex
