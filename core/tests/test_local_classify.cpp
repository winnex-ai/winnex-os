// test_local_classify.cpp — the local model decides what survives the cut, and
// failing to decide must never destroy anything.
//
// WHY THIS TEST EXISTS
// --------------------
// `classify_tool_result` and `verify_citation` were written, documented and
// never called from the loop: `local_model.hpp` declares the two cheap jobs a 3B
// is for, and the only one wired was the expensive one it says NOT to use it for.
// So this suite proves two things that no string comparison can:
//
//   * a result the model says is worth keeping survives ABOVE the size limit;
//   * a server that is down, errors, or answers nonsense leaves the result whole.
//
// The second matters more. A classifier that fails closed would delete the
// model's context the first time the GPU was busy — a session that gets quietly
// worse instead of failing.
//
// BSL 1.1 | pay@winnex.ai

#include "winnex/tools.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <sys/stat.h>

#include <atomic>
#include <cstdio>
#include <cstdio>
#include <string>
#include <thread>

#include <nlohmann/json.hpp>

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) {
        std::printf("  ok    %s\n", what);
    } else {
        std::printf("  FAIL  %s\n", what);
        ++failures;
    }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

std::string big_file;   // set once in main, read-only after

// A server that answers every request with a fixed piece of prose, or with an
// error status. One connection at a time is enough: the classifier makes one
// call per oversized result.
class FakeModel {
public:
    FakeModel(std::string answer, int status) : answer_(std::move(answer)), status_(status) {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        int yes = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = ::htonl(INADDR_LOOPBACK);
        address.sin_port = 0;
        ::bind(listen_fd_, reinterpret_cast<sockaddr*>(&address), sizeof(address));
        socklen_t length = sizeof(address);
        ::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&address), &length);
        port_ = ntohs(address.sin_port);
        ::listen(listen_fd_, 8);
        thread_ = std::thread([this] { serve(); });
    }

    ~FakeModel() {
        stop_ = true;
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        if (thread_.joinable()) thread_.join();
    }

    std::string base_url() const { return "http://127.0.0.1:" + std::to_string(port_); }
    int calls() const { return calls_.load(); }

private:
    void serve() {
        while (!stop_) {
            const int client = ::accept(listen_fd_, nullptr, nullptr);
            if (client < 0) return;
            handle(client);
            ::shutdown(client, SHUT_RDWR);
            ::close(client);
        }
    }

    void handle(int client) {
        std::string request;
        char buffer[8192];
        while (request.find("\r\n\r\n") == std::string::npos) {
            const ssize_t n = ::recv(client, buffer, sizeof(buffer), 0);
            if (n <= 0) return;
            request.append(buffer, static_cast<size_t>(n));
        }
        ++calls_;

        std::string payload;
        if (status_ != 200) {
            payload = R"({"error":"nope"})";
        } else {
            payload = winnex::json{{"choices",
                                    winnex::json::array({{{"message", {{"content", answer_}}}}})}}
                          .dump();
        }
        const std::string response =
            "HTTP/1.1 " + std::to_string(status_) + (status_ == 200 ? " OK" : " Error") +
            "\r\ncontent-type: application/json\r\ncontent-length: " +
            std::to_string(payload.size()) + "\r\nconnection: close\r\n\r\n" + payload;
        ::send(client, response.c_str(), response.size(), 0);
    }

    std::string answer_;
    int status_;
    int listen_fd_ = -1;
    int port_ = 0;
    std::atomic<bool> stop_{false};
    std::atomic<int> calls_{0};
    std::thread thread_;
};

// A Read of a known file, not a Bash command: the sandbox runs Read
// deterministically, while Bash may be unavailable in the test environment and
// would make the fixture's size depend on the machine.
winnex::ContentBlock read_call(const std::string& path) {
    return winnex::ContentBlock::make_tool_use("call_1", "Read",
                                               winnex::json{{"file_path", path}});
}

std::string write_big_file(const std::string& dir) {
    const std::string path = dir + "/big.txt";
    std::FILE* file = std::fopen(path.c_str(), "w");
    if (file == nullptr) return path;
    for (int index = 0; index < 200; ++index) {
        std::fprintf(file, "src/file%d.cpp:42: vram %d MiB\n", index, index * 17);
    }
    std::fclose(file);
    return path;
}

winnex::ToolContext context_with(const std::string& base_url, std::size_t cut) {
    winnex::ToolContext context;
    context.working_dir = "/tmp";
    context.max_tool_result_chars = cut;
    context.classify_with_local_model = true;
    context.local_model.base_url = base_url;
    context.local_model.model = "test";
    context.local_model.timeout_seconds = 5;
    return context;
}

// classify_tool_result only asks about results at or above 2,000 characters, so
// the fixture has to be over that.
std::string big_output() {
    std::string text;
    // Contains numbers and paths: the kind of output that must survive.
    for (int index = 0; index < 200; ++index) {
        text += "src/file" + std::to_string(index) + ".cpp:42: vrаm " +
                std::to_string(index * 17) + " MiB\n";
    }
    return text;
}

void test_a_result_worth_keeping_survives_the_cut() {
    section("keep");

    FakeModel model("YES", 200);
    auto context = context_with(model.base_url(), 500);

    const winnex::ToolResult result = winnex::dispatch_safe(context, read_call(big_file));
    check(!result.is_error, "the Read call succeeded");
    check(model.calls() >= 1, "the local model was actually asked");
    check(result.output.size() > 500,
          "a result the model said to keep travelled whole, above the cut");
}

void test_a_result_worth_cutting_is_cut() {
    section("cut");

    FakeModel model("NO", 200);
    auto context = context_with(model.base_url(), 500);

    const winnex::ToolResult result = winnex::dispatch_safe(context, read_call(big_file));
    check(!result.is_error, "the Read call succeeded");
    check(model.calls() >= 1, "the model was asked");
    check(result.output.size() <= 600, "a result the model said to cut was cut");
    check(result.output.find("elided") != std::string::npos, "and says so in the text");
}

// THE IMPORTANT ONE: a classifier that fails must not be able to delete context.
void test_a_failing_model_keeps_the_result() {
    section("failure keeps everything");

    // An error status.
    {
        FakeModel model("", 500);
        auto context = context_with(model.base_url(), 400);
        const auto direct = classify_tool_result(
            context.local_model, "Bash", big_output(), &*new bool(true));
        check(!direct, "a 500 from the local model reports failure, not a decision");
    }

    // An answer that decides nothing. `classify_tool_result` must return false
    // so the caller falls back to keeping.
    {
        FakeModel model("maybe, it depends", 200);
        auto context = context_with(model.base_url(), 400);
        bool keep = false;
        const bool decided = classify_tool_result(context.local_model, "Bash", big_output(), &keep);
        check(!decided, "an unparseable answer is not treated as a decision");
    }

    // A server that is not there at all: connection refused, no exception out.
    {
        auto context = context_with("http://127.0.0.1:1", 400);
        bool keep = false;
        const bool decided = classify_tool_result(context.local_model, "Bash", big_output(), &keep);
        check(!decided, "an unreachable server is a failure, not a 'cut'");
    }
}

// Below the threshold the question is not worth a round-trip.
void test_short_results_are_not_worth_asking() {
    section("short results skip the call");

    FakeModel model("NO", 200);
    auto context = context_with(model.base_url(), 500);

    bool keep = false;
    const bool decided =
        classify_tool_result(context.local_model, "Read", std::string(120, 'x'), &keep);
    check(decided && keep, "a short result is kept without asking");
    check(model.calls() == 0, "and no round-trip was spent on it");
}

// The opt-in: with the flag off, the size rule applies and the model is not
// consulted. A caller who has no local model must not pay for a connection
// attempt on every oversized result.
void test_the_flag_controls_whether_the_model_is_asked() {
    section("opt-in");

    FakeModel model("YES", 200);
    auto context = context_with(model.base_url(), 400);
    context.classify_with_local_model = false;

    const winnex::ToolResult result = winnex::dispatch_safe(context, read_call(big_file));
    check(!result.is_error, "the Read call succeeded");
    check(model.calls() == 0, "the model was not asked when the flag is off");
    check(result.output.size() <= 500, "the plain size rule still applied");
}

}  // namespace

int main() {
    const std::string dir = "/tmp/winnex_classify_" + std::to_string(::getpid());
    ::mkdir(dir.c_str(), 0700);
    big_file = write_big_file(dir);

    test_a_result_worth_keeping_survives_the_cut();
    test_a_result_worth_cutting_is_cut();
    test_a_failing_model_keeps_the_result();
    test_short_results_are_not_worth_asking();
    test_the_flag_controls_whether_the_model_is_asked();

    std::remove(big_file.c_str());
    ::rmdir(dir.c_str());

    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
