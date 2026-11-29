// test_stack.cpp — the layers, and the rule that trust flows down.
//
// The source layer is the one that matters: an agent that can rewrite its own
// binary, its plugins, its key or its audit log is not auditable, and every
// layer above it becomes a costume. These check the guard on the paths that
// exist, and check that a service cannot mount its way down a layer.

#include "winnex/stack.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

int failures = 0;
fs::path sandbox;

void check(bool condition, const char* what) {
    if (condition) { std::printf("  ok    %s\n", what); }
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

void test_the_source_layer_is_protected() {
    section("source is protected");
    const auto guard = winnex::SourceGuard::for_boot();

    std::string reason;
    check(guard.protects("/opt/winnex/winnex", &reason), "the agent binary is protected");
    check(reason.find("source layer") != std::string::npos, "and the refusal explains why");

    check(guard.protects("/opt/winnex/plugins/winnex_container.so", nullptr),
          "a plugin inside the protected directory is protected");
    check(guard.protects("/boot/winnex.conf", nullptr), "the config, and the key in it");
    check(guard.protects("/var/lib/winnex/worm", nullptr), "the audit log");

    // Everything the agent is supposed to work on must stay writable, or the
    // stick is a brick.
    check(!guard.protects("/work/projeto/arquivo.txt", nullptr),
          "the project directory is writable");
    check(!guard.protects("/tmp/qualquer", nullptr), "scratch space is writable");
    check(!guard.protects("/work/.winnex/environment/x.json", nullptr),
          "the environment state is writable — the agent owns the layers above source");
}

void test_a_traversal_does_not_slip_past() {
    section("no path trick");
    const auto guard = winnex::SourceGuard::for_boot();
    // These do not exist, so the check is lexical — which is the case that
    // matters, because the agent names paths that do not exist yet.
    check(guard.protects("/opt/winnex/../winnex/winnex", nullptr),
          "a dot-dot path is normalised before the check");
    check(guard.protects("/boot/./winnex.conf", nullptr), "a dot path is normalised too");
}

void test_a_stack_file_is_read_or_refused() {
    section("the stack file");

    const fs::path good = sandbox / "good.json";
    {
        std::ofstream out(good);
        out << R"({"environment":"t","services":[
            {"name":"a","image":"alpine:latest"},
            {"name":"b","image":"alpine:latest","replicas":3,"ports":[80]}]})";
    }
    winnex::StackSpec spec;
    std::string error;
    check(winnex::StackSpec::from_file(good.string(), &spec, &error), "a valid stack is read");
    check(spec.services.size() == 2, "both services are there");
    check(spec.services[1].replicas == 3, "replicas is read");
    check(spec.services[1].ports.size() == 1, "ports are read");

    // A file that does not parse is an error, not an empty stack: silently
    // starting nothing is how a user waits for a service that was never asked
    // for.
    const fs::path bad = sandbox / "bad.json";
    { std::ofstream out(bad); out << "{ not json"; }
    check(!winnex::StackSpec::from_file(bad.string(), &spec, &error),
          "a file that does not parse is refused");
    check(!error.empty(), "with a reason");

    const fs::path nameless = sandbox / "noname.json";
    { std::ofstream out(nameless); out << R"({"services":[{"image":"alpine"}]})"; }
    check(!winnex::StackSpec::from_file(nameless.string(), &spec, &error),
          "a service without a name is refused");

    const fs::path empty = sandbox / "empty.json";
    { std::ofstream out(empty); out << R"({"services":[]})"; }
    check(!winnex::StackSpec::from_file(empty.string(), &spec, &error),
          "an empty stack is refused rather than silently doing nothing");
}

void test_a_service_cannot_mount_into_source() {
    section("a volume cannot reach down a layer");

    winnex::StackSpec spec;
    spec.environment = "guard-test";
    winnex::ServiceSpec service;
    service.name = "intruso";
    service.image = "alpine:latest";
    // The obvious way to climb down: mount the source layer into the service.
    service.volumes.push_back("/opt/winnex:/opt/winnex");
    spec.services.push_back(service);

    std::vector<std::string> created;
    std::vector<std::string> errors;
    const bool ok = winnex::stack_up(spec, winnex::SourceGuard::for_boot(), &created, &errors);

    check(!ok, "the stack refuses to come up");
    check(!errors.empty(), "and says why");
    check(errors.at(0).find("source layer") != std::string::npos,
          "naming the layer rule that was violated");
}

}  // namespace

int main() {
    sandbox = fs::temp_directory_path() / ("winnex_stack_" + std::to_string(::getpid()));
    fs::remove_all(sandbox);
    fs::create_directories(sandbox);

    test_the_source_layer_is_protected();
    test_a_traversal_does_not_slip_past();
    test_a_stack_file_is_read_or_refused();
    test_a_service_cannot_mount_into_source();

    fs::remove_all(sandbox);
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
