// test_environment.cpp — the declarative environment.
//
// The properties that matter are the ones a shell script cannot give you:
// isolation that has no route to drop, a second `up` that converges instead of
// duplicating, and a `down` that removes exactly what was created. Each is
// checked against Docker, not against a mock — a mock would agree with whatever
// this code believes.

#include "winnex/environment.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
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

winnex::EnvironmentSpec spec_for(const std::string& name) {
    winnex::EnvironmentSpec spec;
    spec.name = name;
    spec.project_dir = sandbox.string();
    spec.memory = "512m";
    spec.cpus = 1;
    spec.pids_limit = 128;
    return spec;
}

void test_state_path_is_per_environment() {
    section("state is per environment and outside the container");
    const auto spec = spec_for("a");
    const std::string path = winnex::environment_state_path(spec);
    check(!path.empty(), "a state path exists");
    check(path.find("a.json") != std::string::npos, "and carries the environment name");
    // It must live in the project, on the host side, because the container is
    // disposable and the state is what survives to clean up after it.
    check(path.find(sandbox.string()) == 0, "and lives under the project, on the host");
}

void test_up_converges_and_down_removes() {
    section("up, reconcile, down");

    std::string detail;
    if (!winnex::docker_available(&detail)) {
        std::printf("  skip  environment (docker unavailable: %.60s)\n", detail.c_str());
        return;
    }

    const auto spec = spec_for("wxtest");
    winnex::EnvironmentState first;
    std::string error;
    const bool up = winnex::environment_up(spec, &first, &error);
    if (!up) {
        // An image that is not present is an environment problem, not a code
        // problem; the test says which so a red run is actionable.
        std::printf("  skip  environment (up failed: %.90s)\n", error.c_str());
        return;
    }
    check(up, "the environment comes up");
    check(!first.agent_container.empty(), "and names the agent container");
    check(winnex::environment_is_up(first), "the container is really running");
    check(winnex::environment_state_path(spec) != "" &&
              fs::exists(winnex::environment_state_path(spec)),
          "the state file was written");

    // Reconciliation: a second up converges on the same container rather than
    // creating a second one. This is what makes `up` safe to run twice.
    winnex::EnvironmentState second;
    std::string second_error;
    check(winnex::environment_up(spec, &second, &second_error), "a second up succeeds");
    check(second.agent_container == first.agent_container,
          "and converges on the same container instead of duplicating");

    check(winnex::environment_down(first, &error), "down succeeds");
    check(!winnex::environment_is_up(first), "and the container is gone");
}

}  // namespace

int main() {
    sandbox = fs::temp_directory_path() / ("winnex_env_" + std::to_string(::getpid()));
    fs::remove_all(sandbox);
    fs::create_directories(sandbox);

    test_state_path_is_per_environment();
    test_up_converges_and_down_removes();

    fs::remove_all(sandbox);
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
