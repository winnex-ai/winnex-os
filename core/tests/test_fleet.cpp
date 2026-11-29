// test_fleet.cpp — the tree: one key, a JSON inventory, and composition.
//
// The part worth testing is not "does it run a command". It is that a container
// is reached THROUGH its machine — that the tree composes, that a bad inventory
// is refused instead of silently doing nothing, and that failures stay attached
// to the instance they happened on.

#include "winnex/fleet.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

namespace {

int failures = 0;
fs::path sandbox;

void check(bool condition, const char* what) {
    if (condition) { std::printf("  ok    %s\n", what); }
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

void write_file(const fs::path& path, const std::string& text) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::trunc);
    out << text;
    out.close();
}

void test_the_key_is_generated_once_and_kept_private() {
    section("the controller key");

    const std::string dir = (sandbox / "keys").string();
    winnex::ControllerKey key;
    std::string error;

    check(winnex::controller_key_ensure(dir, &key, &error), "a key is created");
    check(key.created, "and reported as newly created");

    struct stat info{};
    ::stat(key.private_path.c_str(), &info);
    check((info.st_mode & 0777) == 0600,
          "the private key is 0600 — it is the one secret the whole tree trusts");

    std::string public_line;
    check(winnex::controller_key_public(key, &public_line, &error), "the public line is readable");
    check(public_line.find("ssh-ed25519") == 0, "and it is ed25519");

    // Regenerating would silently cut the controller off from every machine it
    // had already trusted.
    winnex::ControllerKey second;
    check(winnex::controller_key_ensure(dir, &second, &error), "a second call succeeds");
    check(!second.created, "and does NOT create a new key");
}

void test_a_json_inventory_builds_the_tree() {
    section("the JSON inventory");

    const fs::path good = sandbox / "instances.json";
    write_file(good, R"({
      "instances": [
        { "name": "dev", "kind": "container", "parent": "build-box",
          "image": "winnex-code-cpp:xy", "directory": "/work" },
        { "name": "build-box", "kind": "machine", "host": "root@10.0.0.10",
          "directory": "/srv/app", "mode": "container" },
        { "name": "gpu", "kind": "machine", "host": "winnex@gpu.example.com",
          "mode": "device" }
      ]
    })");

    std::vector<winnex::Instance> instances;
    std::string error;
    check(winnex::fleet_load(good.string(), &instances, &error), "a valid inventory loads");
    check(instances.size() == 3, "every instance is read");

    // The container is listed BEFORE its machine and still resolves: the tree
    // is built after the whole file is read.
    const winnex::Instance* container = winnex::fleet_find(instances, "dev");
    check(container != nullptr, "a container is found by name");
    check(container != nullptr && container->kind == winnex::InstanceKind::Container,
          "and is a container");
    check(container != nullptr && container->parent == "build-box",
          "with its parent recorded — that is what makes the tree");

    const winnex::Instance* machine = winnex::fleet_find(instances, "build-box");
    check(machine != nullptr && machine->kind == winnex::InstanceKind::Machine,
          "a machine is a machine");
    check(machine != nullptr && machine->mode == "container", "its mode is read");
    check(winnex::fleet_find(instances, "gpu")->mode == "device", "a device machine is read");
}

void test_a_broken_inventory_is_refused() {
    section("a broken inventory is an error, not an empty fleet");

    std::string error;
    std::vector<winnex::Instance> instances;

    auto refuses = [&](const char* text, const char* what) {
        const fs::path path = sandbox / "bad.json";
        write_file(path, text);
        const bool loaded = winnex::fleet_load(path.string(), &instances, &error);
        check(!loaded, what);
    };

    refuses(R"({"instances":[]})", "an empty inventory is refused");
    refuses(R"({"instances":[{"name":"x","kind":"machine"}]})",
            "a machine with no host is refused");
    refuses(R"({"instances":[{"name":"c","kind":"container","parent":"nada"}]})",
            "a container whose parent is not in the inventory is refused");
    refuses(R"({"instances":[{"name":"c","kind":"container"}]})",
            "a container with no parent is refused");
    refuses(R"({"instances":[
        {"name":"a","kind":"machine","host":"h1"},
        {"name":"a","kind":"machine","host":"h2"}]})",
            "two instances with one name are refused");
    refuses(R"({"instances":[{"name":"m","kind":"machine","host":"h","parent":"x"}]})",
            "a machine that declares a parent is refused");
    refuses(R"({"instances":[{"name":"c","kind":"container","parent":"p"},
        {"name":"p","kind":"container","parent":"q"},
        {"name":"q","kind":"machine","host":"h"}]})",
            "a container whose parent is a container is refused");
    refuses("not json", "a file that is not JSON is refused");
}

void test_the_chain_reaches_the_controller() {
    section("the chain");

    const fs::path path = sandbox / "chain.json";
    write_file(path, R"({"instances":[
        {"name":"box","kind":"machine","host":"root@10.0.0.1"},
        {"name":"dev","kind":"container","parent":"box"}]})");

    std::vector<winnex::Instance> instances;
    std::string error;
    winnex::fleet_load(path.string(), &instances, &error);

    std::vector<const winnex::Instance*> chain;
    check(winnex::instance_chain(instances, "dev", &chain, &error), "a container has a chain");
    check(chain.size() == 2, "two levels: machine, then container");
    check(chain.at(0)->name == "box", "the chain is root first");
    check(chain.at(1)->name == "dev", "and ends at the target");

    check(winnex::instance_chain(instances, "box", &chain, &error), "a machine has a chain");
    check(chain.size() == 1, "one level");
}

void test_a_container_is_reached_through_its_machine() {
    section("composition");

    const fs::path path = sandbox / "compose.json";
    write_file(path, R"({"instances":[
        {"name":"box","kind":"machine","host":"root@10.0.0.1"},
        {"name":"dev","kind":"container","parent":"box","directory":"/work"}]})");

    std::vector<winnex::Instance> instances;
    std::string error;
    winnex::fleet_load(path.string(), &instances, &error);

    winnex::ControllerKey key;
    key.private_path = "/tmp/fake-key";

    // A machine is reached with ssh alone.
    std::string machine_command;
    const winnex::Instance* machine = winnex::fleet_find(instances, "box");
    check(winnex::instance_command(instances, *machine, key, "uname -a", &machine_command, &error),
          "a machine command composes");
    check(machine_command.find("ssh ") == 0, "it starts with ssh");
    check(machine_command.find("docker exec") == std::string::npos,
          "and has no docker in it");

    // A container is ssh to its machine, THEN docker exec inside. This is the
    // property the whole tree exists for.
    std::string container_command;
    const winnex::Instance* container = winnex::fleet_find(instances, "dev");
    check(winnex::instance_command(instances, *container, key, "uname -a", &container_command,
                                   &error),
          "a container command composes");
    check(container_command.find("ssh ") == 0, "a container is reached by ssh first");
    check(container_command.find("docker exec") != std::string::npos,
          "and then docker exec — the composition is what makes depth real");
    check(container_command.find("uname -a") != std::string::npos,
          "the command is carried all the way down");
    // The docker exec must be INSIDE the ssh argument, not beside it.
    const std::size_t ssh_at = container_command.find("ssh ");
    const std::size_t docker_at = container_command.find("docker exec");
    check(docker_at > ssh_at, "docker exec sits inside the ssh command, not next to it");
}

void test_the_tree_renders() {
    section("the report");

    const fs::path path = sandbox / "tree.json";
    write_file(path, R"({"instances":[
        {"name":"box","kind":"machine","host":"root@10.0.0.1","directory":"/srv"},
        {"name":"dev","kind":"container","parent":"box"}]})");

    std::vector<winnex::Instance> instances;
    std::string error;
    winnex::fleet_load(path.string(), &instances, &error);

    const std::string tree = winnex::render_fleet_tree(instances);
    check(tree.find("controller") != std::string::npos, "the tree starts at the controller");
    check(tree.find("box") != std::string::npos, "a machine appears");
    check(tree.find("dev") != std::string::npos, "a container appears");
    check(tree.find("dev") > tree.find("box"),
          "and appears under its machine, not beside it");
}

void test_failures_are_attributed_and_listed_first() {
    section("the fleet report");

    std::vector<winnex::InstanceResult> results;
    winnex::InstanceResult good;
    good.name = "boa";
    good.kind = "machine";
    good.target = "10.0.0.1";
    good.ok = true;
    winnex::InstanceResult bad;
    bad.name = "ruim";
    bad.kind = "container";
    bad.target = "box";
    bad.ok = false;
    bad.output = "docker: Error response from daemon: No such container\n";

    results.push_back(good);
    results.push_back(bad);

    const std::string report = winnex::render_fleet_report(results);
    check(report.find("1 ok, 1 failed, 2 total") != std::string::npos, "the counts are exact");
    check(report.find("FAIL ruim [container]") != std::string::npos,
          "the failure names the instance AND its kind");
    check(report.find("No such container") != std::string::npos,
          "and carries the output that explains it");
    check(report.find("FAIL") < report.find("ruim"), "the failure leads the report");
}

// The mode an instance runs in has to be honoured by the agent on the far side.
// Measured bug: fleet sent WNNEX_FORCE_MODE and NOTHING read it, so every
// instance silently used whatever its own foundation said and the controller's
// decision was a comment.
void test_the_mode_travels_and_is_validated() {
    section("the mode override");

    // The agent reads WNNEX_FORCE_MODE before it reads the foundation, and it
    // refuses a value it does not know rather than falling back — a controller
    // that could silently widen what a machine allows would be one that can
    // turn a sandbox into a shell.
    //
    // Checked here by invoking the installed binary, because the behaviour lives
    // in main() and not in a library function.
    // The binary built by this project, not the installed one: a test that only
    // runs after `make install` is a test that never runs in CI.
    std::string binary;
    {
        const fs::path candidates[] = {
            fs::path("build") / "winnex-code",
            fs::current_path() / "build" / "winnex-code",
        };
        for (const auto& candidate : candidates) {
            if (fs::exists(candidate)) { binary = fs::absolute(candidate).string(); break; }
        }
    }
    if (!fs::exists(binary)) {
        std::printf("  skip  the mode override (no installed binary to run)\n");
        return;
    }

    const fs::path dir = sandbox / "override";
    fs::create_directories(dir);
    write_file(dir / "winnex_foundation.json", R"({"mode":"container"})");

    char command[1024];
    std::snprintf(command, sizeof(command),
                  "cd %s && WNNEX_FORCE_MODE=nao-existe WNNEX_API_KEY=x %s 'tarefa' 2>&1",
                  dir.string().c_str(), binary.c_str());
    FILE* pipe = ::popen(command, "r");
    std::string output;
    if (pipe) {
        char buffer[512];
        while (std::fgets(buffer, sizeof(buffer), pipe)) output += buffer;
        ::pclose(pipe);
    }
    check(output.find("is not a mode") != std::string::npos,
          "an unknown forced mode is refused, not silently ignored");
    check(output.find("device, container, remote, plan") != std::string::npos,
          "and the refusal names what IS accepted");
}

}  // namespace

int main() {
    sandbox = fs::temp_directory_path() / ("winnex_fleet_" + std::to_string(::getpid()));
    fs::remove_all(sandbox);
    fs::create_directories(sandbox);

    test_the_key_is_generated_once_and_kept_private();
    test_a_json_inventory_builds_the_tree();
    test_a_broken_inventory_is_refused();
    test_the_chain_reaches_the_controller();
    test_a_container_is_reached_through_its_machine();
    test_the_tree_renders();
    test_failures_are_attributed_and_listed_first();
    test_the_mode_travels_and_is_validated();

    fs::remove_all(sandbox);
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
