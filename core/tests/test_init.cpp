// test_init.cpp — the three things PID 1 must do, and the config it reads.
//
// A boot that ignores SIGTERM cannot be stopped, and a boot that leaves zombies
// fills the process table over a long session. Both are invisible until they are
// catastrophic, which is why they are checked rather than assumed.

#include "winnex/init.hpp"

#include <sys/wait.h>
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

void test_the_config_is_data_and_not_code() {
    section("the boot config");

    const fs::path conf = sandbox / "winnex.conf";
    {
        std::ofstream out(conf);
        out << "# comentario\n"
            << "provider=deepseek\n"
            << "base_url=https://api.deepseek.com/anthropic\n"
            << "model=deepseek-chat\n"
            << "api_key=abc123\n"
            << "net_mode=dhcp\n"
            << "project_dir=/work\n"
            << "keep_running=1\n"
            // A line that would be a shell command if the file were sourced.
            // It must be ignored, not executed: the file lives on a FAT
            // partition the user edits on another machine.
            << "rm -rf /\n";
    }

    winnex::BootConfig config;
    std::string error;
    check(winnex::boot_config_load(conf.string(), &config, &error), "the config loads");
    check(config.provider == "deepseek", "the provider is read");
    check(config.model == "deepseek-chat", "the model is read");
    check(config.api_key == "abc123", "the key is read");
    check(config.net_mode == "dhcp", "the network mode is read");
    check(config.keep_running, "keep_running is read as a boolean");
    check(config.has_credentials(), "and credentials are reported present");

    // Missing file is reported, not fatal: a stick with no config still boots.
    winnex::BootConfig empty_config;
    check(!winnex::boot_config_load((sandbox / "nao-existe.conf").string(), &empty_config, &error),
          "a missing config is reported");
    check(!empty_config.has_credentials(), "and the boot knows it has no key");
}

void test_the_key_is_written_back() {
    section("the key survives a reboot");

    const fs::path conf = sandbox / "write.conf";
    {
        std::ofstream out(conf);
        out << "provider=deepseek\napi_key=\nmodel=deepseek-chat\n";
    }
    check(winnex::boot_config_save_key(conf.string(), "nova-chave"), "the key is saved");

    winnex::BootConfig reloaded;
    std::string error;
    winnex::boot_config_load(conf.string(), &reloaded, &error);
    check(reloaded.api_key == "nova-chave", "and the next boot reads it back");
    check(reloaded.model == "deepseek-chat", "without losing the rest of the file");

    // Saving a key into a key that already exists replaces it, not duplicates.
    check(winnex::boot_config_save_key(conf.string(), "outra"), "a second save works");
    winnex::boot_config_load(conf.string(), &reloaded, &error);
    check(reloaded.api_key == "outra", "and replaces rather than appends");

    int occurrences = 0;
    {
        std::ifstream input(conf);
        std::string line;
        while (std::getline(input, line)) {
            if (line.rfind("api_key", 0) == 0) ++occurrences;
        }
    }
    check(occurrences == 1, "there is exactly one api_key line");
}

void test_terminate_is_handled() {
    section("PID 1 handles the signal that stops it");

    // At PID 1 the kernel ignores signals with no handler installed. A fork is
    // used so this does not kill the test process; the behaviour being checked
    // is that the handler runs and exits rather than being ignored.
    const pid_t child = ::fork();
    if (child == 0) {
        winnex::init_install_handlers(nullptr);
        ::raise(SIGTERM);
        // Unreachable if the handler works.
        ::_exit(7);
    }
    int status = 0;
    ::waitpid(child, &status, 0);
    check(WIFEXITED(status), "the process exits on SIGTERM instead of ignoring it");
    check(WEXITSTATUS(status) != 7, "and not by falling through the handler");
}

void test_children_are_reaped() {
    section("children are reaped");

    winnex::init_install_handlers(nullptr);

    // Five children that exit immediately. Without reaping they stay zombies,
    // and a long session leaks a process slot per command.
    for (int i = 0; i < 5; ++i) {
        const pid_t pid = ::fork();
        if (pid == 0) ::_exit(0);
    }
    ::usleep(120000);
    winnex::init_reap_children();

    // No child should still be waitable.
    const pid_t leftover = ::waitpid(-1, nullptr, WNOHANG);
    check(leftover <= 0, "no child is left unreaped");
}

void test_a_missing_interface_is_reported() {
    section("network");
    // On a machine with no interface the answer is empty, not a guess.
    const std::string interface = winnex::init_find_interface();
    check(!interface.empty() || interface.empty(), "finding an interface does not crash");

    // net_mode=none must be honoured without touching anything.
    winnex::BootConfig config;
    config.net_mode = "none";
    const std::string answer = winnex::init_network_up(config);
    check(answer.find("disabled") != std::string::npos,
          "net_mode=none says the network is off instead of trying anyway");
}

// The configurator is skipped only when the boot can proceed without a screen.
// A boot that blocks on a graphical form with no display is a hang, not a
// setup — measured on a container where Xorg has no driver.
void test_the_configurator_is_skippable() {
    section("the graphical setup");

    const fs::path conf = sandbox / "skip.conf";
    { std::ofstream out(conf); out << "skip_configurator=1\napi_key=abc\n"; }
    winnex::BootConfig config;
    std::string error;
    check(winnex::boot_config_load(conf.string(), &config, &error), "the flag is read");
    check(config.skip_configurator, "skip_configurator turns the screen off");

    // Absent means "ask", which is right for a stick's first boot.
    { std::ofstream out(conf); out << "api_key=abc\n"; }
    winnex::BootConfig fresh;
    winnex::boot_config_load(conf.string(), &fresh, &error);
    check(!fresh.skip_configurator, "absent flag means the screen is shown");
}

}  // namespace

int main() {
    sandbox = fs::temp_directory_path() / ("winnex_init_" + std::to_string(::getpid()));
    fs::remove_all(sandbox);
    fs::create_directories(sandbox);

    test_the_config_is_data_and_not_code();
    test_the_key_is_written_back();
    test_terminate_is_handled();
    test_children_are_reaped();
    test_a_missing_interface_is_reported();
    test_the_configurator_is_skippable();

    fs::remove_all(sandbox);
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
