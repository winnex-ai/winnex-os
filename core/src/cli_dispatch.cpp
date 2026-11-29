// cli_dispatch.cpp — the subcommands: key, license, provider, fleet, stick.
//
// WHY THIS FILE EXISTS
// --------------------
// Measured 2026-11-19: these 450 lines lived inside `main()`, next to the agent
// loop, the boot and interactive mode. Nothing here is about running a task: it
// is about configuring a credential, reading the licence, listing providers,
// operating another machine, and building a boot stick. They are five programs
// that share one binary, and they sat in the middle of the sixth.
//
// THE CONTRACT: a subcommand is recognised ONLY as the first argument and ONLY
// when it is a known word, so `winnex-code "create a file"` stays a task. The
// classification happens in `cli_options.cpp`, so the grammar has one owner;
// this file receives the decision already made.
//
// RETURNS: -1 when the subcommand does NOT apply (the caller continues with the
// task) and the exit code when it ran. The -1 is what lets `main.cpp` hold no
// copy of this list at all.
#include "winnex/cli_options.hpp"

// The system includes `main.cpp` carried at the top and this file inherited
// with the block. They live here, not in `cli_options.hpp`, because they are
// THIS file's dependencies: the grammar header does not need `sys/stat.h` to
// declare a struct.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "winnex/client.hpp"
#include "winnex/credentials.hpp"
#include "winnex/fleet.hpp"
#include "winnex/license.hpp"
#include "winnex/providers.hpp"
#include "winnex/stick.hpp"

namespace winnex {
namespace {

int dispatch_subcommands(int argc, char** argv) {
    // THE GUARD `if (argc >= 2)` USED TO PROVIDE, and that has to keep
    // existing: without it, `winnex-code` with no arguments reads `argv[1]`,
    // which is the null terminator. Inside the original `main()` that was
    // impossible because the block only ran with argc >= 2; as a function, the
    // precondition has to be written down.
    if (argc < 2 || argv == nullptr) {
        return -1;
    }
    const std::string first = argv[1];

    if (first == "key" || first == "credentials") {
        // `winnex-code key <key>` sets the credential; `winnex-code key`
        // shows what is set, with the key masked. No provider is named:
        // the file holds a key, an endpoint and a model, and the same
        // command works for any endpoint that speaks the protocol.
        const std::string path = winnex::credentials_path();
        winnex::Credentials current;
        std::string credential_error;
        if (!winnex::credentials_load(path, &current, &credential_error)) {
            std::fprintf(stderr, "error: %s\n", credential_error.c_str());
            return 2;
        }

        // --clear removes the file.
        if (argc >= 3 && std::string(argv[2]) == "--clear") {
            if (!winnex::credentials_clear(path, &credential_error)) {
                std::fprintf(stderr, "%s\n", credential_error.c_str());
                return 1;
            }
            std::printf("removed %s\n", path.c_str());
            return 0;
        }

        // --provider takes the endpoint and the model from providers.json.
        // One choice instead of three commands, and the values come from the
        // file a user can edit.
        if (argc >= 4 && std::string(argv[2]) == "--provider") {
            std::vector<winnex::Provider> providers;
            std::string default_id;
            std::string list_error;
            const std::string list_path = winnex::providers_path();
            winnex::providers_load(list_path, &providers, &default_id, &list_error);

            const winnex::Provider* chosen = winnex::provider_find(providers, argv[3]);
            if (chosen == nullptr) {
                std::fprintf(stderr, "error: no provider \"%s\" in %s\n\n", argv[3],
                             list_path.c_str());
                std::fprintf(stderr, "%s", winnex::render_provider_menu(providers).c_str());
                return 2;
            }
            // A provider whose protocol this build does not speak is refused
            // here, where the reason is visible, instead of at the first
            // request where it arrives as an authentication failure.
            if (chosen->protocol != "anthropic") {
                std::fprintf(stderr,
                             "error: %s speaks the \"%s\" protocol, and this build only "
                             "speaks \"anthropic\" (POST /v1/messages).\n"
                             "The entry is in the list so the list can describe it; "
                             "choosing it would configure a key against a wire format "
                             "nothing here sends.\n",
                             chosen->name.c_str(), chosen->protocol.c_str());
                return 2;
            }

            if (!winnex::credentials_set(path, "base_url", chosen->base_url, &credential_error)) {
                std::fprintf(stderr, "error: %s\n", credential_error.c_str());
                return 2;
            }
            if (!chosen->model.empty()) {
                winnex::credentials_set(path, "model", chosen->model, &credential_error);
            }
            winnex::credentials_load(path, &current, &credential_error);
            std::printf("provider set to %s\n%s", chosen->name.c_str(),
                        winnex::render_credentials(current, path).c_str());
            if (current.api_key.empty()) {
                std::printf("\n  no key yet. Set one with:\n"
                            "      winnex-code key <api-key>\n");
            }
            return 0;
        }

        // --endpoint and --model set the other two parts.
        if (argc >= 4 && std::string(argv[2]) == "--endpoint") {
            if (!winnex::credentials_set(path, "base_url", argv[3], &credential_error)) {
                std::fprintf(stderr, "error: %s\n", credential_error.c_str());
                return 2;
            }
            std::printf("endpoint set to %s in %s\n", argv[3], path.c_str());
            return 0;
        }
        if (argc >= 4 && std::string(argv[2]) == "--model") {
            if (!winnex::credentials_set(path, "model", argv[3], &credential_error)) {
                std::fprintf(stderr, "error: %s\n", credential_error.c_str());
                return 2;
            }
            std::printf("model set to %s in %s\n", argv[3], path.c_str());
            return 0;
        }

        // `winnex-code key <value>` stores it.
        if (argc >= 3) {
            const std::string key_value = argv[2];
            if (key_value.rfind("--", 0) == 0) {
                std::fprintf(stderr,
                             "error: unknown option %s\n"
                             "usage: winnex-code key <api-key>\n"
                             "       winnex-code key --endpoint <url>\n"
                             "       winnex-code key --model <name>\n"
                             "       winnex-code key --clear\n",
                             key_value.c_str());
                return 2;
            }
            if (!winnex::credentials_set(path, "api_key", key_value, &credential_error)) {
                std::fprintf(stderr, "error: %s\n", credential_error.c_str());
                return 2;
            }
            winnex::credentials_load(path, &current, &credential_error);
            std::printf("key stored.\n%s", winnex::render_credentials(current, path).c_str());
            return 0;
        }

        // `winnex-code key` alone reports.
        std::printf("credentials\n%s", winnex::render_credentials(current, path).c_str());
        if (current.api_key.empty()) {
            std::printf("\n  no key yet. Set one with:\n"
                        "      winnex-code key <api-key>\n");
        }
        return 0;
    }

    if (first == "license" || first == "licence") {
        // The entitlement. Verifying it needs no network: the document is
        // signed by a key only winnex.ai holds, and this build carries the
        // public half.
        winnex::License licence;
        const std::string path = winnex::license_source();

        if (argc >= 3 && std::string(argv[2]) == "--status") {
            const auto status = winnex::license_check(&licence);
            std::printf("  status  : %s\n", winnex::license_status_name(status));
            if (status == winnex::LicenseStatus::Valid && !licence.subject.empty()) {
                std::printf("  subject : %s\n", licence.subject.c_str());
                std::printf("  plan    : %s\n", licence.plan.c_str());
                if (licence.expires != 0) {
                    const std::time_t when = static_cast<std::time_t>(licence.expires);
                    char buffer[32] = {0};
                    std::strftime(buffer, sizeof(buffer), "%Y-%m-%d", std::gmtime(&when));
                    std::printf("  expires : %s\n", buffer);
                } else {
                    std::printf("  expires : never\n");
                }
            }
            const std::string message = winnex::license_message(status, licence);
            if (!message.empty()) std::printf("\n%s\n", message.c_str());
            return status == winnex::LicenseStatus::Valid ? 0 : 1;
        }

        // `licence <token>` installs it. Verified BEFORE it is written: a
        // token that does not verify is refused at the door, not stored to
        // fail on the next run where the cause is three steps away.
        if (argc >= 3) {
            const std::string token = argv[2];
            const auto status =
                winnex::license_verify(token, winnex::license_public_key(), &licence);
            if (status != winnex::LicenseStatus::Valid) {
                std::fprintf(stderr, "%s\n",
                             winnex::license_message(status, licence).c_str());
                return 1;
            }

            std::error_code ec;
            const std::filesystem::path file(path);
            std::filesystem::create_directories(file.parent_path(), ec);
            std::ofstream out(path, std::ios::trunc);
            if (!out) {
                std::fprintf(stderr, "error: cannot write %s\n", path.c_str());
                return 2;
            }
            out << token << "\n";
            ::chmod(path.c_str(), S_IRUSR | S_IWUSR);
            std::printf("licence stored for \"%s\" (%s), expires %s\n",
                        licence.subject.c_str(), licence.plan.c_str(),
                        licence.expires == 0 ? "never" : "on a date");
            return 0;
        }

        // `licence` alone reports, in the same shape as `key`.
        const auto status = winnex::license_check(&licence);
        std::printf("licence\n  file    : %s\n  status  : %s\n", path.c_str(),
                    winnex::license_status_name(status));
        if (status == winnex::LicenseStatus::Valid && !licence.plan.empty()) {
            std::printf("  plan    : %s\n  subject : %s\n", licence.plan.c_str(),
                        licence.subject.c_str());
        }
        const std::string message = winnex::license_message(status, licence);
        if (!message.empty()) std::printf("\n%s\n", message.c_str());
        return status == winnex::LicenseStatus::Valid ? 0 : 1;
    }

    if (first == "provider" || first == "providers") {
        // The list of known endpoints, from providers.json. Editing that
        // file is how a user adds one or moves an existing one — nothing in
        // the binary hard-codes an endpoint.
        std::vector<winnex::Provider> providers;
        std::string default_id;
        std::string list_error;
        const std::string path = winnex::providers_path();
        if (!winnex::providers_load(path, &providers, &default_id, &list_error) &&
            !list_error.empty()) {
            std::fprintf(stderr, "note: %s\n", list_error.c_str());
        }

        if (argc < 3) {
            std::printf("providers (%s)\n\n%s", path.c_str(),
                        winnex::render_provider_menu(providers).c_str());
            std::printf("\n  default: %s\n", default_id.c_str());
            std::printf("  choose one with:  winnex-code key --provider <id>\n");
            std::printf("  edit the list at: %s\n", path.c_str());
            return 0;
        }

        // `provider <id>` shows one, with everything the file says about it.
        const std::string wanted = argv[2];
        const winnex::Provider* provider = winnex::provider_find(providers, wanted);
        if (provider == nullptr) {
            std::fprintf(stderr, "error: no provider \"%s\" in %s\n", wanted.c_str(),
                         path.c_str());
            std::printf("%s", winnex::render_provider_menu(providers).c_str());
            return 2;
        }
        std::printf("  id       : %s\n", provider->id.c_str());
        std::printf("  name     : %s\n", provider->name.c_str());
        std::printf("  protocol : %s%s\n", provider->protocol.c_str(),
                    provider->protocol == "anthropic" ? " (implemented)" : " (NOT implemented)");
        std::printf("  endpoint : %s\n", provider->base_url.c_str());
        std::printf("  model    : %s\n",
                    provider->model.empty() ? "(whatever the endpoint serves)"
                                            : provider->model.c_str());
        if (!provider->key_prefix.empty()) {
            std::printf("  key looks like: %s...\n", provider->key_prefix.c_str());
        }
        std::printf("\n  use it:  winnex-code key --provider %s\n", provider->id.c_str());
        return 0;
    }

    if (first == "fleet" || first == "machine") {
        // The control plane. One key, one inventory, one command applied to
        // every machine — the properties that make a fleet of a thousand
        // work rather than a loop that hopes.
        //
        //   winnex-code fleet init                 generate/show the controller key
        //   winnex-code fleet trust <host>         install the key on a machine
        //   winnex-code fleet list <file>          what the inventory says
        //   winnex-code fleet run <file> <cmd>     run a command everywhere
        //   winnex-code fleet agent <file> <task>  run the agent everywhere
        const std::string action = argc >= 3 ? argv[2] : "";

        // The key lives beside the credentials, under the controller's own
        // home: it is the one secret the whole fleet trusts, and it must not
        // be in a project directory that gets committed.
        std::error_code ec;
        const std::string key_dir =
            (std::filesystem::path(winnex::credentials_path()).parent_path() / "fleet").string();

        winnex::ControllerKey key;
        std::string fleet_error;
        if (!winnex::controller_key_ensure(key_dir, &key, &fleet_error)) {
            std::fprintf(stderr, "error: %s\n", fleet_error.c_str());
            return 2;
        }

        if (action.empty() || action == "init" || action == "key") {
            std::printf("controller key\n  private : %s\n  public  : %s\n\n",
                        key.private_path.c_str(), key.public_path.c_str());
            std::string public_line;
            if (winnex::controller_key_public(key, &public_line, &fleet_error)) {
                // Printed only on request: the public key is not secret, but
                // it is long enough to be noise in a normal run.
                if (action == "key") std::printf("%s\n", public_line.c_str());
            }
            if (key.created) {
                std::printf("  created now. Install it on a machine with:\n"
                            "      winnex-code fleet trust <user@host>\n");
            } else {
                std::printf("  install it on a machine with:\n"
                            "      winnex-code fleet trust <user@host>\n");
            }
            return 0;
        }

        if (action == "trust") {
            if (argc < 4) {
                std::fprintf(stderr, "usage: winnex-code fleet trust <user@host>\n");
                return 2;
            }
            winnex::Instance machine;
            machine.host = argv[3];
            machine.name = argv[3];
            machine.kind = winnex::InstanceKind::Machine;
            if (!winnex::machine_trust(machine, key, &fleet_error)) {
                std::fprintf(stderr, "error: %s\n", fleet_error.c_str());
                return 1;
            }
            std::printf("key installed on %s\n", machine.host.c_str());
            return 0;
        }

        if (action == "list" || action == "tree" || action == "run" || action == "agent") {
            if (argc < 4) {
                std::fprintf(stderr, "usage: winnex-code fleet %s <inventory-file>%s\n",
                             action.c_str(),
                             action == "list" ? "" : " <command|task>");
                return 2;
            }
            std::vector<winnex::Instance> machines;
            if (!winnex::fleet_load(argv[3], &machines, &fleet_error)) {
                std::fprintf(stderr, "error: %s\n", fleet_error.c_str());
                return 2;
            }

            if (action == "list" || action == "tree") {
                std::printf("%zu instance(s)\n%s", machines.size(),
                            winnex::render_fleet_tree(machines).c_str());
                return 0;
            }

            if (argc < 5) {
                std::fprintf(stderr, "error: nothing to run\n");
                return 2;
            }

            // Targets: every instance in the inventory unless one was
            // named. A container is a target in its own right — running on
            // it composes ssh to its machine and docker exec inside.
            std::vector<const winnex::Instance*> targets;
            if (argc >= 6) {
                const winnex::Instance* one = winnex::fleet_find(machines, argv[5]);
                if (one == nullptr) {
                    std::fprintf(stderr, "error: no instance named \"%s\"\n", argv[5]);
                    return 2;
                }
                targets.push_back(one);
            } else {
                // Addresses into the vector, not into a copy: iterating by
                // const reference over a vector and taking &instance is
                // correct only because machines is not modified here — a
                // range-for over a COPY would hand out pointers into a
                // destroyed temporary, which failed as "Permission denied"
                // from an ssh launched with an empty host.
                targets.reserve(machines.size());
                for (const auto& instance : machines) targets.push_back(&instance);
            }

            const auto results =
                action == "run"
                    ? winnex::fleet_apply(machines, targets, key, argv[4])
                    : winnex::fleet_run_agent(machines, targets, key, argv[4]);

            std::printf("%s\n", winnex::render_fleet_report(results).c_str());
            std::size_t failed = 0;
            for (const auto& result : results) {
                if (!result.ok) ++failed;
            }
            return failed == 0 ? 0 : 1;
        }

        std::fprintf(stderr,
                     "usage:\n"
                     "  winnex-code fleet init                  the controller key\n"
                     "  winnex-code fleet key                   also prints the public line\n"
                     "  winnex-code fleet trust <user@host>     install the key there\n"
                     "  winnex-code fleet list <file>           the tree the inventory describes\n"
                     "  winnex-code fleet tree <file>           the same, named for what it is\n"
                     "  winnex-code fleet run <file> <command>  run a command everywhere\n"
                     "  winnex-code fleet agent <file> <task>   run the agent everywhere\n");
        return 2;
    }

    if (first == "stick") {
        // `winnex-code stick build` → the builder sees argv starting at
        // "build", which is exactly the shape it already understood.
        return winnex::winnex_stick_main(argc - 1, argv + 1);
    }

    if (first == "version" || first == "--version") {
        std::printf("winnex-code %s\n", WINNEX_VERSION);
        return 0;
    }

    if (first == "commands" || first == "help" || first == "--help" || first == "-h") {
        // THE HELP HAS ONE OWNER: `print_usage`, next to the parse.
        //
        // The text that used to live here listed flags the parse did not accept
        // (`--stream`/`--no-stream`) and omitted flags it did (`--plan`,
        // `--settings`). Two lists of one contract always diverge, and the one
        // the user reads is the one that lies.
        winnex::print_usage(argv[0]);
        return 0;
    }

    return -1;
}

}  // namespace

int run_subcommand(int argc, char** argv) {
    return dispatch_subcommands(argc, argv);
}

}  // namespace winnex
