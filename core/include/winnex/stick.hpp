// stick.hpp — the bootable-stick builder, callable from the agent binary.
//
// WHY THIS IS A HEADER AND NOT A SECOND BINARY
// --------------------------------------------
// The user installs one command. `winnex-code stick build` and `winnex-code
// stick write` are what they type; a separate `winnex-stick` binary would mean
// two things to install, two things to keep in step, and a README with two
// install steps.
//
// The arguments are the same ones the standalone binary took, so a script that
// called `winnex-stick build --size 6000` becomes `winnex-code stick build
// --size 6000` and nothing else changes.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_STICK_HPP
#define WINNEX_STICK_HPP

namespace winnex {

// argv[0] is the subcommand ("build", "write", "list", "check"), exactly as the
// standalone binary read it. Returns the process exit code.
int winnex_stick_main(int argc, char** argv);

}  // namespace winnex

#endif  // WINNEX_STICK_HPP
