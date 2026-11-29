// stick_stub.cpp — the stick builder when its source was not copied.
//
// See the CMakeLists comment: this exists so `winnex-code stick ...` answers
// "not built in" instead of the whole binary failing to link.

#include "winnex/stick.hpp"

#include <cstdio>

namespace winnex {

int winnex_stick_main(int, char**) {
    std::fprintf(stderr,
                 "winnex-code: the stick builder is not in this binary.\n"
                 "It needs tools/winnex_stick.cpp at build time (and docker,\n"
                 "cpio, mksquashfs and grub-mkstandalone on the machine that builds).\n");
    return 2;
}

}  // namespace winnex
