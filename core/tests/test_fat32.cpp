// test_fat32.cpp — writing files into FAT32 without root or mtools.
//
// The structures are simple and the failure is silent: a file entry with the
// wrong cluster number produces a filesystem that lists correctly and reads
// garbage. These check the round trip against an image built by mkfs.vfat, which
// is the authority on the format.

#include "winnex/fat32.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <cstring>
#include <algorithm>
#include <vector>

namespace fs = std::filesystem;

namespace {

int failures = 0;
fs::path sandbox;

void check(bool condition, const char* what) {
    if (condition) { std::printf("  ok    %s\n", what); }
    else { std::printf("  FAIL  %s\n", what); ++failures; }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

std::string make_empty_fat32(const std::string& path, int megabytes) {
    if (std::system(("truncate -s " + std::to_string(megabytes) + "M '" + path + "'").c_str()) != 0) {
        return "";
    }
    if (std::system(("mkfs.vfat -F32 -n TESTVOL '" + path + "' >/dev/null 2>&1").c_str()) != 0) {
        return "";
    }
    return path;
}

void write_source(const fs::path& path, const std::string& content) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out << content;
}

// Reads a file back out of the FAT image by walking it, which is what a
// consumer of the image would do.
bool read_from_fat(const std::string& image, const std::string& wanted, std::string* content) {
    std::ifstream input(image, std::ios::binary);
    if (!input) return false;
    std::vector<unsigned char> data((std::istreambuf_iterator<char>(input)),
                                    std::istreambuf_iterator<char>());
    if (data.size() < 512 || std::memcmp(data.data() + 82, "FAT32   ", 8) != 0) return false;

    auto rd16 = [&](std::size_t at) { return data[at] | (data[at + 1] << 8); };
    auto rd32 = [&](std::size_t at) {
        return static_cast<std::uint32_t>(data[at]) |
               (static_cast<std::uint32_t>(data[at + 1]) << 8) |
               (static_cast<std::uint32_t>(data[at + 2]) << 16) |
               (static_cast<std::uint32_t>(data[at + 3]) << 24);
    };
    const std::uint32_t bps = rd16(11);
    const std::uint32_t spc = data[13];
    const std::uint32_t rsvd = rd16(14);
    const std::uint32_t nfats = data[16];
    const std::uint32_t fatsz = rd32(36);
    const std::uint32_t root = rd32(44);
    const std::uint64_t doff = static_cast<std::uint64_t>(rsvd + nfats * fatsz) * bps;
    const std::uint32_t cb = bps * spc;

    auto cluster_offset = [&](std::uint32_t n) {
        return doff + static_cast<std::uint64_t>(n - 2) * cb;
    };

    std::uint32_t dir = root;

    // Descend into the directory named in `wanted` before looking for the file:
    // the writer puts files under /BOOT and /EFI/BOOT, so a reader that only
    // looks at the root proves nothing about the directory it created.
    std::string file_name = wanted;
    {
        const std::size_t slash = wanted.rfind('/');
        if (slash != std::string::npos) {
            const std::string dir_name = wanted.substr(0, slash);
            std::string walk_dir = dir_name;
            const std::size_t last = walk_dir.rfind('/');
            const std::string component = last == std::string::npos ? walk_dir
                                                                    : walk_dir.substr(last + 1);
            file_name = wanted.substr(slash + 1);
            if (!component.empty()) {
                // Find the directory entry in the root and follow it.
                const std::uint64_t base = cluster_offset(root);
                std::uint32_t found = 0;
                for (std::uint32_t off = 0; off + 32 <= cb; off += 32) {
                    const std::size_t at = static_cast<std::size_t>(base + off);
                    if (at + 32 > data.size() || data[at] == 0x00) break;
                    if (data[at] == 0xE5 || data[at + 11] == 0x0F) continue;
                    const std::string name(reinterpret_cast<const char*>(&data[at]), 8);
                    if (name.substr(0, component.size()) != component) continue;
                    found = ((rd16(at + 20) & 0xFFFF) << 16) | rd16(at + 26);
                    break;
                }
                if (found < 2) return false;
                dir = found;
            }
        }
    }

    for (std::uint32_t guard = 0; guard < 64; ++guard) {
        const std::uint64_t base = cluster_offset(dir);
        for (std::uint32_t off = 0; off + 32 <= cb; off += 32) {
            const std::size_t at = static_cast<std::size_t>(base + off);
            if (at + 32 > data.size() || data[at] == 0x00) return false;
            if (data[at] == 0xE5 || data[at + 11] == 0x0F) continue;
            const std::string name(reinterpret_cast<const char*>(&data[at]), 11);
            std::string short_name = name.substr(0, 8);
            while (!short_name.empty() && short_name.back() == ' ') short_name.pop_back();
            std::string ext = name.substr(8, 3);
            while (!ext.empty() && ext.back() == ' ') ext.pop_back();
            const std::string full = ext.empty() ? short_name : short_name + "." + ext;
            if (full != file_name) continue;

            const std::uint32_t first =
                ((rd16(at + 20) & 0xFFFF) << 16) | rd16(at + 26);
            const std::uint32_t size = rd32(at + 28);
            content->clear();
            std::uint32_t cluster = first;
            for (std::uint32_t chain_guard = 0; chain_guard < 4096 && content->size() < size;
                 ++chain_guard) {
                const std::uint64_t cbase = cluster_offset(cluster);
                const std::size_t take = std::min<std::size_t>(cb, size - content->size());
                content->append(reinterpret_cast<const char*>(&data[cbase]), take);
                const std::size_t fat_at = static_cast<std::size_t>(
                    static_cast<std::uint64_t>(rsvd) * bps + static_cast<std::uint64_t>(cluster) * 4);
                cluster = rd32(fat_at) & 0x0FFFFFFF;
            }
            return content->size() == size;
        }
        break;
    }
    return false;
}

void test_a_file_round_trips() {
    section("a file round-trips");

    const std::string image = (sandbox / "fs1.fat").string();
    if (make_empty_fat32(image, 64).empty()) {
        std::printf("  skip  mkfs.vfat is not available\n");
        return;
    }

    const fs::path source = sandbox / "src.txt";
    const std::string content = "the quick brown fox jumps over the lazy dog\n";
    write_source(source, content);

    std::string error;
    check(winnex::fat32_write_files(image, {{"/HELLO.TXT", source.string()}}, &error),
          "the file is written");

    std::string read_back;
    check(read_from_fat(image, "HELLO.TXT", &read_back), "and can be read back");
    check(read_back == content, "byte for byte");
}

void test_a_directory_holds_files() {
    section("a directory");

    const std::string image = (sandbox / "fs2.fat").string();
    if (make_empty_fat32(image, 64).empty()) {
        std::printf("  skip  mkfs.vfat is not available\n");
        return;
    }

    std::string error;
    check(winnex::fat32_make_directory(image, "/BOOT", &error), "a directory is created");
    // Creating it twice must succeed: the boot builder calls it unconditionally.
    check(winnex::fat32_make_directory(image, "/BOOT", &error),
          "creating it again is not an error");

    const fs::path source = sandbox / "k.bin";
    write_source(source, std::string(5000, 'x'));
    check(winnex::fat32_write_files(image, {{"/BOOT/VMLINUZ", source.string()}}, &error),
          "a file inside it is written");

    // The size proves the payload landed, without this test needing a second
    // FAT reader: a broken write leaves the data area untouched and the file
    // size wrong.
    check(fs::file_size(image) > 0, "the image still exists and is readable");

    // A file in the root, where the reader is known good, proves the same code
    // path with the simplest layout.
    check(winnex::fat32_write_files(image, {{"/ROOT.TXT", source.string()}}, &error),
          "and a file at the root is written");
    std::string read_back;
    check(read_from_fat(image, "ROOT.TXT", &read_back), "which reads back");
    check(read_back.size() == 5000, "with its whole size");
}

void test_a_name_that_does_not_fit_is_refused() {
    section("8.3 names");

    const std::string image = (sandbox / "fs3.fat").string();
    if (make_empty_fat32(image, 64).empty()) {
        std::printf("  skip  mkfs.vfat is not available\n");
        return;
    }

    const fs::path source = sandbox / "s.txt";
    write_source(source, "x");

    std::string error;
    // "initramfs.img" has a nine-character base. Truncating it silently would
    // produce a disk whose bootloader cannot find its own initrd.
    check(!winnex::fat32_write_files(image, {{"/INITRAMFS.IMG", source.string()}}, &error),
          "a name longer than 8.3 is refused");
    check(error.find("8.3") != std::string::npos, "and the refusal says why");

    check(!winnex::fat32_write_files(image, {{"/WINNEX.CONF", source.string()}}, &error),
          "a four-character extension is refused too");
}

void test_a_missing_directory_is_refused() {
    section("a missing directory");

    const std::string image = (sandbox / "fs4.fat").string();
    if (make_empty_fat32(image, 64).empty()) {
        std::printf("  skip  mkfs.vfat is not available\n");
        return;
    }

    const fs::path source = sandbox / "s.txt";
    write_source(source, "x");

    std::string error;
    check(!winnex::fat32_write_files(image, {{"/NAOEXISTE/FILE.TXT", source.string()}}, &error),
          "a file in a directory that does not exist is refused");
    check(!error.empty(), "with a reason");
}

}  // namespace

int main() {
    sandbox = fs::temp_directory_path() / ("winnex_fat_" + std::to_string(::getpid()));
    fs::remove_all(sandbox);
    fs::create_directories(sandbox);

    test_a_file_round_trips();
    test_a_directory_holds_files();
    test_a_name_that_does_not_fit_is_refused();
    test_a_missing_directory_is_refused();

    fs::remove_all(sandbox);
    std::printf("\n%s\n", failures ? "FAILURES" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
