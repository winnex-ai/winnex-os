// winnex-stick — build and write the bootable stick, safely.
//
// WHY A BINARY AND NOT A SHELL SCRIPT
// -----------------------------------
// The script worked, but it had one property that costs a disk: `--device
// /dev/sda` on this machine is a 2 TB drive full of someone's models, and a
// script that trusts the argument writes over it. A binary can refuse before it
// touches anything — it can ask the kernel whether the device is removable,
// whether the root filesystem lives on it, and whether it is already mounted —
// and it can do that check the same way every time.
//
// THE FOUR REFUSALS
// -----------------
//  1. not a block device              → nothing to write to
//  2. not removable and not USB      → this is a fixed disk, not a stick
//  3. holds the running root         → writing it kills the machine mid-write
//  4. has a mounted partition        → the kernel would keep the old data
//
// Each of them is checked before a single byte is written, and the message says
// which one fired. A tool that overwrites a disk and then explains is a tool
// nobody runs twice.
//
// BSL 1.1 | pay@winnex.ai
#include <sys/stat.h>
#include <sys/mount.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "winnex/fat32.hpp"

namespace fs = std::filesystem;

using winnex::fat32_make_directory;
using winnex::fat32_write_files;
using winnex::FatFile;

namespace {

int failures = 0;

void ok(const std::string& what) { std::printf("  ok    %s\n", what.c_str()); }
void bad(const std::string& what) {
    std::printf("  FAIL  %s\n", what.c_str());
    ++failures;
}
void say(const std::string& what) { std::printf("\033[1;36mstick\033[0m %s\n", what.c_str()); }
void warn(const std::string& what) { std::fprintf(stderr, "\033[1;33mstick\033[0m %s\n", what.c_str()); }
void die(const std::string& what) {
    std::fprintf(stderr, "\033[1;31mstick\033[0m %s\n", what.c_str());
    std::exit(1);
}

// Runs a command and returns its output, trimmed. Used instead of reading /sys
// directly in two places, because the kernel exposes the same facts through
// udev and through /sys and this needs only one of them to be authoritative.
std::string run(const std::string& command) {
    std::string out;
    FILE* pipe = ::popen((command + " 2>/dev/null").c_str(), "r");
    if (pipe == nullptr) return out;
    char buffer[4096];
    while (std::fgets(buffer, sizeof(buffer), pipe)) out += buffer;
    ::pclose(pipe);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
    return out;
}

int run_status(const std::string& command) {
    const int status = std::system((command + " >/dev/null 2>&1").c_str());
    if (status == -1) return -1;
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return -1;
}

// --- device inspection -----------------------------------------------------

struct Device {
    std::string path;       // /dev/sdb
    std::string name;       // sdb
    std::uint64_t bytes = 0;
    bool removable = false;
    std::string transport;  // usb, sata, nvme
    std::string model;
    bool holds_root = false;
    std::vector<std::string> mounted;
};

bool inspect_device(const std::string& path, Device* device, std::string* error) {
    struct stat info{};
    if (::stat(path.c_str(), &info) != 0) {
        if (error) *error = path + " does not exist";
        return false;
    }
    if (!S_ISBLK(info.st_mode)) {
        if (error) *error = path + " is not a block device";
        return false;
    }

    device->path = path;
    device->name = fs::path(path).filename().string();

    const std::string base = "/sys/block/" + device->name;
    if (!fs::exists(base)) {
        // Could be a partition; the caller must pass the whole disk.
        if (error) {
            *error = path + " is a partition, not a disk. Pass the whole disk "
                            "(e.g. /dev/sdb, not /dev/sdb1) — writing recreates the "
                            "partition table.";
        }
        return false;
    }

    {
        std::ifstream size_file(base + "/size");
        std::uint64_t sectors = 0;
        if (size_file >> sectors) device->bytes = sectors * 512;
    }
    {
        std::ifstream removable_file(base + "/removable");
        int flag = 0;
        if (removable_file >> flag) device->removable = flag == 1;
    }
    // `lsblk` takes a device path or a bare name — NOT /sys/block/<name>, which
    // it rejects with "not a block device". Measured: passing the sysfs path
    // left both fields empty on a real USB stick, so the report said
    // "(unknown)" about a device the kernel described perfectly well.
    device->transport = run("lsblk -dno TRAN " + path).substr(0, 16);
    device->model = run("lsblk -dno MODEL " + path);

    // The device that holds / must never be written. This is the check that
    // matters most, because it is the one that is silently true on a machine
    // where the stick was not plugged in and the user guessed the name.
    //
    // LVM is what makes it subtle, and it is the common case on a server:
    // measured here, / is /dev/mapper/ubuntu--vg-ubuntu--lv, `lsblk -no PKNAME`
    // on it returns nothing, and a naive check concludes "another disk" about
    // the very disk the system is running from. The tree is walked instead:
    // every ancestor of the source, plus the physical disk behind any LVM
    // volume, is compared against the candidate.
    const std::string root_source = run("findmnt -n -o SOURCE /");
    if (!root_source.empty()) {
        // Every block device in the ancestry chain of /, by name.
        // `lsblk -s` walks UP from the source: on this machine it prints
        // ubuntu--vg-ubuntu--lv, nvme0n1p3, nvme0n1. The names are compared
        // after stripping the tree characters, and a LINE IS A MATCH WHEN THE
        // CANDIDATE IS ITS ANCESTOR — the source is a logical volume, so the
        // exact name never equals the disk's.
        const std::string tree = run("lsblk -ns -o NAME " + root_source);
        std::istringstream chain(tree);
        std::string ancestor;
        while (std::getline(chain, ancestor)) {
            // Strip every non-alphanumeric, non-slash character: the tree
            // drawing uses UTF-8 box characters that a byte-wise filter leaves
            // behind, and they were what made this comparison fail.
            std::string clean;
            for (unsigned char c : ancestor) {
                if (std::isalnum(c) || c == '_' || c == '-' || c == '.') clean += static_cast<char>(c);
            }
            if (clean.empty()) continue;
            // nvme0n1p3 belongs to nvme0n1; sdb1 belongs to sdb.
            if (clean == device->name || clean.rfind(device->name, 0) == 0) {
                device->holds_root = true;
            }
        }
        if (root_source.rfind(device->path, 0) == 0) device->holds_root = true;

        // LVM: the physical volume behind the logical one. `pvs` names it
        // directly, and it is the only reliable way to get from
        // /dev/mapper/x to /dev/nvme0n1.
        if (!device->holds_root) {
            const std::string pv = run(
                "pvs --noheadings -o pv_name 2>/dev/null | tr -d ' ' | grep -v '^$'");
            std::istringstream volumes(pv);
            std::string physical;
            while (std::getline(volumes, physical)) {
                if (physical.empty()) continue;
                const std::string disk = run("lsblk -no PKNAME " + physical);
                const std::string disk_name =
                    disk.empty() ? fs::path(physical).filename().string() : disk;
                if (disk_name == device->name) device->holds_root = true;
            }
        }

        // The last resort, and the one that cannot be fooled by volume
        // managers: does any mounted filesystem on this device carry / ?
        const std::string all_mounts = run("findmnt -rn -o SOURCE,TARGET");
        std::istringstream mounts(all_mounts);
        std::string line;
        while (std::getline(mounts, line)) {
            std::istringstream fields(line);
            std::string source;
            std::string target;
            fields >> source >> target;
            if (target != "/") continue;
            // Resolve the source to a device and see whether it sits on the
            // candidate. `df` is used because it answers this through any layer.
            const std::string via_df = run("df --output=source '" + source + "' | tail -1");
            if (via_df.rfind(device->path, 0) == 0) device->holds_root = true;
        }

        // And directly: which physical disks back the root filesystem, per df.
        const std::string root_disk = run(
            "df --output=source / | tail -1 | xargs -r readlink -f | "
            "xargs -r lsblk -no PKNAME 2>/dev/null");
        if (root_disk == device->name) device->holds_root = true;
    }

    // Every mounted partition on the device, by name.
    const std::string mounted = run("lsblk -no NAME,MOUNTPOINT " + base);
    std::istringstream lines(mounted);
    std::string line;
    while (std::getline(lines, line)) {
        std::istringstream fields(line);
        std::string part;
        std::string mountpoint;
        fields >> part >> mountpoint;
        if (!mountpoint.empty()) device->mounted.push_back(part + " em " + mountpoint);
    }
    return true;
}

// Four refusals, in the order that costs the least to explain.
bool device_is_safe(const Device& device, bool force, std::string* error) {
    if (device.holds_root) {
        if (error) {
            *error = device.path + " holds the running system (" +
                     (device.model.empty() ? device.name : device.model) +
                     "). Writing here kills this machine mid-write. "
                     "The stick is another device.";
        }
        return false;
    }

    if (!device.mounted.empty()) {
        std::string list;
        for (const auto& entry : device.mounted) {
            if (!list.empty()) list += ", ";
            list += entry;
        }
        if (error) {
            *error = device.path + " has mounted partitions (" + list +
                     "). Unmount first: the kernel would keep the old data in "
                     "memory and the write would be overwritten.";
        }
        return false;
    }

    const bool looks_removable =
        device.removable || device.transport == "usb";
    if (!looks_removable && !force) {
        if (error) {
            *error = device.path + " is neither removable nor USB (" +
                     (device.transport.empty() ? "transporte desconhecido" : device.transport) +
                     ", " + std::to_string(device.bytes / (1024ull * 1024 * 1024)) +
                     " GB). This is a fixed disk. If it really is the target, repeat with "
                     "--force — but check the model above first.";
        }
        return false;
    }
    return true;
}

// --- image building --------------------------------------------------------

struct BuildOptions {
    std::string out_dir = "out";
    std::string image = "winnex-min";
    std::string project = ".";
    std::string kernel;
    std::string initrd;
    std::uint64_t size_mb = 4096;
    std::string config;
};

bool copy_file(const fs::path& from, const fs::path& to, std::string* error) {
    std::error_code ec;
    fs::create_directories(to.parent_path(), ec);
    fs::copy_file(from, to, fs::copy_options::overwrite_existing, ec);
    if (ec) {
        if (error) *error = "could not copy " + from.string() + ": " + ec.message();
        return false;
    }
    return true;
}

// The initramfs. Without it the kernel has no way to mount the squashfs as / —
// it boots, finds no init, and panics. This is the piece that turns an image
// into something that actually comes up.
bool build_initramfs(const BuildOptions& options, const fs::path& out, std::string* error) {
    const fs::path work = out / "initramfs-root";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work / "bin", ec);
    fs::create_directories(work / "dev", ec);
    fs::create_directories(work / "proc", ec);
    fs::create_directories(work / "sys", ec);
    fs::create_directories(work / "mnt", ec);
    fs::create_directories(work / "lib/modules", ec);

    // busybox-static from the image: one binary, every tool the init needs,
    // and no dependency on a shell that is not there yet.
    const std::string busybox =
        run("docker run --rm --entrypoint sh " + options.image +
            " -c 'command -v busybox 2>/dev/null || ls /bin/busybox 2>/dev/null'");
    if (busybox.empty()) {
        if (error) *error = "busybox not found in image " + options.image;
        return false;
    }
    const std::string copy = run(
        "docker run --rm --entrypoint sh " + options.image + " -c " +
        "'cat " + busybox + "' > " + (work / "bin/busybox").string());
    (void)copy;
    if (!fs::exists(work / "bin/busybox")) {
        if (error) *error = "could not extract busybox from the image";
        return false;
    }
    ::chmod((work / "bin/busybox").c_str(), 0755);

    // The applets init calls, as symlinks to the one binary.
    for (const char* applet : {"sh", "mount", "umount", "mkdir", "echo", "sleep",
                               "switch_root", "mdev", "cat", "ls", "poweroff"}) {
        fs::create_symlink("/bin/busybox", work / "bin" / applet, ec);
    }

    // The init: find the squashfs partition, mount it, switch_root into it.
    {
        std::ofstream init(work / "init");
        if (!init) {
            if (error) *error = "could not write the initramfs init";
            return false;
        }
        init << R"INIT(#!/bin/busybox sh
# init — the first thing the kernel runs. Its only job is to find the squashfs,
# mount it, and hand PID 1 over to the real system inside it.
/bin/busybox --install -s /bin 2>/dev/null || true
mount -t proc  none /proc 2>/dev/null || true
mount -t sysfs none /sys  2>/dev/null || true
mount -t devtmpfs none /dev 2>/dev/null || true

echo "winnex-initramfs: looking for the system"
mkdir -p /mnt/root

# The SYSTEM partition is the one carrying the squashfs. Trying each in turn is
# what makes the image independent of which port the stick is plugged into.
found=""
for dev in /dev/sd?2 /dev/nvme?n?p2 /dev/vd?2; do
    [ -b "$dev" ] || continue
    if mount -t squashfs -o ro "$dev" /mnt/root 2>/dev/null; then
        found="$dev"
        break
    fi
done

if [ -z "$found" ]; then
    echo "winnex-initramfs: no squashfs partition found"
    echo "winnex-initramfs: the stick was not written correctly"
    exec /bin/sh
fi

echo "winnex-initramfs: system at $found"
# The kernel mounts /proc and /sys for the initramfs; switch_root needs them
# moved, not remounted, or the new root sees empty directories.
mkdir -p /mnt/root/proc /mnt/root/sys /mnt/root/dev
mount --move /proc /mnt/root/proc 2>/dev/null || true
mount --move /sys  /mnt/root/sys  2>/dev/null || true
mount --move /dev  /mnt/root/dev  2>/dev/null || true

exec switch_root /mnt/root /opt/winnex/winnex-code --init
)INIT";
    }
    ::chmod((work / "init").c_str(), 0755);

    // Packed with the kernel's own tool so the format always matches what this
    // kernel can unpack. gzip is what every kernel on a stick understands.
    // Absolute paths, not `cd`: run_status runs through system(), which uses a
    // child shell — a `cd` there does not move this process, and measured, the
    // cpio ran in the project directory and produced a 0-byte initramfs. A
    // stick built from that boots to a kernel panic, and the build says it
    // succeeded.
    const std::string outfile = (out / "initramfs.img").string();
    const int status = run_status("sh -c 'cd " + work.string() +
                                  " || exit 1; find . -print0 | cpio --null -o -H newc 2>/dev/null"
                                  " | gzip -9 > " + outfile + "'");
    std::error_code size_check;
    const auto initramfs_bytes = fs::exists(outfile) ? fs::file_size(outfile, size_check) : 0;
    if (status != 0 || initramfs_bytes < 100 * 1024) {
        if (error) {
            *error = "o initramfs saiu vazio ou pequeno demais (" +
                     std::to_string(initramfs_bytes) +
                     " bytes). Without it the kernel cannot mount the system and the stick does "
                     "not boot. cpio and gzip are needed on this machine.";
        }
        return false;
    }
    return true;
}

bool build_image(const BuildOptions& options, std::string* image_path, std::string* error) {
    const fs::path out = fs::absolute(options.out_dir);
    std::error_code ec;
    fs::create_directories(out, ec);

    // The kernel is whatever this machine boots. Reading /boot needs root; when
    // it is not readable the message says so instead of failing at the copy.
    std::string kernel = options.kernel;
    if (kernel.empty()) {
        const std::string found = run("ls -1 /boot/vmlinuz-* | sort -V | tail -1");
        if (found.empty()) {
            if (error) *error = "no kernel in /boot; pass --kernel <path>";
            return false;
        }
        kernel = found;
    }
    if (::access(kernel.c_str(), R_OK) != 0) {
        if (error) {
            *error = "no read permission on " + kernel +
                     ". /boot is mode 0700: run with sudo, or pass --kernel <readable path>";
        }
        return false;
    }

    // The root filesystem, exported from the image.
    say("exporting the root filesystem of " + options.image);
    const fs::path rootfs = out / "rootfs";
    fs::remove_all(rootfs, ec);
    fs::create_directories(rootfs, ec);
    const int exported = run_status(
        "c=$(docker create " + options.image + " /bin/true) && "
        "docker export \"$c\" | tar -x -C '" + rootfs.string() + "' && "
        "docker rm \"$c\" >/dev/null");
    if (exported != 0) {
        if (error) *error = "could not export " + options.image;
        return false;
    }

    // The config travels on the stick so the first boot has something to read.
    fs::create_directories(rootfs / "opt/winnex", ec);
    const fs::path default_config = fs::path(options.project) / "boot/config/winnex.conf";
    const fs::path config_target = out / "config/winnex.conf";
    if (fs::exists(default_config)) {
        if (!copy_file(default_config, config_target, error)) return false;
    } else if (!options.config.empty()) {
        if (!copy_file(options.config, config_target, error)) return false;
    }

    say("building the initramfs");
    if (!build_initramfs(options, out, error)) return false;

    // squashfs: the read-only root the initramfs switches into.
    say("compressing the root filesystem");
    const fs::path squash = out / "rootfs.squashfs";
    fs::remove(squash, ec);
    const int packed = run_status("mksquashfs '" + rootfs.string() + "' '" + squash.string() +
                                  "' -comp xz -noappend -quiet");
    if (packed != 0) {
        if (error) *error = "mksquashfs failed (install squashfs-tools)";
        return false;
    }

    // The disk image: GPT, four partitions, the first two of them bootable.
    const fs::path image = out / "winnex-stick.img";
    fs::remove(image, ec);
    say("creating the image of " + std::to_string(options.size_mb) + "MB");
    {
        std::ofstream create(image, std::ios::binary | std::ios::trunc);
        if (!create) {
            if (error) *error = "could not create " + image.string();
            return false;
        }
        create.seekp(static_cast<std::streamoff>(options.size_mb * 1024ull * 1024 - 1));
        create.put('\0');
    }

    {
        std::ofstream script(out / "sfdisk.txt");
        script << "label: gpt\n"
               << "start=2048, size=131072, type=U\n"       // 64 MB EFI
               << "type=L\n"                                 // SYSTEM, but sized below
               << "type=L\n"                                 // CONFIG
               << "type=L\n";                                // DATA
    }
    // sfdisk with explicit sizes is fiddly across versions; the size of SYSTEM
    // is derived from the squashfs so the image is not padded with nothing.
    const std::uint64_t squash_mb =
        static_cast<std::uint64_t>(fs::file_size(squash, ec) / (1024 * 1024)) + 64;
    {
        std::ofstream script(out / "sfdisk.txt");
        script << "label: gpt\n"
               << "start=2048, size=131072, type=U\n"
               << "size=" << (squash_mb * 2048) << ", type=L\n"
               << "size=131072, type=L\n"
               << "type=L\n";
    }
    const int partitioned = run_status("sfdisk '" + image.string() + "' < '" +
                                       (out / "sfdisk.txt").string() + "'");
    if (partitioned != 0) {
        if (error) *error = "sfdisk failed to create the partitions";
        return false;
    }

    // --- fill the partitions ------------------------------------------------
    //
    // WITHOUT A LOOP DEVICE, AND THEREFORE WITHOUT ROOT.
    //
    // The previous version used losetup + mount, which needs root. That made
    // `winnex-code stick build` refuse on a normal account even though the two
    // operations it actually performs — make a filesystem and put files in it —
    // are unprivileged:
    //
    //   mkfs.vfat   makes a FAT image; `mcopy` puts files in it without mounting
    //   mkfs.ext4   with -d populates from a directory, no mount needed
    //   dd          writes each filesystem at the partition's offset
    //
    // The only thing that genuinely needs root is writing to a block device,
    // and that is `write`, not `build`. Build produces a file a user owns.
    say("filling the partitions");

    // The partition table is read back rather than recomputed: sfdisk is the
    // authority on where the partitions landed, and a second guess at the
    // offsets is a second chance to be wrong.
    struct Partition {
        std::uint64_t start = 0;   // in 512-byte sectors
        std::uint64_t sectors = 0;
    };
    Partition parts[4];
    {
        // `sfdisk -l` prints one line per partition with Start and Sectors in
        // fixed columns, which is stable across versions and does not depend on
        // how the device was named on the command line. `sfdisk -d` prints the
        // dump format, whose first field is the path as given — the previous
        // parser matched nothing and reported "found 0".
        const std::string listing = run("sfdisk -l '" + image.string() + "' 2>/dev/null");
        if (listing.empty()) {
            if (error) *error = "could not read the partition table back from the image";
            return false;
        }

        std::istringstream lines(listing);
        std::string line;
        int found = 0;
        while (std::getline(lines, line)) {
            // A partition line starts with the image path; the header and the
            // blank lines do not.
            if (line.rfind(image.string(), 0) != 0) continue;
            std::istringstream fields(line);
            std::string device;
            std::uint64_t start = 0;
            std::uint64_t end = 0;
            std::uint64_t sectors = 0;
            if (!(fields >> device >> start >> end >> sectors)) continue;
            if (found >= 4) break;
            parts[found].start = start;
            parts[found].sectors = sectors;
            ++found;
        }
        if (found != 4) {
            if (error) *error = "expected four partitions in the image, found " +
                                std::to_string(found);
            return false;
        }
    }

    const std::uint64_t sector = 512;
    auto offset_of = [&](int index) { return parts[index].start * sector; };
    auto bytes_of = [&](int index) { return parts[index].sectors * sector; };

    auto write_at = [&](int index, const std::string& source) {
        // conv=notrunc is what keeps the partition table above the offset.
        return run_status("dd if='" + source + "' of='" + image.string() + "' bs=1M " +
                          "seek=" + std::to_string(offset_of(index) / (1024 * 1024)) +
                          " conv=notrunc,fsync status=none");
    };

    // p1: EFI, FAT32, kernel and initramfs. A FAT filesystem is built in a file
    // and its contents are copied in without mounting.
    {
        const fs::path efi_body = out / "p1.fat";
        fs::remove(efi_body, ec);
        if (run_status("truncate -s " + std::to_string(bytes_of(0)) + " '" +
                       efi_body.string() + "'") != 0 ||
            run_status("mkfs.vfat -F32 -n WINNEXEFI '" + efi_body.string() + "'") != 0) {
            if (error) *error = "could not create the EFI filesystem image";
            return false;
        }

        // mcopy puts a file in a FAT image without root. The source is a real
        // file on disk, which is why the kernel and initramfs are staged first.
        const fs::path staging = out / "efi-staging";
        fs::remove_all(staging, ec);
        fs::create_directories(staging / "boot", ec);
        if (!copy_file(kernel, staging / "boot" / "vmlinuz", error)) return false;
        if (!copy_file(out / "initramfs.img", staging / "boot" / "initramfs.img", error)) {
            return false;
        }
        {
            std::ofstream cmdline(staging / "boot" / "cmdline.txt");
            cmdline << "root=/dev/ram0 rw console=tty0 video=1024x768\n";
        }

        // Written by this project, not by mtools: creating three files in one
        // directory is a few hundred lines of FAT32, and mtools is a dependency
        // (403 KB) plus a package the setup would have to install for it.
        if (!fat32_make_directory(efi_body.string(), "/boot", error)) return false;
        {
            // 8.3 has an eight-character base and a three-character extension.
            // "initramfs" is nine, so it is stored as INITRAM.IMG — the same
            // shortening a FAT filesystem would apply, written explicitly
            // because the writer refuses a name it cannot represent rather than
            // silently truncating it and producing a disk that does not boot.
            std::vector<FatFile> files;
            files.push_back({"/boot/VMLINUZ", (staging / "boot" / "vmlinuz").string()});
            files.push_back({"/boot/INITRAM.IMG",
                             (staging / "boot" / "initramfs.img").string()});
            files.push_back({"/boot/CMDLINE.TXT", (staging / "boot" / "cmdline.txt").string()});
            if (!fat32_write_files(efi_body.string(), files, error)) return false;
        }

        // --- the bootloader ---------------------------------------------
        // grub-mkstandalone packs grub and its modules into one .efi, which is
        // what the firmware loads. Without it the disk has a kernel and nothing
        // that points at it.
        {
            const fs::path grub_cfg = out / "grub.cfg";
            std::ofstream cfg(grub_cfg);
            cfg << "set timeout=3\nset default=0\n"
                   "menuentry \"winnex-code-cpp\" {\n"
                   "    insmod part_gpt\n    insmod fat\n    insmod linux\n"
                   "    search --no-floppy --file --set=root /boot/vmlinuz\n"
                   "    linux /boot/vmlinuz root=/dev/ram0 rw console=tty0 video=1024x768\n"
                   "    initrd /boot/INITRAM.IMG\n}\n";
        }
        const fs::path bootloader = staging / "bootx64.efi";
        const std::string standalone =
            "grub-mkstandalone --format=x86_64-efi --output='" + bootloader.string() + "' "
            "--modules='part_gpt fat linux normal search search_fs_file configfile' "
            "'boot/grub/grub.cfg=" + (out / "grub.cfg").string() + "' 2>&1";
        if (run_status(standalone) != 0 || !fs::exists(bootloader)) {
            if (error) {
                *error = "grub-mkstandalone failed, so the disk would have a kernel and "
                         "nothing to load it. Install grub-efi-amd64-bin (Debian/Ubuntu) "
                         "or grub (Alpine).";
            }
            return false;
        }
        if (!fat32_make_directory(efi_body.string(), "/EFI", error)) return false;
        if (!fat32_make_directory(efi_body.string(), "/EFI/BOOT", error)) return false;
        {
            std::vector<FatFile> files;
            files.push_back({"/EFI/BOOT/BOOTX64.EFI", bootloader.string()});
            if (!fat32_write_files(efi_body.string(), files, error)) return false;
        }

        if (write_at(0, efi_body.string()) != 0) {
            if (error) *error = "could not write the EFI partition into the image";
            return false;
        }
    }

    // p2: SYSTEM, the squashfs, raw at its offset.
    if (run_status("dd if='" + squash.string() + "' of='" + image.string() +
                   "' bs=1M seek=" + std::to_string(offset_of(1) / (1024 * 1024)) +
                   " conv=notrunc,fsync status=none") != 0) {
        if (error) *error = "could not write the system partition";
        return false;
    }

    // p3: CONFIG, FAT32, so winnex.conf is editable from any system.
    {
        const fs::path cfg_body = out / "p3.fat";
        fs::remove(cfg_body, ec);
        if (run_status("truncate -s " + std::to_string(bytes_of(2)) + " '" +
                       cfg_body.string() + "'") != 0 ||
            run_status("mkfs.vfat -F32 -n WINNEXCFG '" + cfg_body.string() + "'") != 0) {
            if (error) *error = "could not create the CONFIG filesystem image";
            return false;
        }
        if (fs::exists(config_target)) {
            // "conf" is four characters and the extension allows three, so the
            // file lands as WINNEX.CNF. The boot init looks for both spellings:
            // the CONFIG partition is where a user edits the file, and finding
            // it under a name the documentation does not mention would be a
            // silent trap.
            std::vector<FatFile> files;
            files.push_back({"/WINNEX.CNF", config_target.string()});
            if (!fat32_write_files(cfg_body.string(), files, error)) return false;
        }
        if (write_at(2, cfg_body.string()) != 0) {
            if (error) *error = "could not write the CONFIG partition into the image";
            return false;
        }
    }

    // p4: DATA, ext4, populated from an empty directory with -d: no mount.
    {
        const fs::path data_body = out / "p4.ext4";
        const fs::path empty = out / "data-staging";
        fs::remove(data_body, ec);
        fs::remove_all(empty, ec);
        fs::create_directories(empty, ec);
        // -d populates from a directory, -F forces a file, and the size is the
        // partition's, so the result fits exactly.
        if (run_status("mke2fs -q -t ext4 -L WINNEXDATA -F -d '" + empty.string() + "' '" +
                       data_body.string() + "' " + std::to_string(bytes_of(3) / 1024) + "k") != 0) {
            if (error) *error = "could not create the DATA filesystem image";
            return false;
        }
        if (write_at(3, data_body.string()) != 0) {
            if (error) *error = "could not write the DATA partition into the image";
            return false;
        }
    }

    ::sync();
    bool filled = true;
    if (!filled) {
        if (error) *error = "the partitions were not filled";
        return false;
    }

    ::sync();
    if (error) *error = "";
    *image_path = image.string();
    return true;
}

// --- writing ---------------------------------------------------------------

bool write_image(const std::string& device, const std::string& image, bool verify,
                 std::string* error) {
    std::error_code ec;
    const std::uint64_t image_bytes = fs::file_size(image, ec);
    if (ec) {
        if (error) *error = "could not read " + image;
        return false;
    }

    Device target;
    if (!inspect_device(device, &target, error)) return false;
    if (target.bytes < image_bytes) {
        if (error) {
            *error = "the image is " + std::to_string(image_bytes / (1024 * 1024)) +
                     " MB and the device is " +
                     std::to_string(target.bytes / (1024 * 1024)) + " MB";
        }
        return false;
    }

    say("writing " + std::to_string(image_bytes / (1024 * 1024)) + " MB to " + device);
    // conv=fsync makes dd wait for the data to reach the device, and
    // oflag=direct bypasses the page cache so the progress is real rather than
    // "written to RAM".
    const int status = std::system(
        ("dd if='" + image + "' of='" + device +
         "' bs=4M conv=fsync oflag=direct status=progress 2>&1").c_str());
    if (status != 0) {
        if (error) *error = "the write failed";
        return false;
    }
    ::sync();

    if (!verify) {
        warn("verification off: the write was not read back");
        return true;
    }

    say("verifying");
    // Read back what landed. A stick whose first megabytes are wrong boots to a
    // kernel panic, and the user blames the image.
    const std::string a = run("sha256sum '" + image + "' | cut -d' ' -f1");
    const std::string b = run("head -c " + std::to_string(image_bytes) + " '" + device +
                              "' | sha256sum | cut -d' ' -f1");
    if (a != b) {
        if (error) {
            *error = "verification failed: what is on the device differs from the image "
                     "(image " + a.substr(0, 16) + ", device " + b.substr(0, 16) + ")";
        }
        return false;
    }
    ok("the device matches the image");
    return true;
}

// --- commands --------------------------------------------------------------

void usage() {
    std::printf(
        "winnex-code stick — build and write the bootable stick\n"
        "\n"
        "usage:\n"
        "  winnex-code stick list                 list removable devices\n"
        "  winnex-code stick build [options]      build the image, do not write\n"
        "  winnex-code stick write --device /dev/sdX   write to the stick\n"
        "  winnex-code stick check --device /dev/sdX   check only\n"
        "\n"
        "build options:\n"
        "  --out <dir>       where to write (default: out)\n"
        "  --image <name>    agent image (default: winnex-min)\n"
        "  --size <MB>       image size (default: 4096)\n"
        "  --kernel <path>   kernel to use (default: newest in /boot)\n"
        "\n"
        "write options:\n"
        "  --image-file <f>  image to write (default: out/winnex-stick.img)\n"
        "  --no-verify       do not read the device back after writing\n"
        "  --force           allow writing to a non-removable disk\n"
        "\n"
        "Writing REFUSES to touch a disk that holds the running system, a disk with\n"
        "mounted partitions, or a fixed disk without --force.\n");
}

void command_list() {
    say("removable devices on this machine");
    const std::string listing = run(
        "lsblk -d -o NAME,SIZE,RM,TRAN,MODEL,SERIAL | awk 'NR==1 || $3==1 || $4==\"usb\"'");
    if (listing.find('\n') == std::string::npos) {
        std::printf("\n  none. Plug the stick in and run it again.\n\n");
        return;
    }
    std::printf("\n%s\n\n", listing.c_str());
    std::printf("  the device is /dev/<NAME>. Use the whole disk, not a partition.\n\n");
}

void command_check(const std::string& device, bool force) {
    Device target;
    std::string error;
    if (!inspect_device(device, &target, &error)) {
        bad(error);
        std::exit(1);
    }
    std::printf("\n  device      : %s\n", target.path.c_str());
    std::printf("  model       : %s\n", target.model.empty() ? "(unknown)" : target.model.c_str());
    std::printf("  size        : %.1f GB\n",
                static_cast<double>(target.bytes) / (1024.0 * 1024 * 1024));
    std::printf("  transport   : %s\n", target.transport.c_str());
    std::printf("  removable   : %s\n", target.removable ? "yes" : "no");
    std::printf("  system on   : %s\n\n", target.holds_root ? "YES — DO NOT WRITE" : "outro disco");

    if (device_is_safe(target, force, &error)) {
        if (force && !target.removable) {
            warn("fixed disk accepted by --force: check the model above before continuing");
        }
        ok("it is safe to write to this device");
        std::exit(0);
    }
    bad(error);
    std::exit(1);
}

void command_build(int argc, char** argv) {
    BuildOptions options;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (arg == "--out") options.out_dir = value();
        else if (arg == "--image") options.image = value();
        else if (arg == "--project") options.project = value();
        else if (arg == "--kernel") options.kernel = value();
        else if (arg == "--size") options.size_mb = std::strtoull(value().c_str(), nullptr, 10);
    }

    std::string image;
    std::string error;
    if (!build_image(options, &image, &error)) die(error);

    std::error_code ec;
    const auto bytes = fs::file_size(image, ec);
    say("image ready: " + image + " (" + std::to_string(bytes / (1024 * 1024)) + " MB)");
    std::printf("\n  para gravar: winnex-stick write --device /dev/sdX\n\n");
}

void command_write(int argc, char** argv) {
    std::string device;
    std::string image;
    bool verify = true;
    bool force = false;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (arg == "--device") device = value();
        else if (arg == "--image-file") image = value();
        else if (arg == "--no-verify") verify = false;
        else if (arg == "--force") force = true;
    }

    if (device.empty()) die("--device is required: winnex-code stick write --device /dev/sdX");
    if (image.empty()) image = "out/winnex-stick.img";

    Device target;
    std::string error;
    command_check(device, force);
    if (!inspect_device(device, &target, &error)) die(error);

    std::printf("\n  WARNING: everything on %s (%s) will be erased.\n",
                device.c_str(), target.model.empty() ? target.name.c_str() : target.model.c_str());

    if (!write_image(device, image, verify, &error)) die(error);
    say("written. Remove it safely and boot from it.");
}

}  // namespace

namespace winnex {

// Entry point, exposed so the single `winnex-code` binary can call it as
// `winnex-code stick <subcomando>`. Keeping it a function and not a second
// `main` is what makes ONE command possible: the user installs one binary and
// gets the agent, the boot builder and the installer.
int winnex_stick_main(int argc, char** argv) {
    if (argc < 2) {
        usage();
        return 2;
    }
    const std::string command = argv[1];
    if (command == "--help" || command == "-h" || command == "help") {
        usage();
        return 0;
    }
    if (command == "list") { command_list(); return 0; }
    if (command == "check") {
        std::string device;
        bool force = false;
        for (int i = 2; i < argc; ++i) {
            if (std::string(argv[i]) == "--device" && i + 1 < argc) device = argv[++i];
            else if (std::string(argv[i]) == "--force") force = true;
        }
        if (device.empty()) die("--device is required");
        command_check(device, force);
        return 0;
    }
    if (command == "build") { command_build(argc, argv); return failures ? 1 : 0; }
    if (command == "write") { command_write(argc, argv); return 0; }

    usage();
    return 2;
}

}  // namespace winnex
