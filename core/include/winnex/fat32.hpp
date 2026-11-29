// fat32.cpp — write files into a FAT32 image without root and without mtools.
//
// WHY THIS EXISTS
// ---------------
// Filling a boot partition needs to put files into a FAT filesystem. The two
// usual ways both cost something this project does not want to pay:
//
//   mount + copy   needs root, and `winnex-code stick build` should not
//   mtools         works unprivileged, but is a dependency (403 KB) for writing
//                  three files into one directory
//
// So the FAT32 structures are written directly. It is a small, well-specified
// format, the image is created by mkfs.vfat (already a dependency for
// formatting), and this only has to CREATE files in a directory that already
// exists — never to resize, delete or handle long names beyond 8.3.
//
// WHAT IS DELIBERATELY NOT IMPLEMENTED
// ------------------------------------
// Long file names, subdirectory creation, fragmentation handling, and FAT12/16.
// The names written here are 8.3 — BOOTX64.EFI, VMLINUZ, INITRAMFS.IMG — which
// is exactly what an EFI boot partition needs, and a general FAT driver is a
// project of its own.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_FAT32_HPP
#define WINNEX_FAT32_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace winnex {

// One file to place in the image.
struct FatFile {
    //: Path inside the filesystem, always starting with '/': "/EFI/BOOT/BOOTX64.EFI".
    //: Every directory in the path must already exist in the image.
    std::string path;
    //: Where the bytes are on this machine.
    std::string source;
};

// Writes `files` into the FAT32 image at `image_path`, in place.
//
// Returns false and fills `error` when the image is not FAT32, when a directory
// in a path does not exist, when the filesystem is full, or when a name is not
// representable in 8.3. A partial write is possible: the image is edited in
// place, and the caller discards it on failure.
bool fat32_write_files(const std::string& image_path, const std::vector<FatFile>& files,
                       std::string* error);

// Creates a directory in the image, at "/A/B" style path, one level per call.
// The parent must exist. Used to build EFI/BOOT before placing the bootloader.
bool fat32_make_directory(const std::string& image_path, const std::string& path,
                          std::string* error);

}  // namespace winnex

#endif  // WINNEX_FAT32_HPP
