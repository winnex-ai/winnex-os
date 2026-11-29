// fat32.cpp — the on-disk structures, written by hand.

#include "winnex/fat32.hpp"

#include <cstdint>   // std::uint64_t: explicito, nao herdado de outro header
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

namespace winnex {
namespace {

// The layout, read from the boot sector rather than assumed: mkfs.vfat chooses
// the cluster size and the FAT size, and guessing either produces a filesystem
// that looks right and is not.
struct Fat32 {
    std::uint32_t bytes_per_sector = 0;
    std::uint32_t sectors_per_cluster = 0;
    std::uint32_t reserved_sectors = 0;
    std::uint32_t num_fats = 0;
    std::uint32_t fat_size_sectors = 0;
    std::uint32_t root_cluster = 0;
    std::uint32_t total_sectors = 0;

    std::uint64_t fat_offset() const {
        return static_cast<std::uint64_t>(reserved_sectors) * bytes_per_sector;
    }
    std::uint64_t data_offset() const {
        return static_cast<std::uint64_t>(reserved_sectors + num_fats * fat_size_sectors) *
               bytes_per_sector;
    }
    std::uint32_t cluster_bytes() const { return bytes_per_sector * sectors_per_cluster; }
    std::uint64_t cluster_offset(std::uint32_t cluster) const {
        // Clusters are numbered from 2.
        return data_offset() + static_cast<std::uint64_t>(cluster - 2) * cluster_bytes();
    }
};

std::uint16_t read16(const std::vector<unsigned char>& data, std::size_t at) {
    return static_cast<std::uint16_t>(data[at] | (data[at + 1] << 8));
}
std::uint32_t read32(const std::vector<unsigned char>& data, std::size_t at) {
    return static_cast<std::uint32_t>(data[at]) | (static_cast<std::uint32_t>(data[at + 1]) << 8) |
           (static_cast<std::uint32_t>(data[at + 2]) << 16) |
           (static_cast<std::uint32_t>(data[at + 3]) << 24);
}
void write32(std::vector<unsigned char>& data, std::size_t at, std::uint32_t value) {
    data[at + 0] = static_cast<unsigned char>(value & 0xFF);
    data[at + 1] = static_cast<unsigned char>((value >> 8) & 0xFF);
    data[at + 2] = static_cast<unsigned char>((value >> 16) & 0xFF);
    data[at + 3] = static_cast<unsigned char>((value >> 24) & 0xFF);
}

bool read_image(const std::string& path, std::vector<unsigned char>* out, std::string* error) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        if (error) *error = "cannot read " + path;
        return false;
    }
    input.seekg(0, std::ios::end);
    const std::streamoff size = input.tellg();
    input.seekg(0, std::ios::beg);
    out->resize(static_cast<std::size_t>(size));
    input.read(reinterpret_cast<char*>(out->data()), size);
    if (!input) {
        if (error) *error = "short read on " + path;
        return false;
    }
    return true;
}

bool write_image(const std::string& path, const std::vector<unsigned char>& data,
                 std::string* error) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        if (error) *error = "cannot write " + path;
        return false;
    }
    output.write(reinterpret_cast<const char*>(data.data()),
                 static_cast<std::streamsize>(data.size()));
    if (!output) {
        if (error) *error = "write failed for " + path;
        return false;
    }
    return true;
}

bool parse_boot_sector(const std::vector<unsigned char>& data, Fat32* fat, std::string* error) {
    if (data.size() < 512) {
        if (error) *error = "the image is smaller than one sector";
        return false;
    }
    // The FAT32 signature sits at offset 82 in the boot sector.
    if (std::memcmp(data.data() + 82, "FAT32   ", 8) != 0) {
        if (error) *error = "the image is not FAT32 (no \"FAT32   \" signature at offset 82)";
        return false;
    }

    fat->bytes_per_sector = read16(data, 11);
    fat->sectors_per_cluster = data[13];
    fat->reserved_sectors = read16(data, 14);
    fat->num_fats = data[16];
    fat->fat_size_sectors = read32(data, 36);
    fat->root_cluster = read32(data, 44);
    fat->total_sectors = read32(data, 32);

    if (fat->bytes_per_sector == 0 || fat->sectors_per_cluster == 0 ||
        fat->fat_size_sectors == 0 || fat->root_cluster < 2) {
        if (error) *error = "the FAT32 geometry in the boot sector is not usable";
        return false;
    }

    // A filesystem under about 32 MB is formatted as FAT16 by mkfs.vfat even
    // when -F32 is asked for, and the 32-bit total at offset 32 stays zero.
    // Without this check the allocator sees zero clusters and reports "the
    // filesystem is full" for an empty one — measured on an 8 MB image.
    if (fat->total_sectors == 0) {
        if (error) {
            *error = "the image is FAT16, not FAT32 (the 32-bit sector count is zero); "
                     "make it at least 64 MB, which is the smallest size mkfs.vfat "
                     "formats as FAT32";
        }
        return false;
    }
    return true;
}

std::uint32_t fat_next(const std::vector<unsigned char>& data, const Fat32& fat,
                       std::uint32_t cluster) {
    const std::uint64_t at = fat.fat_offset() + static_cast<std::uint64_t>(cluster) * 4;
    if (at + 4 > data.size()) return 0x0FFFFFFF;
    return read32(data, static_cast<std::size_t>(at)) & 0x0FFFFFFF;
}

// Marks `cluster` as the last of its chain, in every FAT copy.
void fat_set_eoc(std::vector<unsigned char>& data, const Fat32& fat, std::uint32_t cluster,
                 std::uint32_t value) {
    for (std::uint32_t copy = 0; copy < fat.num_fats; ++copy) {
        const std::uint64_t at = fat.fat_offset() +
                                 static_cast<std::uint64_t>(copy) * fat.fat_size_sectors *
                                     fat.bytes_per_sector +
                                 static_cast<std::uint64_t>(cluster) * 4;
        if (at + 4 > data.size()) continue;
        write32(data, static_cast<std::size_t>(at), value);
    }
}

// Finds the first free cluster at or after 2. Linear, which is what a
// three-file boot partition deserves; a bitmap would be a second structure to
// keep consistent.
std::uint32_t fat_alloc(std::vector<unsigned char>& data, const Fat32& fat,
                        std::uint32_t count, std::string* error) {
    std::uint32_t found = 0;
    // The last cluster is the number of DATA clusters plus 2 — the data area
    // starts after the reserved sectors and every FAT copy. The previous
    // version divided the TOTAL sector count by the cluster size, which is off
    // by the whole metadata area: on a 64 MB image it searched 258 clusters
    // where there are 129,022, and reported "the filesystem is full" for a
    // filesystem that was empty.
    const std::uint64_t metadata_sectors =
        fat.reserved_sectors + static_cast<std::uint64_t>(fat.num_fats) * fat.fat_size_sectors;
    const std::uint64_t data_sectors =
        fat.total_sectors > metadata_sectors ? fat.total_sectors - metadata_sectors : 0;
    const std::uint32_t total =
        static_cast<std::uint32_t>(data_sectors / fat.sectors_per_cluster) + 2;
    for (std::uint32_t cluster = 2; cluster < total && count > 0; ++cluster) {
        if (fat_next(data, fat, cluster) != 0) continue;
        fat_set_eoc(data, fat, cluster, 0x0FFFFFFF);
        if (found == 0) found = cluster;
        --count;
    }
    if (count > 0) {
        if (error) *error = "the filesystem is full";
        return 0;
    }
    return found;
}

// "BOOTX64.EFI" as an 11-byte 8.3 field. Long names are refused rather than
// truncated: a bootloader saved as "BOOTX64.EF" is a disk that does not boot.
bool to_83(const std::string& name, unsigned char out[11], std::string* error) {
    std::memset(out, ' ', 11);
    const std::size_t dot = name.find('.');
    const std::string base = dot == std::string::npos ? name : name.substr(0, dot);
    const std::string ext = dot == std::string::npos ? "" : name.substr(dot + 1);

    if (base.empty() || base.size() > 8 || ext.size() > 3) {
        if (error) *error = "\"" + name + "\" does not fit in 8.3";
        return false;
    }
    for (std::size_t i = 0; i < base.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(base[i]);
        if (c >= 'a' && c <= 'z') c = static_cast<unsigned char>(c - 'a' + 'A');
        out[i] = c;
    }
    for (std::size_t i = 0; i < ext.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(ext[i]);
        if (c >= 'a' && c <= 'z') c = static_cast<unsigned char>(c - 'a' + 'A');
        out[8 + i] = c;
    }
    return true;
}

// Splits "/A/B/C" into {"A","B","C"}.
std::vector<std::string> split_path(const std::string& path) {
    std::vector<std::string> parts;
    std::string current;
    for (char c : path) {
        if (c == '/') {
            if (!current.empty()) parts.push_back(current);
            current.clear();
        } else {
            current += c;
        }
    }
    if (!current.empty()) parts.push_back(current);
    return parts;
}

// Walks to the cluster of the directory at `parts`, starting at the root.
bool find_directory(const std::vector<unsigned char>& data, const Fat32& fat,
                    const std::vector<std::string>& parts, std::uint32_t* cluster,
                    std::string* error) {
    std::uint32_t current = fat.root_cluster;
    for (const auto& part : parts) {
        unsigned char wanted[11];
        if (!to_83(part, wanted, error)) return false;

        bool found = false;
        std::uint32_t chain = current;
        while (chain >= 2 && chain < 0x0FFFFFF8) {
            const std::uint64_t base = fat.cluster_offset(chain);
            for (std::uint32_t offset = 0; offset < fat.cluster_bytes(); offset += 32) {
                const std::uint64_t at = base + offset;
                if (at + 32 > data.size()) break;
                if (data[at] == 0x00) {
                    // End of directory: the entry is not here.
                    chain = 0x0FFFFFFF;
                    break;
                }
                if (data[at] == 0xE5) continue;                     // deleted
                if (data[at + 11] == 0x0F) continue;                // long name
                if (std::memcmp(&data[at], wanted, 11) != 0) continue;
                if ((data[at + 11] & 0x10) == 0) continue;          // not a directory
                const std::uint16_t high = read16(data, static_cast<std::size_t>(at + 20));
                const std::uint16_t low = read16(data, static_cast<std::size_t>(at + 26));
                current = (static_cast<std::uint32_t>(high) << 16) | low;
                found = true;
                break;
            }
            if (found) break;
            chain = fat_next(data, fat, chain);
        }

        if (!found) {
            if (error) *error = "directory \"" + part + "\" does not exist in the image";
            return false;
        }
    }
    *cluster = current;
    return true;
}

// Adds one 32-byte entry to the directory at `cluster`.
bool add_entry(std::vector<unsigned char>& data, const Fat32& fat, std::uint32_t cluster,
               const unsigned char name[11], bool is_directory, std::uint32_t first_cluster,
               std::uint32_t size, std::string* error) {
    std::uint32_t chain = cluster;
    for (;;) {
        const std::uint64_t base = fat.cluster_offset(chain);
        for (std::uint32_t offset = 0; offset < fat.cluster_bytes(); offset += 32) {
            const std::uint64_t at = base + offset;
            if (at + 32 > data.size()) break;
            if (data[at] != 0x00 && data[at] != 0xE5) continue;

            std::memset(&data[at], 0, 32);
            std::memcpy(&data[at], name, 11);
            data[at + 11] = is_directory ? 0x10 : 0x20;
            // Creation time and date: fixed rather than "now", so two builds of
            // the same inputs produce the same image and a difference means a
            // real difference.
            const std::uint16_t date =
                static_cast<std::uint16_t>(((2026 - 1980) << 9) | (1 << 5) | 1);
            data[at + 16] = static_cast<unsigned char>(date & 0xFF);         // write date
            data[at + 17] = static_cast<unsigned char>((date >> 8) & 0xFF);
            data[at + 18] = 0;                                               // access date
            data[at + 19] = 0;
            data[at + 20] = static_cast<unsigned char>((first_cluster >> 16) & 0xFF);
            data[at + 21] = static_cast<unsigned char>((first_cluster >> 24) & 0xFF);
            data[at + 22] = static_cast<unsigned char>(date & 0xFF);         // create date
            data[at + 23] = static_cast<unsigned char>((date >> 8) & 0xFF);
            data[at + 24] = 0;                                               // create time
            data[at + 25] = 0;
            data[at + 26] = static_cast<unsigned char>(first_cluster & 0xFF);
            data[at + 27] = static_cast<unsigned char>((first_cluster >> 8) & 0xFF);
            write32(data, static_cast<std::size_t>(at + 28), size);
            return true;
        }
        const std::uint32_t next = fat_next(data, fat, chain);
        if (next >= 2 && next < 0x0FFFFFF8) {
            chain = next;
            continue;
        }
        if (error) *error = "the directory has no room for another entry";
        return false;
    }
}

// Reads a file from this machine into memory.
bool read_source(const std::string& path, std::vector<unsigned char>* out, std::string* error) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        if (error) *error = "cannot read " + path;
        return false;
    }
    out->assign((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    return true;
}

}  // namespace

bool fat32_make_directory(const std::string& image_path, const std::string& path,
                          std::string* error) {
    std::vector<unsigned char> data;
    if (!read_image(image_path, &data, error)) return false;

    Fat32 fat;
    if (!parse_boot_sector(data, &fat, error)) return false;

    const auto parts = split_path(path);
    if (parts.empty()) {
        if (error) *error = "empty directory path";
        return false;
    }

    // The parent must exist; only the last component is created.
    std::vector<std::string> parent(parts.begin(), parts.end() - 1);
    std::uint32_t parent_cluster = 0;
    if (!find_directory(data, fat, parent, &parent_cluster, error)) return false;

    unsigned char name[11];
    if (!to_83(parts.back(), name, error)) return false;

    // An existing directory is not an error: the second call to create EFI must
    // succeed the same way the first did.
    std::uint32_t existing = 0;
    if (find_directory(data, fat, parts, &existing, nullptr)) return true;

    const std::uint32_t cluster = fat_alloc(data, fat, 1, error);
    if (cluster == 0) return false;

    // A new directory needs "." and ".." before anything else.
    {
        unsigned char dot[11];
        std::memset(dot, ' ', 11);
        dot[0] = '.';
        if (!add_entry(data, fat, cluster, dot, true, cluster, 0, error)) return false;

        unsigned char dotdot[11];
        std::memset(dotdot, ' ', 11);
        dotdot[0] = '.';
        dotdot[1] = '.';
        const std::uint32_t parent_for_dotdot =
            parent_cluster == fat.root_cluster ? 0 : parent_cluster;
        if (!add_entry(data, fat, cluster, dotdot, true, parent_for_dotdot, 0, error)) return false;
    }

    if (!add_entry(data, fat, parent_cluster, name, true, cluster, 0, error)) return false;
    return write_image(image_path, data, error);
}

bool fat32_write_files(const std::string& image_path, const std::vector<FatFile>& files,
                       std::string* error) {
    std::vector<unsigned char> data;
    if (!read_image(image_path, &data, error)) return false;

    Fat32 fat;
    if (!parse_boot_sector(data, &fat, error)) return false;

    for (const auto& file : files) {
        const auto parts = split_path(file.path);
        if (parts.empty()) {
            if (error) *error = "empty path in file list";
            return false;
        }

        std::vector<std::string> parent(parts.begin(), parts.end() - 1);
        std::uint32_t parent_cluster = 0;
        if (!find_directory(data, fat, parent, &parent_cluster, error)) return false;

        std::vector<unsigned char> content;
        if (!read_source(file.source, &content, error)) return false;

        const std::uint32_t clusters_needed =
            content.empty() ? 0
                            : static_cast<std::uint32_t>(
                                  (content.size() + fat.cluster_bytes() - 1) / fat.cluster_bytes());

        std::uint32_t first = 0;
        if (clusters_needed > 0) {
            first = fat_alloc(data, fat, clusters_needed, error);
            if (first == 0) return false;

            // The clusters just allocated are consecutive, which fat_alloc
            // guarantees by walking upward: the chain is written once, at the
            // end, rather than linked one by one.
            for (std::uint32_t i = 0; i < clusters_needed; ++i) {
                const std::uint32_t cluster = first + i;
                if (i + 1 < clusters_needed) {
                    fat_set_eoc(data, fat, cluster, cluster + 1);
                } else {
                    fat_set_eoc(data, fat, cluster, 0x0FFFFFFF);
                }
            }

            const std::uint64_t base = fat.cluster_offset(first);
            const std::size_t room = static_cast<std::size_t>(clusters_needed) * fat.cluster_bytes();
            if (base + room > data.size()) {
                if (error) *error = "the file does not fit in the filesystem";
                return false;
            }
            std::memcpy(&data[base], content.data(), content.size());
        }

        unsigned char name[11];
        if (!to_83(parts.back(), name, error)) return false;
        if (!add_entry(data, fat, parent_cluster, name, false, first,
                       static_cast<std::uint32_t>(content.size()), error)) {
            return false;
        }
    }

    return write_image(image_path, data, error);
}

}  // namespace winnex
