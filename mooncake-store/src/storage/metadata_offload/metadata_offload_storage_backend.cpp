#include "storage/metadata_offload/metadata_offload_storage_backend.h"

#include <fcntl.h>
#include <openssl/sha.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <vector>

#include <boost/algorithm/hex.hpp>
#include <boost/endian/conversion.hpp>
#include <glog/logging.h>

#include "crc_checksum.h"
#include "device/accelerator_registry.h"
#include "environ.h"
#include "environment_variables.h"
#include "tenant_id.h"

namespace mooncake {
namespace {
using FileStatus = tl::expected<void, ErrorCode>;
using File = std::unique_ptr<FILE, int (*)(FILE*)>;
using Header = std::array<uint64_t, 3>;
constexpr uint64_t kMagic = 0x4d434446534b5601ULL;
constexpr size_t kOverhead = sizeof(Header) + sizeof(uint64_t);

std::string Sha256Hex(const std::string& value) {
    std::array<unsigned char, SHA256_DIGEST_LENGTH> digest;
    if (!SHA256(reinterpret_cast<const unsigned char*>(value.data()),
                value.size(), digest.data()))
        return {};
    std::string hex(2 * digest.size(), '0');
    boost::algorithm::hex_lower(digest, hex.begin());
    return hex;
}

tl::expected<std::string, ErrorCode> PathForKey(const std::string& root,
                                                const std::string& key) {
    const auto hash = Sha256Hex(key);
    if (hash.empty()) return tl::unexpected(ErrorCode::INTERNAL_ERROR);
    return (std::filesystem::path(root) / hash.substr(0, 2) /
            hash.substr(2, 3) / (hash + ".data"))
        .string();
}

void Reclaim(const std::string& path) {
    if (::unlink(path.c_str()) != 0 && errno != ENOENT)
        PLOG(WARNING) << "Cannot reclaim metadata offload file " << path;
}

struct TempFile {
    std::string name;
    ~TempFile() {
        if (!name.empty()) Reclaim(name);
    }
};

tl::expected<size_t, ErrorCode> BufferSize(std::span<const Slice> slices) {
    size_t size = 0;
    for (auto slice : slices) {
        if ((slice.size && !slice.ptr) ||
            slice.size > std::numeric_limits<size_t>::max() - size)
            return tl::unexpected(ErrorCode::INVALID_PARAMS);
        size += slice.size;
    }
    if (!size) return tl::unexpected(ErrorCode::INVALID_PARAMS);

    return size;
}

tl::expected<size_t, ErrorCode> PayloadSize(const struct stat& info,
                                            const std::string& key) {
    if (!S_ISREG(info.st_mode) || info.st_size <= 0)
        return tl::unexpected(ErrorCode::FILE_READ_FAIL);
    const auto bytes = static_cast<uint64_t>(info.st_size);
    if (bytes <= kOverhead || bytes - kOverhead <= key.size())
        return tl::unexpected(ErrorCode::CHECKSUM_MISMATCH);
    return bytes - kOverhead - key.size();
}

tl::expected<struct stat, ErrorCode> StatFile(const std::string& path) {
    struct stat info{};
    if (::lstat(path.c_str(), &info) != 0)
        return tl::unexpected(errno == ENOENT ? ErrorCode::OBJECT_NOT_FOUND
                                              : ErrorCode::FILE_READ_FAIL);
    return info;
}

// Validate and read through one open handle even if another client renames
// the file between the size probe and this read.
tl::expected<File, ErrorCode> OpenValue(const std::string& path,
                                        const std::string& key,
                                        size_t expected_size) {
    int fd =
        ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0)
        return tl::unexpected(errno == ENOENT ? ErrorCode::OBJECT_NOT_FOUND
                                              : ErrorCode::FILE_OPEN_FAIL);
    File file(::fdopen(fd, "rb"), std::fclose);
    if (!file) {
        ::close(fd);
        return tl::unexpected(ErrorCode::FILE_OPEN_FAIL);
    }
    struct stat info{};
    if (::fstat(fd, &info) != 0)
        return tl::unexpected(ErrorCode::FILE_READ_FAIL);
    auto size = PayloadSize(info, key);
    if (!size) return tl::unexpected(size.error());
    Header header{};
    std::string stored_key(key.size(), '\0');
    using boost::endian::big_to_native;
    if (*size != expected_size ||
        std::fread(header.data(), sizeof(header), 1, file.get()) != 1 ||
        big_to_native(header[0]) != kMagic ||
        big_to_native(header[1]) != key.size() ||
        big_to_native(header[2]) != *size ||
        std::fread(stored_key.data(), 1, key.size(), file.get()) !=
            key.size() ||
        stored_key != key)
        return tl::unexpected(ErrorCode::CHECKSUM_MISMATCH);
    return file;
}

FileStatus VerifyTrailer(FILE* file, uint64_t checksum) {
    uint64_t stored = 0;
    if (std::fread(&stored, sizeof(stored), 1, file) != 1)
        return tl::unexpected(ErrorCode::FILE_READ_FAIL);
    if (boost::endian::big_to_native(stored) != checksum)
        return tl::unexpected(ErrorCode::CHECKSUM_MISMATCH);
    return {};
}

FileStatus VerifyValue(const std::string& path, const std::string& key,
                       size_t size, uint64_t checksum) {
    auto existing = OpenValue(path, key, size);
    if (!existing) return tl::unexpected(existing.error());
    if (::fseeko(existing->get(), size, SEEK_CUR) != 0)
        return tl::unexpected(ErrorCode::FILE_READ_FAIL);
    return VerifyTrailer(existing->get(), checksum);
}

FileStatus WriteFile(const std::string& root, const std::string& key,
                     std::span<const Slice> slices,
                     MetadataOffloadWriteMode mode) {
    const auto size = BufferSize(slices);
    if (!size) return tl::unexpected(size.error());
    const auto path = PathForKey(root, key);
    if (!path) return tl::unexpected(path.error());
    const auto dir = std::filesystem::path(*path).parent_path();
    // Never create a missing mount point.
    std::error_code ec;
    std::filesystem::create_directory(dir.parent_path(), ec);
    if (ec) return tl::unexpected(ErrorCode::FILE_OPEN_FAIL);
    std::filesystem::create_directory(dir, ec);
    if (ec) return tl::unexpected(ErrorCode::FILE_OPEN_FAIL);

    std::string pattern = *path + ".tmp.XXXXXX";
    int fd = ::mkstemp(pattern.data());
    if (fd < 0) return tl::unexpected(ErrorCode::FILE_OPEN_FAIL);
    TempFile tmp{std::move(pattern)};
    File file(::fdopen(fd, "wb"), &std::fclose);
    if (!file) {
        ::close(fd);
        return tl::unexpected(ErrorCode::FILE_OPEN_FAIL);
    }

    // Big-endian format tag, key length, value length, key, payload and CRC64.
    using boost::endian::native_to_big;
    const Header header{native_to_big(kMagic),
                        native_to_big<uint64_t>(key.size()),
                        native_to_big<uint64_t>(*size)};
    if (std::fwrite(header.data(), sizeof(header), 1, file.get()) != 1 ||
        std::fwrite(key.data(), 1, key.size(), file.get()) != key.size())
        return tl::unexpected(ErrorCode::FILE_WRITE_FAIL);

    auto devices = device::GetAcceleratorRegistry().RuntimeAccelerators();
    std::vector<char> host;
    CrcChecksum crc;
    for (auto slice : slices) {
        if (!slice.size) continue;
        if (devices.FindDeviceForPointer(slice.ptr)) {
            host.resize(slice.size);
            if (!devices.CopyToHost(host.data(), slice.ptr, slice.size))
                return tl::unexpected(ErrorCode::TRANSFER_FAIL);
            slice.ptr = host.data();
        }
        crc.Update(slice.ptr, slice.size);
        if (std::fwrite(slice.ptr, 1, slice.size, file.get()) != slice.size)
            return tl::unexpected(ErrorCode::FILE_WRITE_FAIL);
    }
    const auto trailer = native_to_big(crc.Finalize());
    if (std::fwrite(&trailer, sizeof(trailer), 1, file.get()) != 1 ||
        std::fclose(file.release()) != 0)
        return tl::unexpected(ErrorCode::FILE_WRITE_FAIL);

    if (mode == MetadataOffloadWriteMode::Replace) {
        if (::rename(tmp.name.c_str(), path->c_str()) != 0)
            return tl::unexpected(ErrorCode::FILE_WRITE_FAIL);
        tmp.name.clear();
        return {};
    }
    // Put never overwrites a concurrent writer's complete file.
    if (::link(tmp.name.c_str(), path->c_str()) == 0) return {};
    if (errno != EEXIST) return tl::unexpected(ErrorCode::FILE_WRITE_FAIL);
    // A file can outlive its DRAM replica. Accept a replay only if the
    // published file describes the same key and value.
    return VerifyValue(*path, key, *size, crc.Finalize());
}
}  // namespace

tl::expected<std::shared_ptr<MetadataOffloadStorageBackend>, ErrorCode>
MetadataOffloadStorageBackend::OpenFromEnvironment(const std::string& tenant) {
    const auto root = Environ::Read(
        MetadataOffloadEnvironmentVariables::MOONCAKE_METADATA_OFFLOAD_ROOT);
    if (!root || root->empty())
        return std::shared_ptr<MetadataOffloadStorageBackend>{};
    std::filesystem::path dir(*root);
    std::error_code ec;
    if (!dir.is_absolute() || !std::filesystem::is_directory(dir, ec))
        return tl::unexpected(ErrorCode::INVALID_PARAMS);
    if (!TenantId(tenant).IsDefault()) {
        const auto hash = Sha256Hex(tenant);
        if (hash.empty()) return tl::unexpected(ErrorCode::INTERNAL_ERROR);
        dir /= ".tenant-" + hash;
        std::filesystem::create_directory(dir, ec);
        if (ec) return tl::unexpected(ErrorCode::FILE_OPEN_FAIL);
    }
    return std::shared_ptr<MetadataOffloadStorageBackend>(
        new MetadataOffloadStorageBackend(dir.string()));
}

tl::expected<size_t, ErrorCode> MetadataOffloadStorageBackend::Query(
    const std::string& key) const {
    auto path = PathForKey(root_dir_, key);
    if (!path) return tl::unexpected(path.error());
    auto info = StatFile(*path);
    if (!info) return tl::unexpected(info.error());
    return PayloadSize(*info, key);
}

FileStatus MetadataOffloadStorageBackend::VerifyPublished(
    const std::string& key, size_t size, uint64_t checksum) const {
    auto path = PathForKey(root_dir_, key);
    if (!path) return tl::unexpected(path.error());
    return VerifyValue(*path, key, size, checksum);
}

FileStatus MetadataOffloadStorageBackend::Read(
    const std::string& key, std::span<const Slice> slices, size_t expected_size,
    std::optional<uint64_t> offset, uint64_t* verified_checksum) const {
    auto capacity = BufferSize(slices);
    if (!capacity) return tl::unexpected(capacity.error());
    const auto start = offset.value_or(0);
    const auto length = offset ? *capacity : expected_size;
    if (*capacity < length || start > expected_size ||
        length > expected_size - start)
        return tl::unexpected(ErrorCode::INVALID_PARAMS);

    auto path = PathForKey(root_dir_, key);
    if (!path) return tl::unexpected(path.error());
    auto file = OpenValue(*path, key, expected_size);
    if (!file) return tl::unexpected(file.error());
    if (start && ::fseeko(file->get(), start, SEEK_CUR) != 0)
        return tl::unexpected(ErrorCode::FILE_READ_FAIL);

    // The trailer covers the entire payload, not individual byte ranges.
    const bool whole = length == expected_size;
    auto devices = device::GetAcceleratorRegistry().RuntimeAccelerators();
    std::vector<char> host;
    CrcChecksum crc;
    size_t remaining = length;
    for (const auto& slice : slices) {
        if (!remaining) break;
        const size_t count = std::min(remaining, slice.size);
        if (!count) continue;
        void* dst = slice.ptr;
        if (devices.FindDeviceForPointer(dst)) {
            host.resize(count);
            dst = host.data();
        }
        if (std::fread(dst, 1, count, file->get()) != count)
            return tl::unexpected(ErrorCode::FILE_READ_FAIL);
        if (whole) crc.Update(dst, count);
        if (dst != slice.ptr && !devices.CopyFromHost(slice.ptr, dst, count))
            return tl::unexpected(ErrorCode::TRANSFER_FAIL);
        remaining -= count;
    }
    if (!whole) return {};
    const auto checksum = crc.Finalize();
    auto status = VerifyTrailer(file->get(), checksum);
    if (status && verified_checksum) *verified_checksum = checksum;
    return status;
}

FileStatus MetadataOffloadStorageBackend::Remove(const std::string& key) {
    auto path = PathForKey(root_dir_, key);
    if (!path) return tl::unexpected(path.error());
    // A memory-only key should never create a temporary file.
    auto info = StatFile(*path);
    if (!info) return tl::unexpected(info.error());
    if (!S_ISREG(info->st_mode))
        return tl::unexpected(ErrorCode::FILE_READ_FAIL);
    std::string name = *path + ".deleted.XXXXXX";
    int fd = ::mkstemp(name.data());
    if (fd < 0)
        return tl::unexpected(errno == ENOENT ? ErrorCode::OBJECT_NOT_FOUND
                                              : ErrorCode::FILE_OPEN_FAIL);
    TempFile retired{std::move(name)};
    if (::close(fd) != 0) return tl::unexpected(ErrorCode::FILE_WRITE_FAIL);
    if (::rename(path->c_str(), retired.name.c_str()) != 0)
        return tl::unexpected(errno == ENOENT ? ErrorCode::OBJECT_NOT_FOUND
                                              : ErrorCode::FILE_WRITE_FAIL);
    // A new Put may reuse the key immediately. Only queue the retired name.
    try {
        cleanup_.enqueue([name = retired.name] { Reclaim(name); });
        retired.name.clear();
    } catch (const std::exception& e) {
        // The guard falls back to synchronous reclamation.
        LOG(WARNING) << "Failed to queue metadata offload cleanup: "
                     << e.what();
    }
    return {};
}

FileStatus MetadataOffloadStorageBackend::Write(
    const std::string& key, std::span<const Slice> slices,
    MetadataOffloadWriteMode mode) const {
    return WriteFile(root_dir_, key, slices, mode);
}

std::future<FileStatus> MetadataOffloadStorageBackend::WriteAsync(
    const std::string& key, std::span<const Slice> slices,
    MetadataOffloadWriteMode mode) const {
    return std::async(
        std::launch::async,
        [root = root_dir_, key,
         parts = std::vector<Slice>(slices.begin(), slices.end()),
         mode]() -> FileStatus { return WriteFile(root, key, parts, mode); });
}
}  // namespace mooncake
