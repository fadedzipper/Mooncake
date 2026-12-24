#include "storage/distributed/dfs_kv_backend.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <utility>
#include <vector>

#include <boost/endian/conversion.hpp>
#include <glog/logging.h>

#include "crc_checksum.h"
#include "device/accelerator_registry.h"
#include "object_storage_signing.h"
#include "tenant_id.h"

namespace mooncake {
namespace {
namespace fs = std::filesystem;
using object_storage_signing::Sha256Hex;
using File = std::unique_ptr<FILE, int (*)(FILE*)>;

// Fixed big-endian header, opaque logical key, payload, CRC64 trailer.
// A path collision or a truncated file must never be returned as a hit.
constexpr uint64_t kMagic = 0x4d434446534b5601ULL;
using Header = std::array<uint64_t, 3>;
constexpr auto kOverhead = sizeof(Header) + sizeof(uint64_t);

tl::expected<size_t, ErrorCode> CheckHeader(FILE* file,
                                            const std::string& key) {
    using boost::endian::big_to_native;
    Header header{};
    struct stat info{};
    if (::fstat(::fileno(file), &info) != 0 || !S_ISREG(info.st_mode) ||
        std::fread(&header, sizeof(header), 1, file) != 1) {
        return tl::unexpected(ErrorCode::FILE_READ_FAIL);
    }
    const auto length = big_to_native(header[2]);
    const auto total = static_cast<uint64_t>(info.st_size);
    if (big_to_native(header[0]) != kMagic ||
        big_to_native(header[1]) != key.size() || !length ||
        total < kOverhead + key.size() ||
        total - kOverhead - key.size() != length) {
        return tl::unexpected(ErrorCode::CHECKSUM_MISMATCH);
    }
    std::string stored(key.size(), '\0');
    if (std::fread(stored.data(), 1, stored.size(), file) != stored.size() ||
        stored != key) {
        return tl::unexpected(ErrorCode::CHECKSUM_MISMATCH);
    }
    return length;
}

tl::expected<File, ErrorCode> OpenRead(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        return tl::unexpected(errno == ENOENT ? ErrorCode::OBJECT_NOT_FOUND
                                              : ErrorCode::FILE_OPEN_FAIL);
    }
    File file(::fdopen(fd, "rb"), std::fclose);
    if (!file) {
        ::close(fd);
        return tl::unexpected(ErrorCode::FILE_OPEN_FAIL);
    }
    return file;
}

tl::expected<size_t, ErrorCode> BufferSize(std::span<const Slice> slices) {
    size_t size = 0;
    for (const auto& slice : slices) {
        if ((!slice.ptr && slice.size) || slice.size > SIZE_MAX - size) {
            return tl::unexpected(ErrorCode::INVALID_PARAMS);
        }
        size += slice.size;
    }
    if (!size) return tl::unexpected(ErrorCode::INVALID_PARAMS);
    return size;
}

bool CheckTrailer(FILE* file, uint64_t checksum) {
    uint64_t stored;
    return std::fread(&stored, sizeof(stored), 1, file) == 1 &&
           boost::endian::big_to_native(stored) == checksum;
}

void Cleanup(const std::string& path) {
    if (::unlink(path.c_str()) != 0 && errno != ENOENT) {
        PLOG(WARNING) << "Failed to reclaim DFS file " << path;
    }
}
}  // namespace

DfsKvBackend::Pending::~Pending() {
    if (!temp.empty()) Cleanup(temp);
}

tl::expected<std::unique_ptr<DfsKvBackend>, ErrorCode> DfsKvBackend::Open(
    const std::string& root, const std::string& tenant) {
    std::error_code ec;
    fs::path dir(root);
    // Do not create the mount point if the shared filesystem is missing.
    if (!dir.is_absolute() || !fs::is_directory(dir, ec)) {
        return tl::unexpected(ErrorCode::INVALID_PARAMS);
    }
    if (!TenantId(tenant).IsDefault()) {
        dir /= ".tenant-" + Sha256Hex(tenant);
        fs::create_directory(dir, ec);
        if (ec) return tl::unexpected(ErrorCode::FILE_OPEN_FAIL);
    }
    return std::unique_ptr<DfsKvBackend>(new DfsKvBackend(dir.string()));
}

std::string DfsKvBackend::PathForKey(const std::string& key) const {
    auto hash = Sha256Hex(key);
    return root_ + "/" + hash.substr(0, 2) + "/" + hash.substr(2, 3) + "/" +
           hash + ".data";
}

tl::expected<size_t, ErrorCode> DfsKvBackend::Query(
    const std::string& key) const {
    // Metadata-only probe. Read reopens the name and verifies the key,
    // logical size and checksum even when a previous probe succeeded.
    struct stat info{};
    if (::lstat(PathForKey(key).c_str(), &info) != 0) {
        return tl::unexpected(errno == ENOENT ? ErrorCode::OBJECT_NOT_FOUND
                                              : ErrorCode::FILE_READ_FAIL);
    }
    if (!S_ISREG(info.st_mode) || info.st_size <= 0 ||
        static_cast<uint64_t>(info.st_size) <= kOverhead + key.size()) {
        return tl::unexpected(ErrorCode::FILE_READ_FAIL);
    }
    return info.st_size - kOverhead - key.size();
}

tl::expected<void, ErrorCode> DfsKvBackend::Read(const std::string& key,
                                                 std::span<const Slice> slices,
                                                 size_t expected_size) const {
    auto file = OpenRead(PathForKey(key));
    if (!file) return tl::unexpected(file.error());
    auto size = CheckHeader(file->get(), key);
    if (!size) return tl::unexpected(size.error());
    auto capacity = BufferSize(slices);
    if (!capacity || *capacity < *size ||
        (expected_size && expected_size != *size)) {
        return tl::unexpected(ErrorCode::INVALID_PARAMS);
    }
    auto devices = device::GetAcceleratorRegistry().RuntimeAccelerators();
    CrcChecksum crc;
    size_t remaining = *size;
    std::vector<char> scratch;
    for (auto slice : slices) {
        const auto count = std::min(remaining, slice.size);
        if (!count) continue;
        void* dst = slice.ptr;
        if (devices.FindDeviceForPointer(dst)) {
            scratch.resize(count);
            dst = scratch.data();
        }
        if (std::fread(dst, 1, count, file->get()) != count) {
            return tl::unexpected(ErrorCode::FILE_READ_FAIL);
        }
        crc.Update(dst, count);
        if (dst != slice.ptr && !devices.CopyFromHost(slice.ptr, dst, count)) {
            return tl::unexpected(ErrorCode::TRANSFER_FAIL);
        }
        remaining -= count;
    }
    if (!CheckTrailer(file->get(), crc.Finalize())) {
        return tl::unexpected(ErrorCode::CHECKSUM_MISMATCH);
    }
    return {};
}

tl::expected<std::unique_ptr<DfsKvBackend::Pending>, ErrorCode>
DfsKvBackend::Prepare(const std::string& key,
                      std::span<const Slice> slices) const {
    auto size = BufferSize(slices);
    if (!size) return tl::unexpected(size.error());
    auto pending = std::make_unique<Pending>();
    pending->path = PathForKey(key);
    pending->size = *size;
    std::error_code ec;
    const auto dir = fs::path(pending->path).parent_path();
    // Never recreate the configured mount point after a disconnect.
    fs::create_directory(dir.parent_path(), ec);
    if (ec) return tl::unexpected(ErrorCode::FILE_OPEN_FAIL);
    fs::create_directory(dir, ec);
    if (ec) return tl::unexpected(ErrorCode::FILE_OPEN_FAIL);
    std::string temp = pending->path + ".tmp.XXXXXX";
    int fd = ::mkstemp(temp.data());
    if (fd < 0) return tl::unexpected(ErrorCode::FILE_OPEN_FAIL);
    pending->temp = std::move(temp);
    File file(::fdopen(fd, "wb"), std::fclose);
    if (!file) {
        ::close(fd);
        return tl::unexpected(ErrorCode::FILE_OPEN_FAIL);
    }
    using boost::endian::native_to_big;
    Header header{native_to_big(kMagic), native_to_big<uint64_t>(key.size()),
                  native_to_big<uint64_t>(*size)};
    if (std::fwrite(&header, sizeof(header), 1, file.get()) != 1 ||
        std::fwrite(key.data(), 1, key.size(), file.get()) != key.size()) {
        return tl::unexpected(ErrorCode::FILE_WRITE_FAIL);
    }
    auto devices = device::GetAcceleratorRegistry().RuntimeAccelerators();
    std::vector<char> scratch;
    CrcChecksum crc;
    for (auto slice : slices) {
        if (!slice.size) continue;
        if (devices.FindDeviceForPointer(slice.ptr)) {
            scratch.resize(slice.size);
            if (!devices.CopyToHost(scratch.data(), slice.ptr, slice.size)) {
                return tl::unexpected(ErrorCode::TRANSFER_FAIL);
            }
            slice.ptr = scratch.data();
        }
        crc.Update(slice.ptr, slice.size);
        if (std::fwrite(slice.ptr, 1, slice.size, file.get()) != slice.size) {
            return tl::unexpected(ErrorCode::FILE_WRITE_FAIL);
        }
    }
    pending->checksum = crc.Finalize();
    uint64_t trailer = native_to_big(pending->checksum);
    if (std::fwrite(&trailer, sizeof(trailer), 1, file.get()) != 1 ||
        std::fclose(file.release()) != 0) {
        return tl::unexpected(ErrorCode::FILE_WRITE_FAIL);
    }
    return pending;
}

tl::expected<void, ErrorCode> DfsKvBackend::Publish(const std::string& key,
                                                    Pending& pending,
                                                    WriteMode mode) {
    if (mode == WriteMode::Replace) {
        if (::rename(pending.temp.c_str(), pending.path.c_str()) != 0) {
            return tl::unexpected(ErrorCode::FILE_WRITE_FAIL);
        }
        pending.temp.clear();
        return {};
    }

    // link publishes without clobbering an existing value. Pending owns
    // the temporary name even when publication or validation fails.
    if (::link(pending.temp.c_str(), pending.path.c_str()) == 0) return {};
    if (errno != EEXIST) return tl::unexpected(ErrorCode::FILE_WRITE_FAIL);
    auto file = OpenRead(pending.path);
    if (!file) return tl::unexpected(file.error());
    auto size = CheckHeader(file->get(), key);
    if (!size) return tl::unexpected(size.error());
    if (*size != pending.size || ::fseeko(file->get(), *size, SEEK_CUR) != 0 ||
        !CheckTrailer(file->get(), pending.checksum)) {
        return tl::unexpected(ErrorCode::CHECKSUM_MISMATCH);
    }
    return {};
}

tl::expected<void, ErrorCode> DfsKvBackend::Write(const std::string& key,
                                                  std::span<const Slice> slices,
                                                  WriteMode mode) {
    auto pending = Prepare(key, slices);
    if (!pending) return tl::unexpected(pending.error());
    return Publish(key, **pending, mode);
}

tl::expected<void, ErrorCode> DfsKvBackend::Remove(const std::string& key) {
    const auto path = PathForKey(key);
    std::string retired = path + ".deleted.XXXXXX";
    int fd = ::mkstemp(retired.data());
    if (fd < 0) {
        if (errno == ENOENT) return tl::unexpected(ErrorCode::OBJECT_NOT_FOUND);
        return tl::unexpected(ErrorCode::FILE_OPEN_FAIL);
    }
    ::close(fd);
    if (::rename(path.c_str(), retired.c_str()) != 0) {
        const auto error = errno;
        Cleanup(retired);
        return tl::unexpected(error == ENOENT ? ErrorCode::OBJECT_NOT_FOUND
                                              : ErrorCode::FILE_WRITE_FAIL);
    }
    // Never queue the canonical name. A subsequent Put may reuse it
    // immediately.
    cleanup_.enqueue([retired = std::move(retired)] { Cleanup(retired); });
    return {};
}

}  // namespace mooncake
