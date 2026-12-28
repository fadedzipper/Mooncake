#pragma once

#include <future>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <ylt/util/tl/expected.hpp>

#include "thread_pool.h"
#include "types.h"

namespace mooncake {

enum class MetadataOffloadWriteMode { CreateOnly, Replace };

// Each key maps to a file. The shared filesystem owns the namespace and
// file metadata, so writes do not require a Master replica descriptor.
class MetadataOffloadStorageBackend {
   public:
    // Returns a null backend when MOONCAKE_METADATA_OFFLOAD_ROOT is unset.
    static tl::expected<std::shared_ptr<MetadataOffloadStorageBackend>,
                        ErrorCode>
    OpenFromEnvironment(const std::string& tenant);

    // A metadata-only size hint. Each read reopens the key and verifies it.
    tl::expected<size_t, ErrorCode> Query(const std::string& key) const;
    tl::expected<void, ErrorCode> Read(
        const std::string& key, std::span<const Slice> slices,
        size_t expected_size, std::optional<uint64_t> offset = std::nullopt,
        uint64_t* verified_checksum = nullptr) const;

    // Revalidate a previously verified snapshot against the published file.
    tl::expected<void, ErrorCode> VerifyPublished(const std::string& key,
                                                  size_t size,
                                                  uint64_t checksum) const;

    // Remove the public name synchronously, then reclaim its private name.
    tl::expected<void, ErrorCode> Remove(const std::string& key);

    tl::expected<void, ErrorCode> Write(const std::string& key,
                                        std::span<const Slice> slices,
                                        MetadataOffloadWriteMode mode) const;

    // Slice descriptors are copied. Keep the payload alive and immutable
    // until the future is ready.
    [[nodiscard]] std::future<tl::expected<void, ErrorCode>> WriteAsync(
        const std::string& key, std::span<const Slice> slices,
        MetadataOffloadWriteMode mode) const;

   private:
    explicit MetadataOffloadStorageBackend(std::string root)
        : root_dir_(std::move(root)) {}

    const std::string root_dir_;
    ThreadPool cleanup_{1};
};

}  // namespace mooncake
