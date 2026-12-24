#pragma once

#include <memory>
#include <span>
#include <string>
#include <utility>
#include <ylt/util/tl/expected.hpp>

#include "thread_pool.h"
#include "types.h"

namespace mooncake {

// Client-owned file-per-key cache. Concurrent writers of one key are
// expected to supply identical data. Remove and writes are not ordered.
class DfsKvBackend {
   public:
    enum class WriteMode { CreateOnly, Replace };

    static tl::expected<std::unique_ptr<DfsKvBackend>, ErrorCode> Open(
        const std::string& root, const std::string& tenant = {});

    tl::expected<size_t, ErrorCode> Query(const std::string& key) const;
    tl::expected<void, ErrorCode> Read(const std::string& key,
                                       std::span<const Slice> slices,
                                       size_t expected_size = 0) const;
    tl::expected<void, ErrorCode> Write(const std::string& key,
                                        std::span<const Slice> slices,
                                        WriteMode mode = WriteMode::CreateOnly);
    tl::expected<void, ErrorCode> Remove(const std::string& key);

   private:
    // Client prepares the file in parallel with DRAM and publishes after both
    // succeed.
    friend class Client;
    explicit DfsKvBackend(std::string root) : root_(std::move(root)) {}

    struct Pending {
        std::string path;
        std::string temp;
        size_t size = 0;
        uint64_t checksum = 0;
        ~Pending();
    };

    std::string PathForKey(const std::string& key) const;
    tl::expected<std::unique_ptr<Pending>, ErrorCode> Prepare(
        const std::string& key, std::span<const Slice> slices) const;
    tl::expected<void, ErrorCode> Publish(const std::string& key,
                                          Pending& pending, WriteMode mode);

    const std::string root_;
    ThreadPool cleanup_{1};
};

}  // namespace mooncake
