#pragma once

#include <chrono>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "client_buffer.h"
#include "storage/metadata_offload/metadata_offload_storage_backend.h"

namespace mooncake {

// The Session and outstanding range requests share this pin. Only the
// Session table, under session_mutex_, reads or extends the idle deadline.
struct MetadataOffloadPin {
    std::shared_ptr<const BufferHandle> buffer;
    std::chrono::steady_clock::time_point idle_deadline;
};

// Private to one RealClient and its tenant. Only complete, CRC-verified
// payloads enter the LRU. The pool is independent of the transfer arena.
class MetadataOffloadCache {
   public:
    using Buffer = std::shared_ptr<const BufferHandle>;
    using Result = tl::expected<Buffer, ErrorCode>;

    MetadataOffloadCache(std::shared_ptr<MetadataOffloadStorageBackend> backend,
                         size_t capacity, size_t threads,
                         std::chrono::milliseconds ttl);
    std::future<Result> Load(std::string key, size_t size);
    const std::chrono::milliseconds ttl;

   private:
    struct Entry {
        std::string key;
        Buffer buffer;
        uint64_t checksum;
    };

    Result LoadSync(const std::string& key, size_t size);
    std::optional<BufferHandle> AllocateLocked(size_t size);

    std::shared_ptr<MetadataOffloadStorageBackend> backend_;
    std::shared_ptr<ClientBufferAllocator> allocator_;
    std::mutex mutex_;
    std::list<Entry> lru_;
    std::unordered_map<std::string, std::list<Entry>::iterator> index_;
    // Destroy first to drain jobs before the allocator and backend go away.
    ThreadPool readers_;
};

}  // namespace mooncake
