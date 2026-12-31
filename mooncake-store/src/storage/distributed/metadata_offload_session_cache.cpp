#include "storage/distributed/metadata_offload_session_cache.h"

namespace mooncake {

MetadataOffloadSessionCache::MetadataOffloadSessionCache(
    std::shared_ptr<DistributedStorageBackend> backend, size_t capacity,
    size_t threads, std::chrono::milliseconds ttl)
    : ttl(ttl),
      backend_(std::move(backend)),
      // Keep the snapshot on the host even in a USE_VRAM_SEGMENT build.
      allocator_(ClientBufferAllocator::create(
          capacity, "", false, std::make_shared<SystemDmaAllocator>())),
      readers_(threads) {}

std::future<MetadataOffloadSessionCache::Result>
MetadataOffloadSessionCache::Load(std::string key, size_t size) {
    auto task = std::make_shared<std::packaged_task<Result()>>(
        [this, key = std::move(key), size] { return LoadSync(key, size); });
    auto result = task->get_future();
    readers_.enqueue([task] { (*task)(); });
    return result;
}

std::optional<BufferHandle> MetadataOffloadSessionCache::AllocateLocked(
    size_t size) {
    if (size > allocator_->size()) return std::nullopt;
    auto allocation = allocator_->allocate(size);
    auto it = lru_.end();
    while (!allocation && it != lru_.begin()) {
        --it;
        // New references can only be obtained under mutex_. Even after
        // Session End an in-flight scatter may still own the buffer.
        if (it->buffer.use_count() != 1) continue;
        index_.erase(it->key);
        it = lru_.erase(it);
        allocation = allocator_->allocate(size);
    }
    return allocation;
}

MetadataOffloadSessionCache::Result MetadataOffloadSessionCache::LoadSync(
    const std::string& key, size_t size) {
    Buffer cached;
    uint64_t checksum = 0;
    {
        std::lock_guard lock(mutex_);
        auto it = index_.find(key);
        if (it != index_.end()) {
            cached = it->second->buffer;
            checksum = it->second->checksum;
        }
    }

    // The same key can be replaced with a different value of equal size.
    // A later Start must revalidate the published file, unlike a Range read.
    if (cached && cached->size() == size) {
        auto verified =
            backend_->metadata_offload_storage_->Verify(key, size, checksum);
        if (verified) {
            std::lock_guard lock(mutex_);
            auto it = index_.find(key);
            if (it != index_.end() && it->second->buffer == cached)
                lru_.splice(lru_.begin(), lru_, it->second);
            return cached;
        }
        if (verified.error() != ErrorCode::CHECKSUM_MISMATCH)
            return tl::unexpected(verified.error());
    }

    std::optional<BufferHandle> allocation;
    {
        std::lock_guard lock(mutex_);
        auto it = index_.find(key);
        if (it != index_.end() && it->second->buffer == cached) {
            lru_.erase(it->second);
            index_.erase(it);
        }
        cached.reset();
        allocation = AllocateLocked(size);
    }
    if (!allocation) return tl::unexpected(ErrorCode::NO_AVAILABLE_HANDLE);
    DfsReadRequest request;
    request.key = key;
    request.descriptor.object_size = size;
    request.descriptor.shard_idx = -1;
    request.slices.emplace_back(allocation->ptr(), size);
    auto read = backend_->metadata_offload_storage_->Read(request, &checksum);
    if (!read) return tl::unexpected(read.error());

    auto buffer = std::make_shared<BufferHandle>(std::move(*allocation));
    std::lock_guard lock(mutex_);
    // An End can cancel this Start while its read is still outstanding.
    // Do not replace another Start's entry or leave an unindexed LRU node.
    lru_.push_front({key, buffer, checksum});
    try {
        if (!index_.emplace(key, lru_.begin()).second) lru_.pop_front();
    } catch (...) {
        lru_.pop_front();
        throw;
    }
    return Buffer(std::move(buffer));
}

}  // namespace mooncake
