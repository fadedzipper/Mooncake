#include <gtest/gtest.h>

#include <algorithm>
#include <barrier>
#include <chrono>
#include <cstdlib>
#include <thread>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "real_client.h"
#include "storage/distributed/distributed_storage_backend.h"
#include "storage/distributed/metadata_offload_session_cache.h"
#include "test_server_helpers.h"

namespace mooncake::test {
namespace {
namespace fs = std::filesystem;

std::vector<Slice> Slices(std::string& data) {
    return {{data.data(), data.size()}};
}

struct LegacyStorageConfig {
    std::string fsdir;
    bool enable_disk_eviction;
    uint64_t quota_bytes;
};

TEST(DfsModeTest, CompatibleStorageConfig) {
    LegacyStorageConfig legacy{"/legacy", false, 17};
    auto read = struct_pack::deserialize<GetStorageConfigResponse>(
        struct_pack::serialize(legacy));
    ASSERT_TRUE(read);
    EXPECT_FALSE(read->dfs_mode);
    EXPECT_EQ(read->fsdir, legacy.fsdir);
    read->dfs_mode = DfsManagementMode::METADATA_OFFLOAD;
    auto old = struct_pack::deserialize<LegacyStorageConfig>(
        struct_pack::serialize(*read));
    ASSERT_TRUE(old);
    EXPECT_EQ(old->fsdir, legacy.fsdir);
    EXPECT_EQ(old->enable_disk_eviction, legacy.enable_disk_eviction);
    EXPECT_EQ(old->quota_bytes, legacy.quota_bytes);
}

class MetadataOffloadStorageTest : public ::testing::Test {
   protected:
    void SetUp() override {
        auto pattern =
            (fs::temp_directory_path() / "mc-dfs-file-XXXXXX").string();
        ASSERT_NE(::mkdtemp(pattern.data()), nullptr);
        root = pattern;
        distributed.fsdir = root;
        distributed.fs_adapter_type = "posix";
        auto opened = DistributedStorageBackend::OpenMetadataOffloadStorage(
            distributed, "default");
        ASSERT_TRUE(opened);
        backend = *opened;
    }
    void TearDown() override {
        backend.reset();
        if (!root.empty()) fs::remove_all(root);
    }

    static DistributedFSDescriptor Hint(size_t size) {
        DistributedFSDescriptor hint;
        hint.object_size = size;
        hint.shard_idx = -1;
        return hint;
    }
    tl::expected<void, ErrorCode> Write(const std::string& key,
                                        std::vector<Slice> slices,
                                        DfsWriteMode write_mode) {
        size_t size = 0;
        for (const auto& slice : slices) size += slice.size;
        return backend->BatchWrite({{key, Hint(size), slices, write_mode}})
            .front();
    }
    tl::expected<void, ErrorCode> Read(const std::string& key,
                                       std::vector<Slice> slices, size_t size,
                                       std::optional<uint64_t> offset = {}) {
        return backend
            ->BatchRead({{key, Hint(size), slices, offset.value_or(0),
                          offset.has_value()}})
            .front();
    }
    tl::expected<void, ErrorCode> Remove(const std::string& key) {
        return backend->BatchDeleteObjects({&key, 1}).front();
    }
    DistributedStorageConfig distributed;
    fs::path root;
    std::shared_ptr<DistributedStorageBackend> backend;
};

// A probe only checks metadata. Reads validate the complete value, ranges
// honour slice boundaries, and a stale size cannot overwrite a small buffer.
TEST_F(MetadataOffloadStorageTest, VerifyReadAndReplacement) {
    std::string value = "abcdefgh", out(9, '?');
    ASSERT_TRUE(Write("abc", Slices(value), DfsWriteMode::kCreateOnly));
    ASSERT_EQ(backend->GetObjectDataSize("abc").value(), value.size());
    std::vector<Slice> target{{out.data(), 2}, {out.data() + 2, 7}};
    ASSERT_TRUE(Read("abc", target, value.size()));
    EXPECT_EQ(out, "abcdefgh?");
    std::string window(3, '?');
    ASSERT_TRUE(Read("abc", Slices(window), value.size(), 2));
    EXPECT_EQ(window, "cde");
    EXPECT_EQ(Read("abc", Slices(window), value.size(), 6).error(),
              ErrorCode::INVALID_PARAMS);

    const auto path = fs::directory_iterator(root / "ba" / "781")->path();
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    ASSERT_TRUE(file.seekp(24 + 3).put('z'));
    file.close();
    ASSERT_TRUE(backend->GetObjectDataSize("abc"));
    EXPECT_EQ(Read("abc", target, value.size()).error(),
              ErrorCode::CHECKSUM_MISMATCH);
    ASSERT_TRUE(Write("abc", Slices(window), DfsWriteMode::kCreateOrReplace));
    EXPECT_FALSE(Read("abc", target, value.size()));
}

// A retired name can be reused immediately, independently of other tenants.
TEST_F(MetadataOffloadStorageTest, RemoveRecreateAndTenantIsolation) {
    auto other = DistributedStorageBackend::OpenMetadataOffloadStorage(
        distributed, "other");
    ASSERT_TRUE(other && *other);
    std::string a = "old", b = "new", dst(3, '?');
    ASSERT_TRUE(Write("key", Slices(a), DfsWriteMode::kCreateOnly));
    EXPECT_FALSE((*other)->IsExist("key").value());
    ASSERT_TRUE(Remove("key"));
    EXPECT_EQ(Read("key", Slices(dst), 3).error(), ErrorCode::OBJECT_NOT_FOUND);
    ASSERT_TRUE(Write("key", Slices(b), DfsWriteMode::kCreateOnly));
    backend.reset();
    auto reader = DistributedStorageBackend::OpenMetadataOffloadStorage(
        distributed, "default");
    ASSERT_TRUE(reader && *reader);
    ASSERT_TRUE((*reader)->BatchRead({{"key", Hint(3), Slices(dst)}}).front());
    EXPECT_EQ(dst, b);
    for (const auto& entry : fs::recursive_directory_iterator(root))
        EXPECT_EQ(entry.path().string().find(".tmp."), std::string::npos);
}

TEST_F(MetadataOffloadStorageTest, RequiresPosixMountAndChecksLengths) {
    distributed.metadata_offload_enabled = true;
    distributed.shard_count = 0;
    distributed.allocator_type = "unrelated";
    EXPECT_TRUE(distributed.Validate());
    EXPECT_FALSE(distributed.ValidateForAllocator());
    std::string value = "one", other = "two", out(3, '?');
    auto writes = backend->BatchWrite({{"a", Hint(3), Slices(value)},
                                       {"bad", Hint(5), Slices(value)},
                                       {"b", Hint(3), Slices(other)}});
    ASSERT_EQ(writes.size(), 3u);
    EXPECT_TRUE(writes[0] && writes[2]);
    EXPECT_EQ(writes[1].error(), ErrorCode::INVALID_PARAMS);
    EXPECT_FALSE(backend->IsExist("bad").value());
    // Three-field requests keep Put semantics even when the key already exists.
    auto conflict = backend->BatchWrite({{"a", Hint(3), Slices(other)}});
    ASSERT_EQ(conflict.size(), 1u);
    EXPECT_EQ(conflict.front().error(), ErrorCode::CHECKSUM_MISMATCH);
    auto reads = backend->BatchRead(
        {{"missing", Hint(3), Slices(out)}, {"a", Hint(3), Slices(out)}});
    ASSERT_EQ(reads.size(), 2u);
    EXPECT_EQ(reads[0].error(), ErrorCode::OBJECT_NOT_FOUND);
    ASSERT_TRUE(reads[1]);
    EXPECT_EQ(out, value);
    const std::vector<std::string> keys{"b", "missing", "a"};
    auto deletes = backend->BatchDeleteObjects(keys);
    ASSERT_EQ(deletes.size(), 3u);
    EXPECT_TRUE(deletes[0] && deletes[2]);
    EXPECT_EQ(deletes[1].error(), ErrorCode::OBJECT_NOT_FOUND);
    distributed.fs_adapter_type = "hf3fs";
    EXPECT_FALSE(DistributedStorageBackend::OpenMetadataOffloadStorage(
        distributed, "default"));
    distributed.fs_adapter_type = "posix";
    distributed.fsdir = root / "missing";
    EXPECT_FALSE(DistributedStorageBackend::OpenMetadataOffloadStorage(
        distributed, "default"));
    EXPECT_FALSE(fs::exists(distributed.fsdir));
}

TEST_F(MetadataOffloadStorageTest, ConcurrentCreateOnlyDoesNotClobber) {
    std::string first(8192, 'a'), second(8192, 'b'), out(first.size(), '?');
    std::barrier start(2);
    auto race = [&](std::string& value) {
        start.arrive_and_wait();
        return Write("shared", Slices(value), DfsWriteMode::kCreateOnly);
    };
    auto other = std::async(std::launch::async, [&] { return race(first); });
    auto b = race(second);
    auto a = other.get();
    ASSERT_NE(a.has_value(), b.has_value());
    EXPECT_EQ((a ? b : a).error(), ErrorCode::CHECKSUM_MISMATCH);
    ASSERT_TRUE(Read("shared", Slices(out), out.size()));
    EXPECT_EQ(out, a ? first : second);
    EXPECT_TRUE(Write("shared", Slices(out), DfsWriteMode::kCreateOnly));
}

// A range copy outlives End. The last reference protects the only block,
// which becomes reusable immediately after that copy finishes.
TEST_F(MetadataOffloadStorageTest, OutstandingRangeHoldsAllocation) {
    MetadataOffloadSessionCache cache(backend, 4096, 1,
                                      std::chrono::seconds(60));
    std::string data(4096, 'a');
    ASSERT_TRUE(Write("a", Slices(data), DfsWriteMode::kCreateOnly));
    ASSERT_TRUE(Write("b", Slices(data), DfsWriteMode::kCreateOnly));
    std::optional<QueryResult> range;
    {
        auto loaded = cache.Load("a", data.size()).get();
        ASSERT_TRUE(loaded);
        auto pin = std::make_shared<MetadataOffloadSessionPin>();
        pin->buffer = *loaded;
        auto session = QueryResult::ForMetadataOffload("default", 4096, pin);
        range.emplace(session);
    }
    EXPECT_EQ(cache.Load("b", data.size()).get().error(),
              ErrorCode::NO_AVAILABLE_HANDLE);
    range.reset();
    EXPECT_TRUE(cache.Load("b", data.size()).get());
}

// Reopening an idle entry verifies the published version. Under pressure
// the least recently used idle buffer goes first.
TEST_F(MetadataOffloadStorageTest, VerifiedReuseAndLru) {
    MetadataOffloadSessionCache cache(backend, 8192, 1,
                                      std::chrono::seconds(60));
    std::string value(4096, 'a');
    for (auto key : {"a", "b", "c"})
        ASSERT_TRUE(Write(key, Slices(value), DfsWriteMode::kCreateOnly));
    auto a = cache.Load("a", value.size()).get().value();
    auto b = cache.Load("b", value.size()).get().value();
    std::weak_ptr<const BufferHandle> first = a, second = b;
    a.reset();
    b.reset();
    auto hit = cache.Load("a", value.size()).get().value();
    EXPECT_EQ(hit, first.lock());
    hit.reset();
    ASSERT_TRUE(cache.Load("c", value.size()).get());
    EXPECT_FALSE(first.expired());
    EXPECT_TRUE(second.expired());
    value[0] = 'x';
    ASSERT_TRUE(Write("a", Slices(value), DfsWriteMode::kCreateOrReplace));
    auto replacement = cache.Load("a", value.size()).get();
    ASSERT_TRUE(replacement);
    EXPECT_TRUE(first.expired());
    EXPECT_EQ(*static_cast<char*>((*replacement)->ptr()), 'x');
}

class MetadataOffloadClientTest : public MetadataOffloadStorageTest {
   protected:
    void SetUp() override {
        MetadataOffloadStorageTest::SetUp();
        Set("MOONCAKE_ENABLE_DFS", "1");
        Set("MOONCAKE_DFS_METADATA_OFFLOAD_ENABLED", "true");
        Set("MOONCAKE_DFS_FS_ADAPTER", "posix");
        Set("MOONCAKE_DFS_ROOT_DIR", root.c_str());
        Set("MOONCAKE_DFS_SHARD_COUNT", "0");
        ASSERT_TRUE(master.Start(InProcMasterConfigBuilder()
                                     .set_default_kv_lease_ttl(60000)
                                     .build()));
        // Different process configurations: the RPC, not the client's
        // local environment, determines who owns the shared files.
        ASSERT_EQ(::setenv("MOONCAKE_DFS_METADATA_OFFLOAD_ENABLED", "false", 1),
                  0);
        real = RealClient::create();
        ASSERT_EQ(
            real->setup_real("127.0.0.1", "P2PHANDSHAKE", 16 << 20, 16 << 20,
                             "tcp", "", master.master_address()),
            0);
        client = real->client_;
        ASSERT_TRUE(client);
        ASSERT_TRUE(client->UsesMetadataOffloadStorage());
        config.dfs_replica_num = 1;
    }
    void TearDown() override {
        client.reset();
        if (real) real->tearDownAll();
        real.reset();
        master.Stop();
        for (const auto& [name, value] : previous) {
            if (value)
                ::setenv(name.c_str(), value->c_str(), 1);
            else
                ::unsetenv(name.c_str());
        }
        MetadataOffloadStorageTest::TearDown();
    }

    void Set(const char* name, const char* value) {
        if (const auto* old = std::getenv(name))
            previous[name] = old;
        else
            previous[name] = std::nullopt;
        ASSERT_EQ(::setenv(name, value, 1), 0);
    }
    std::unordered_map<std::string, std::optional<std::string>> previous;
    testing::InProcMaster master;
    std::shared_ptr<RealClient> real;
    std::shared_ptr<Client> client;
    ReplicateConfig config;
};

}  // namespace

class MetadataOffloadSessionTest : public MetadataOffloadClientTest {
   protected:
    void SetUp() override {
        Set("MOONCAKE_DFS_SESSION_CACHE_SIZE", "8192");
        Set("MOONCAKE_DFS_SESSION_TTL_MS", "500");
        Set("MOONCAKE_DFS_SESSION_READ_THREADS", "2");
        MetadataOffloadClientTest::SetUp();
    }
    // Pause between admission and completion of a transfer on the old lease.
    void CheckLateExpiry() {
        std::string value(4096, 'm');
        ASSERT_EQ(real->put("renew", value), 0);
        ASSERT_EQ(real->batch_get_session_start({"renew"})[0], 0);
        std::vector<int> results(1);
        char dst{};
        auto requests = real->prepare_session_range_read_requests(
            {"renew"}, {{&dst}}, {{1}}, {{0}}, results);
        ASSERT_EQ(requests.size(), 1u);
        ASSERT_TRUE(requests[0].selected_replica.is_memory_replica());
        ASSERT_TRUE(master.service()->Remove("renew", true));
        value.front() = 'f';
        ASSERT_TRUE(Write("renew", Slices(value), DfsWriteMode::kCreateOnly));
        ASSERT_EQ(real->batch_get_session_start({"renew"})[0], 0);
        requests[0].lease_deadline = std::chrono::steady_clock::now();
        ASSERT_TRUE(real->invalidate_expired_get_session(requests[0], results));
        EXPECT_EQ(results[0], toInt(ErrorCode::LEASE_EXPIRED));
        EXPECT_EQ(real->batch_get_into_multi_buffer_ranges({"renew"}, {{&dst}},
                                                           {{1}}, {{0}})[0],
                  1);
        EXPECT_EQ(dst, 'f');
    }
};

namespace {
// An expired transfer from the old DRAM lease must not erase a newer pin.
TEST_F(MetadataOffloadSessionTest, LateLeaseExpiryPreservesNewSnapshot) {
    CheckLateExpiry();
}

// Simulate external GC after Start. Duplicates and retries keep the same
// snapshot, invalid ranges do not touch the destination, and End unpins it.
TEST_F(MetadataOffloadSessionTest, GcAfterStartAndRepeatedKeys) {
    std::string value = "0123456789abcdef", dst(7, '?');
    ASSERT_TRUE(Write("key", Slices(value), DfsWriteMode::kCreateOnly));
    auto hint = client->Query("key");
    ASSERT_TRUE(hint && hint->metadata_offload);
    EXPECT_FALSE(hint->metadata_offload->pin);
    EXPECT_TRUE(hint->IsLeaseExpired());
    EXPECT_TRUE(real->get_replica_desc("key").empty());
    ASSERT_EQ(real->batch_get_session_start({"key", "key"}),
              (std::vector<int>{0, 0}));
    ASSERT_TRUE(Remove("key"));
    ASSERT_EQ(real->batch_get_session_start({"key"}), std::vector<int>{0});
    auto invalid = real->batch_get_into_multi_buffer_ranges(
        {"key"}, {{dst.data()}}, {{7}}, {{10}});
    EXPECT_EQ(invalid[0], toInt(ErrorCode::INVALID_PARAMS));
    EXPECT_EQ(dst, "???????");
    auto result = real->batch_get_into_multi_buffer_ranges(
        {"key", "key"}, {{dst.data(), dst.data() + 2}, {dst.data() + 5}},
        {{2, 3}, {2}}, {{14, 2}, {10}});
    EXPECT_EQ(result, (std::vector<int>{5, 2}));
    EXPECT_EQ(dst, "ef234ab");
    EXPECT_EQ(real->batch_get_session_end({"key", "key"}), 0);
    EXPECT_EQ(real->batch_get_session_start({"key"})[0],
              toInt(ErrorCode::OBJECT_NOT_FOUND));
}

// A mixed Start preserves order and keeps both successful entries usable.
TEST_F(MetadataOffloadSessionTest, MixedBatchAndPartialFailure) {
    std::string value(4096, 'm'), memory(64, '?'), file(64, '?');
    ASSERT_EQ(real->put("memory", value), 0);
    std::fill(value.begin(), value.end(), 'f');
    ASSERT_TRUE(Write("file", Slices(value), DfsWriteMode::kCreateOnly));
    ASSERT_EQ(real->register_buffer(memory.data(), memory.size()), 0);
    std::vector<std::string> keys{"file", "missing", "memory"};
    auto starts = real->batch_get_session_start(keys);
    ASSERT_EQ(starts,
              (std::vector<int>{
                  0, static_cast<int>(toInt(ErrorCode::OBJECT_NOT_FOUND)), 0}));
    ASSERT_TRUE(Remove("file"));
    auto result = real->batch_get_into_multi_buffer_ranges(
        {"file", "memory"}, {{file.data()}, {memory.data()}}, {{64}, {64}},
        {{42}, {512}});
    EXPECT_EQ(result, (std::vector<int>{64, 64}));
    EXPECT_EQ(memory, std::string(64, 'm'));
    EXPECT_EQ(file, std::string(64, 'f'));
    EXPECT_EQ(real->batch_get_session_end(keys), 0);
    EXPECT_EQ(real->unregister_buffer(memory.data()), 0);
}

// A read extends the idle deadline. A full pool cannot steal a pin, but
// an abandoned Session stops blocking allocation after the last access.
TEST_F(MetadataOffloadSessionTest, SlidingTimeoutAndCapacity) {
    using namespace std::chrono_literals;
    std::string data(8192, 'a'), out(2, '?');
    for (auto key : {"a", "b"})
        ASSERT_TRUE(Write(key, Slices(data), DfsWriteMode::kCreateOnly));
    ASSERT_EQ(real->batch_get_session_start({"a"})[0], 0);
    auto read = [&] {
        return real->batch_get_into_multi_buffer_ranges({"a"}, {{out.data()}},
                                                        {{2}}, {{0}})[0];
    };
    std::this_thread::sleep_for(300ms);
    ASSERT_EQ(read(), 2);
    std::this_thread::sleep_for(300ms);
    EXPECT_EQ(real->batch_get_session_start({"b"})[0],
              toInt(ErrorCode::NO_AVAILABLE_HANDLE));
    EXPECT_EQ(read(), 2);
    std::weak_ptr<MetadataOffloadSessionPin> pin;
    {
        std::lock_guard lock(real->session_mutex_);
        pin = real->get_sessions_.at("a").metadata_offload->pin;
    }
    // The background reaper must release abandoned sessions without another
    // Start, a range request or pressure from the allocator.
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    while (!pin.expired() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(10ms);
    EXPECT_TRUE(pin.expired());
    EXPECT_EQ(real->batch_get_session_start({"b"})[0], 0);
    EXPECT_LT(read(), 0);
    real->batch_get_session_end({"b"});
    EXPECT_EQ(real->batch_get_session_start({"a"})[0], 0);
}

// Concurrent starts share the one available allocation. Replacing the
// file cannot change an active snapshot, but the next Session sees it.
TEST_F(MetadataOffloadSessionTest, ConcurrentStartAndEqualSizeReplacement) {
    std::string data(8192, 'x');
    ASSERT_TRUE(Write("key", Slices(data), DfsWriteMode::kCreateOnly));
    std::barrier gate(8);
    std::vector<std::jthread> threads;
    for (int i = 0; i < 8; ++i) {
        threads.emplace_back([&] {
            gate.arrive_and_wait();
            EXPECT_EQ(real->batch_get_session_start({"key"})[0], 0);
        });
    }
    threads.clear();
    data[0] = 'y';
    ASSERT_TRUE(Write("key", Slices(data), DfsWriteMode::kCreateOrReplace));
    char dst{};
    auto read = [&] {
        return real->batch_get_into_multi_buffer_ranges({"key"}, {{&dst}},
                                                        {{1}}, {{0}})[0];
    };
    ASSERT_EQ(read(), 1);
    EXPECT_EQ(dst, 'x');
    real->batch_get_session_end({"key"});
    ASSERT_EQ(real->batch_get_session_start({"key"})[0], 0);
    ASSERT_EQ(read(), 1);
    EXPECT_EQ(dst, 'y');
}

// A failed CRC must not publish a session or retain the allocation.
TEST_F(MetadataOffloadSessionTest, ChecksumErrorDoesNotPin) {
    std::string value(8192, 'k');
    ASSERT_TRUE(Write("abc", Slices(value), DfsWriteMode::kCreateOnly));
    const auto path = fs::directory_iterator(root / "ba" / "781")->path();
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    ASSERT_TRUE(file.seekp(24 + 3).put('z'));
    file.close();
    EXPECT_EQ(real->batch_get_session_start({"abc"})[0],
              toInt(ErrorCode::CHECKSUM_MISMATCH));
    ASSERT_TRUE(Write("abc", Slices(value), DfsWriteMode::kCreateOrReplace));
    EXPECT_EQ(real->batch_get_session_start({"abc"})[0], 0);
}

TEST_F(MetadataOffloadClientTest, RejectsMasterDfsReservations) {
    auto service = master.service();
    auto response = service->GetStorageConfig();
    ASSERT_TRUE(response);
    EXPECT_EQ(response->dfs_mode, DfsManagementMode::METADATA_OFFLOAD);
    EXPECT_EQ(client->GetDfsStorageBackend()->GetStorageMode(),
              DistributedStorageMode::kMetadataOffloadStorage);
    EXPECT_FALSE(service->GetDfsShardCount());
    EXPECT_TRUE(fs::is_empty(root));
    EXPECT_EQ(
        service->PutStart(client->getClientId(), "bad", 42, config).error(),
        ErrorCode::INVALID_PARAMS);
    std::string value(4096, 'x');
    auto slices = Slices(value);
    config.dfs_replica_num = 2;
    EXPECT_EQ(client->Put("bad", slices, config).error(),
              ErrorCode::INVALID_PARAMS);
    EXPECT_FALSE(service->GetReplicaList("bad"));
    EXPECT_FALSE(backend->GetObjectDataSize("bad"));
    ASSERT_TRUE(client->Put("dram", slices, {}));
    EXPECT_FALSE(backend->GetObjectDataSize("dram"));
}

TEST_F(MetadataOffloadClientTest, MetadataOffloadOnlyPutUpsertAndBatch) {
    config.replica_num = 0;
    std::string a = "abcdef", b = "uvwxyz", dst(a.size(), '?');
    auto first = Slices(a), second = Slices(b), out = Slices(dst);
    ASSERT_TRUE(client->Put("one", first, config));
    EXPECT_EQ(master.service()->GetReplicaList("one").error(),
              ErrorCode::OBJECT_NOT_FOUND);
    ASSERT_TRUE(client->Upsert("one", second, config));
    ASSERT_TRUE(client->Get("one", out));
    EXPECT_EQ(dst, b);
    auto hint = client->Query("one");
    ASSERT_TRUE(hint && hint->metadata_offload);
    std::string window(3, '?');
    auto view = Slices(window);
    ASSERT_TRUE(client->Get("one", *hint, view, 1));
    EXPECT_EQ(window, b.substr(1, 3));
    EXPECT_EQ(client->Get("one", *hint, view, 4).error(),
              ErrorCode::INVALID_PARAMS);

    std::vector<std::vector<Slice>> slices{first, second, first};
    std::vector<std::string> keys{"two", "two", "three"};
    for (const auto& result : client->BatchPut(keys, slices, config))
        ASSERT_TRUE(result);
    ASSERT_TRUE(client->Get("two", out));
    EXPECT_EQ(dst, a);
    for (const auto& result : client->BatchUpsert(keys, slices, config))
        ASSERT_TRUE(result);
    ASSERT_TRUE(client->Get("two", out));
    EXPECT_EQ(dst, b);
    EXPECT_FALSE(master.service()->GetReplicaList("two"));
    EXPECT_FALSE(master.service()->GetReplicaList("three"));
    EXPECT_TRUE(client->Remove("two", true));
    EXPECT_FALSE(client->IsExist("two").value());
}

TEST_F(MetadataOffloadClientTest, RevokeFailedFileAndKeepSuccessfulSibling) {
    std::string a(4096, 'a'), b(4096, 'b');
    // "hello" hashes into the 2c directory. Block only that path.
    std::ofstream(root / "2c").close();
    std::vector<std::vector<Slice>> slices{Slices(a), Slices(b)};
    auto results = client->BatchPut({"hello", "abc"}, slices, config);
    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0].error(), ErrorCode::FILE_OPEN_FAIL);
    ASSERT_TRUE(results[1]);
    EXPECT_FALSE(master.service()->GetReplicaList("hello"));
    EXPECT_TRUE(master.service()->GetReplicaList("abc"));
    EXPECT_EQ(client->Query("hello").error(), ErrorCode::FILE_READ_FAIL);
    EXPECT_EQ(client->IsExist("hello").error(), ErrorCode::FILE_READ_FAIL);
    ASSERT_TRUE(Remove("abc"));
    ASSERT_TRUE(client->Put("abc", slices[0], config));
    std::string dst(b.size(), '?');
    ASSERT_TRUE(Read("abc", Slices(dst), dst.size()));
    EXPECT_EQ(dst, b);
}

// Removing only the Master copy simulates eviction. Local file hints must
// survive RealClient filtering and must never be reusable as leased locations.
TEST_F(MetadataOffloadClientTest, EvictionReadAndExplicitRemove) {
    std::string value(4096, 'x'), dst(value.size(), '?');
    auto target = Slices(dst);
    std::string input = value;
    auto input_slices = Slices(input);
    ASSERT_TRUE(client->Put("k", input_slices, config));
    std::fill(input.begin(), input.end(), 'y');
    auto memory = client->Query("k");
    ASSERT_TRUE(memory && !memory->metadata_offload);
    ASSERT_EQ(memory->replicas.size(), 1u);
    EXPECT_TRUE(memory->replicas.front().is_memory_replica());
    ASSERT_TRUE(backend->GetObjectDataSize("k"));
    ASSERT_TRUE(master.service()->Remove("k", true));
    auto hint = client->Query("k");
    ASSERT_TRUE(hint && hint->metadata_offload);
    EXPECT_TRUE(hint->IsLeaseExpired());
    EXPECT_TRUE(client->QueryReadOnly("k").value().metadata_offload);
    EXPECT_TRUE(client->IsExist("k").value());
    EXPECT_TRUE(client->ProbeKey("k").value());
    EXPECT_EQ(real->getSize("k"), static_cast<int64_t>(value.size()));
    ASSERT_EQ(real->get_into("k", dst.data(), dst.size()), dst.size());
    EXPECT_EQ(value, dst);
    auto buffer = real->get_buffer("k");
    ASSERT_TRUE(buffer);
    EXPECT_EQ(std::string(static_cast<char*>(buffer->ptr()), buffer->size()),
              value);
    auto* data = static_cast<char*>(buffer->ptr());
    std::fill_n(data, value.size(), '?');
    auto sizes = real->batch_get_into_multi_buffers(
        {"k"}, {{data, data + 1024}}, {{1024, value.size() - 1024}}, false);
    ASSERT_EQ(sizes.size(), 1u);
    ASSERT_EQ(sizes.front(), static_cast<int>(value.size()));
    EXPECT_EQ(std::string(data, buffer->size()), value);
    ASSERT_TRUE(client->Remove("k", true));
    EXPECT_FALSE(client->IsExist("k").value());
    EXPECT_EQ(client->Get("k", *hint, target).error(),
              ErrorCode::OBJECT_NOT_FOUND);
    EXPECT_EQ(client->Remove("k", true).error(), ErrorCode::OBJECT_NOT_FOUND);
}

// A Master reservation still in progress must not expose an older file.
TEST_F(MetadataOffloadClientTest, InFlightWriteIsNotAMiss) {
    std::string value(4096, 'a');
    ASSERT_TRUE(Write("pending", Slices(value), DfsWriteMode::kCreateOnly));
    const auto id = client->getClientId();
    ASSERT_TRUE(master.service()->PutStart(id, "pending", value.size(), {}));
    EXPECT_FALSE(client->IsExist("pending").value());
    EXPECT_FALSE(
        client->BatchProbeKey({"pending"}, GrantLeasePolicy{})[0].value());
    EXPECT_EQ(client->Query("pending").error(),
              ErrorCode::REPLICA_IS_NOT_READY);
    EXPECT_EQ(client->BatchQuery({"pending"}).front().error(),
              ErrorCode::REPLICA_IS_NOT_READY);
    ASSERT_TRUE(master.service()->PutRevoke(id, "pending"));
}

// Mixed memory, file and missing results keep order. A refused Master delete
// must preserve the file, while a file-only key is still removed.
TEST_F(MetadataOffloadClientTest, MixedBatchAndLeaseRefusal) {
    std::string a(4096, 'a'), b(4096, 'b'), x(a.size(), '?'), y(b.size(), '?');
    std::vector<std::string> keys{"memory", "file"};
    std::vector<std::vector<Slice>> src{Slices(a), Slices(b)};
    auto put = client->BatchPut(keys, src, config);
    ASSERT_TRUE(put[0] && put[1]);
    ASSERT_TRUE(master.service()->Remove("file", true));
    keys.push_back("absent");
    const auto hits = client->BatchIsExist(keys);
    const auto probes = client->BatchProbeKey(keys, GrantLeasePolicy{});
    for (const auto& results : {hits, probes}) {
        ASSERT_EQ(results.size(), keys.size());
        EXPECT_TRUE(results[0].value() && results[1].value() &&
                    !results[2].value());
    }
    auto query = client->BatchQuery(keys);
    ASSERT_TRUE(query[0] && query[1]);
    EXPECT_FALSE(query[0]->metadata_offload);
    EXPECT_TRUE(query[1]->metadata_offload);
    EXPECT_EQ(query[2].error(), ErrorCode::OBJECT_NOT_FOUND);
    std::unordered_map<std::string, std::vector<Slice>> targets{
        {"memory", Slices(x)}, {"file", Slices(y)}};
    auto read = client->BatchGet(keys, targets);
    ASSERT_TRUE(read[0] && read[1]);
    EXPECT_EQ(read[2].error(), ErrorCode::OBJECT_NOT_FOUND);
    EXPECT_EQ(x, a);
    EXPECT_EQ(y, b);
    const auto removed = client->BatchRemove(keys, false);
    EXPECT_EQ(removed[0].error(), ErrorCode::OBJECT_HAS_LEASE);
    EXPECT_TRUE(removed[1]);
    EXPECT_EQ(removed[2].error(), ErrorCode::OBJECT_NOT_FOUND);
    EXPECT_TRUE(backend->GetObjectDataSize("memory"));
    EXPECT_FALSE(backend->GetObjectDataSize("file"));
    EXPECT_EQ(client->RemoveAll(true).error(), ErrorCode::NOT_SUPPORTED);
    EXPECT_EQ(client->RemoveByRegex(".*", true).error(),
              ErrorCode::NOT_SUPPORTED);
}

// Switching a key to memory-only Upsert must not resurrect an older file.
TEST_F(MetadataOffloadClientTest, MemoryOnlyUpsertInvalidatesOldFile) {
    std::string value(4096, 'a');
    auto slices = Slices(value);
    ASSERT_TRUE(client->Upsert("k", slices, config));
    ASSERT_TRUE(backend->GetObjectDataSize("k"));
    value.front() = 'b';
    ASSERT_TRUE(client->Upsert("k", slices, {}));
    ASSERT_TRUE(master.service()->Remove("k", true));
    EXPECT_EQ(client->Query("k").error(), ErrorCode::OBJECT_NOT_FOUND);
}
}  // namespace
}  // namespace mooncake::test
