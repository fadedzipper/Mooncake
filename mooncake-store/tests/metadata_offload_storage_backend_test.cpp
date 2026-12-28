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

#include "local_ssd/manager.h"
#include "real_client.h"
#include "storage/metadata_offload/metadata_offload_storage_backend.h"
#include "storage/metadata_offload/metadata_offload_cache.h"
#include "test_server_helpers.h"

namespace mooncake::test {
namespace {
namespace fs = std::filesystem;
using Mode = MetadataOffloadWriteMode;

std::vector<Slice> Slices(std::string& data) {
    return {{data.data(), data.size()}};
}

class MetadataOffloadTest : public ::testing::Test {
   protected:
    void SetUp() override {
        if (const auto* old = std::getenv(kRoot)) saved = old;
        auto pattern =
            (fs::temp_directory_path() / "mc-offload-XXXXXX").string();
        ASSERT_NE(::mkdtemp(pattern.data()), nullptr);
        root = pattern;
        ASSERT_EQ(::setenv(kRoot, root.c_str(), 1), 0);
        auto opened =
            MetadataOffloadStorageBackend::OpenFromEnvironment("default");
        ASSERT_TRUE(opened && *opened);
        backend = *opened;
    }
    void TearDown() override {
        backend.reset();
        if (saved)
            ::setenv(kRoot, saved->c_str(), 1);
        else
            ::unsetenv(kRoot);
        if (!root.empty()) fs::remove_all(root);
    }

    static constexpr char kRoot[] = "MOONCAKE_METADATA_OFFLOAD_ROOT";
    std::optional<std::string> saved;
    fs::path root;
    std::shared_ptr<MetadataOffloadStorageBackend> backend;
};

// A probe only checks metadata. Reads validate the complete value, ranges
// honour slice boundaries, and a stale size cannot overwrite a small buffer.
TEST_F(MetadataOffloadTest, VerifyReadAndReplacement) {
    std::string value = "abcdefgh", out(9, '?');
    ASSERT_TRUE(backend->Write("abc", Slices(value), Mode::CreateOnly));
    ASSERT_EQ(backend->Query("abc").value(), value.size());
    std::vector<Slice> target{{out.data(), 2}, {out.data() + 2, 7}};
    ASSERT_TRUE(backend->Read("abc", target, value.size()));
    EXPECT_EQ(out, "abcdefgh?");
    std::string window(3, '?');
    ASSERT_TRUE(backend->Read("abc", Slices(window), value.size(), 2));
    EXPECT_EQ(window, "cde");
    EXPECT_EQ(backend->Read("abc", Slices(window), value.size(), 6).error(),
              ErrorCode::INVALID_PARAMS);

    const auto path = fs::directory_iterator(root / "ba" / "781")->path();
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    ASSERT_TRUE(file.seekp(24 + 3).put('z'));
    file.close();
    ASSERT_TRUE(backend->Query("abc"));
    EXPECT_EQ(backend->Read("abc", target, value.size()).error(),
              ErrorCode::CHECKSUM_MISMATCH);
    ASSERT_TRUE(backend->Write("abc", Slices(window), Mode::Replace));
    EXPECT_FALSE(backend->Read("abc", target, value.size()));
}

// A retired file may still be queued when a different value reuses its key.
// Neither cleanup nor an independent tenant may affect the replacement.
TEST_F(MetadataOffloadTest, RemoveRecreateAndTenantIsolation) {
    auto other = MetadataOffloadStorageBackend::OpenFromEnvironment("other");
    ASSERT_TRUE(other && *other);
    std::string a = "old", b = "new", dst(3, '?');
    ASSERT_TRUE(backend->Write("key", Slices(a), Mode::CreateOnly));
    EXPECT_EQ((*other)->Query("key").error(), ErrorCode::OBJECT_NOT_FOUND);
    ASSERT_TRUE(backend->Remove("key"));
    EXPECT_EQ(backend->Read("key", Slices(dst), 3).error(),
              ErrorCode::OBJECT_NOT_FOUND);
    ASSERT_TRUE(backend->Write("key", Slices(b), Mode::CreateOnly));
    backend.reset();
    auto reader = MetadataOffloadStorageBackend::OpenFromEnvironment("default");
    ASSERT_TRUE(reader && *reader);
    ASSERT_TRUE((*reader)->Read("key", Slices(dst), 3));
    EXPECT_EQ(dst, b);
    for (const auto& entry : fs::recursive_directory_iterator(root))
        EXPECT_EQ(entry.path().string().find(".deleted."), std::string::npos);
}

TEST(MetadataOffloadMailbox, ReplayUntilCompletionAndRespectCapacity) {
    LocalSsdManager queues;
    const UUID owner{1, 2};
    ASSERT_EQ(queues.RegisterClient(owner, true), ErrorCode::OK);
    const OffloadTaskItem task{"default", "k", 10, uint64_t{42}};
    ASSERT_EQ(queues.EnqueueOffload(owner, task, 1), ErrorCode::OK);
    for (int i = 0; i < 2; ++i) {
        auto batch = queues.SetOffloadingAndTakePending(owner, true);
        ASSERT_TRUE(batch);
        EXPECT_EQ(*batch, std::vector<OffloadTaskItem>{task});
    }
    EXPECT_FALSE(queues.CancelOffloadsIfAllPending({owner}, TenantId{}, "k"));
    EXPECT_EQ(queues.EnqueueOffload(owner, task, 1),
              ErrorCode::KEYS_ULTRA_LIMIT);
    EXPECT_TRUE(queues.RemoveOffload(owner, TenantId{}, "k"));
    EXPECT_TRUE(queues.SetOffloadingAndTakePending(owner, true)->empty());
    // Legacy SSD work is still drained only once.
    ASSERT_EQ(queues.EnqueueOffload(owner, {"default", "k", 10}, 1),
              ErrorCode::OK);
    EXPECT_EQ(queues.SetOffloadingAndTakePending(owner, true)->size(), 1u);
    EXPECT_TRUE(queues.SetOffloadingAndTakePending(owner, true)->empty());
}

// The descriptor is copyable within a client, but only the size crosses RPC.
TEST(MetadataOffloadDescriptorTest, LocalPinIsNotSerialized) {
    auto pin = std::make_shared<MetadataOffloadPin>();
    Replica::Descriptor desc{0, MetadataOffloadDescriptor{123, pin},
                             ReplicaStatus::COMPLETE};
    auto copy = desc;
    EXPECT_EQ(copy.metadata_offload()->pin, pin);
    auto decoded = struct_pack::deserialize<Replica::Descriptor>(
        struct_pack::serialize(desc));
    ASSERT_TRUE(decoded && decoded->metadata_offload());
    EXPECT_EQ(decoded->metadata_offload()->object_size, 123u);
    EXPECT_FALSE(decoded->metadata_offload()->pin);
}

// A range copy outlives End. The last reference protects the only block,
// which becomes reusable immediately after that copy finishes.
TEST_F(MetadataOffloadTest, OutstandingRangeHoldsAllocation) {
    MetadataOffloadCache cache(backend, 4096, 1, std::chrono::seconds(60));
    std::string data(4096, 'a');
    ASSERT_TRUE(backend->Write("a", Slices(data), Mode::CreateOnly));
    ASSERT_TRUE(backend->Write("b", Slices(data), Mode::CreateOnly));
    Replica::Descriptor range;
    {
        auto loaded = cache.Load("a", data.size()).get();
        ASSERT_TRUE(loaded);
        auto pin = std::make_shared<MetadataOffloadPin>();
        pin->buffer = *loaded;
        Replica::Descriptor session{0, MetadataOffloadDescriptor{4096, pin},
                                    ReplicaStatus::COMPLETE};
        range = session;
    }
    EXPECT_EQ(cache.Load("b", data.size()).get().error(),
              ErrorCode::NO_AVAILABLE_HANDLE);
    range = {};
    EXPECT_TRUE(cache.Load("b", data.size()).get());
}

// Reopening an idle entry verifies the published version. Under pressure
// the least recently used idle buffer goes first.
TEST_F(MetadataOffloadTest, VerifiedReuseAndLru) {
    MetadataOffloadCache cache(backend, 8192, 1, std::chrono::seconds(60));
    std::string value(4096, 'a');
    for (auto key : {"a", "b", "c"})
        ASSERT_TRUE(backend->Write(key, Slices(value), Mode::CreateOnly));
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
    ASSERT_TRUE(backend->Write("a", Slices(value), Mode::Replace));
    auto replacement = cache.Load("a", value.size()).get();
    ASSERT_TRUE(replacement);
    EXPECT_TRUE(first.expired());
    EXPECT_EQ(*static_cast<char*>((*replacement)->ptr()), 'x');
}

class MetadataOffloadClientTest : public MetadataOffloadTest {
   protected:
    void SetUp() override {
        MetadataOffloadTest::SetUp();
        if (const char* old = std::getenv(kHeartbeat)) saved_interval = old;
        ASSERT_EQ(::setenv(kHeartbeat, "1", 1), 0);
        ASSERT_TRUE(master.Start(InProcMasterConfigBuilder()
                                     .set_default_kv_lease_ttl(60000)
                                     .build()));
        real = RealClient::create();
        ASSERT_EQ(
            real->setup_real("127.0.0.1", "P2PHANDSHAKE", 16 << 20, 16 << 20,
                             "tcp", "", master.master_address()),
            0);
        client = real->client_;
        ASSERT_TRUE(client);
        config.metadata_offload_replica_num = 1;
    }
    void TearDown() override {
        client.reset();
        if (real) real->tearDownAll();
        real.reset();
        master.Stop();
        if (saved_interval)
            ::setenv(kHeartbeat, saved_interval->c_str(), 1);
        else
            ::unsetenv(kHeartbeat);
        MetadataOffloadTest::TearDown();
    }

    // File publication precedes the completion RPC. Simulate eviction only
    // once the owner has published and released its reference.
    bool EvictAfterOffload(const std::string& key) {
        using namespace std::chrono_literals;
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        do {
            if (backend->Query(key)) {
                auto result = master.service()->Remove(key, true);
                if (result) return true;
                if (result.error() != ErrorCode::OBJECT_HAS_REPLICATION_TASK)
                    return false;
            }
            std::this_thread::sleep_for(10ms);
        } while (std::chrono::steady_clock::now() < deadline);
        return false;
    }

    static constexpr char kHeartbeat[] =
        "MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS";
    std::optional<std::string> saved_interval;
    testing::InProcMaster master;
    std::shared_ptr<RealClient> real;
    std::shared_ptr<Client> client;
    ReplicateConfig config;
};

}  // namespace

class MetadataOffloadSessionTest : public MetadataOffloadClientTest {
   protected:
    void SetUp() override {
        for (const auto& [name, value] : settings) {
            if (auto* old = std::getenv(name)) saved_settings[name] = old;
            ASSERT_EQ(::setenv(name, value, 1), 0);
        }
        MetadataOffloadClientTest::SetUp();
    }
    void TearDown() override {
        MetadataOffloadClientTest::TearDown();
        for (const auto& [name, value] : settings) {
            auto old = saved_settings.find(name);
            if (old != saved_settings.end())
                ::setenv(name, old->second.c_str(), 1);
            else
                ::unsetenv(name);
        }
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
        ASSERT_TRUE(backend->Write("renew", Slices(value), Mode::CreateOnly));
        ASSERT_EQ(real->batch_get_session_start({"renew"})[0], 0);
        requests[0].lease_deadline = std::chrono::steady_clock::now();
        ASSERT_TRUE(real->invalidate_expired_get_session(requests[0], results));
        EXPECT_EQ(results[0], toInt(ErrorCode::LEASE_EXPIRED));
        EXPECT_EQ(real->batch_get_into_multi_buffer_ranges({"renew"}, {{&dst}},
                                                           {{1}}, {{0}})[0],
                  1);
        EXPECT_EQ(dst, 'f');
    }
    std::unordered_map<std::string, std::string> saved_settings;
    const std::pair<const char*, const char*> settings[3] = {
        {"MOONCAKE_METADATA_OFFLOAD_CACHE_SIZE", "8192"},
        {"MOONCAKE_METADATA_OFFLOAD_SESSION_TTL_MS", "500"},
        {"MOONCAKE_METADATA_OFFLOAD_READ_THREADS", "2"}};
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
    ASSERT_TRUE(backend->Write("key", Slices(value), Mode::CreateOnly));
    auto hint = client->Query("key");
    ASSERT_TRUE(hint && hint->MetadataOffload());
    EXPECT_FALSE(hint->MetadataOffload()->pin);
    EXPECT_FALSE(hint->replicas.front().is_dfs_replica());
    EXPECT_TRUE(real->get_replica_desc("key").empty());
    ASSERT_EQ(real->batch_get_session_start({"key", "key"}),
              (std::vector<int>{0, 0}));
    ASSERT_TRUE(backend->Remove("key"));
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
    ASSERT_TRUE(backend->Write("file", Slices(value), Mode::CreateOnly));
    ASSERT_EQ(real->register_buffer(memory.data(), memory.size()), 0);
    std::vector<std::string> keys{"file", "missing", "memory"};
    auto starts = real->batch_get_session_start(keys);
    ASSERT_EQ(starts,
              (std::vector<int>{
                  0, static_cast<int>(toInt(ErrorCode::OBJECT_NOT_FOUND)), 0}));
    ASSERT_TRUE(backend->Remove("file"));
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
        ASSERT_TRUE(backend->Write(key, Slices(data), Mode::CreateOnly));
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
    std::weak_ptr<MetadataOffloadPin> pin;
    {
        std::lock_guard lock(real->session_mutex_);
        pin = real->get_sessions_.at("a").MetadataOffload()->pin;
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
    ASSERT_TRUE(backend->Write("key", Slices(data), Mode::CreateOnly));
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
    ASSERT_TRUE(backend->Write("key", Slices(data), Mode::Replace));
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
    ASSERT_TRUE(backend->Write("abc", Slices(value), Mode::CreateOnly));
    const auto path = fs::directory_iterator(root / "ba" / "781")->path();
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    ASSERT_TRUE(file.seekp(24 + 3).put('z'));
    file.close();
    EXPECT_EQ(real->batch_get_session_start({"abc"})[0],
              toInt(ErrorCode::CHECKSUM_MISMATCH));
    ASSERT_TRUE(backend->Write("abc", Slices(value), Mode::Replace));
    EXPECT_EQ(real->batch_get_session_start({"abc"})[0], 0);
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
    ASSERT_TRUE(memory && !memory->MetadataOffload());
    ASSERT_EQ(memory->replicas.size(), 1u);
    EXPECT_TRUE(memory->replicas.front().is_memory_replica());
    ASSERT_TRUE(EvictAfterOffload("k"));
    auto hint = client->Query("k");
    ASSERT_TRUE(hint && hint->MetadataOffload());
    EXPECT_TRUE(hint->IsLeaseExpired());
    EXPECT_TRUE(client->QueryReadOnly("k").value().MetadataOffload());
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
    ASSERT_TRUE(backend->Write("pending", Slices(value), Mode::CreateOnly));
    const auto id = client->getClientId();
    ASSERT_TRUE(master.service()->PutStart(id, "pending", value.size(), {}));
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
    ASSERT_TRUE(EvictAfterOffload("file"));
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
    EXPECT_FALSE(query[0]->MetadataOffload());
    EXPECT_TRUE(query[1]->MetadataOffload());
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
    EXPECT_TRUE(backend->Query("memory"));
    EXPECT_FALSE(backend->Query("file"));
    EXPECT_EQ(client->RemoveAll(true).error(), ErrorCode::NOT_SUPPORTED);
    EXPECT_EQ(client->RemoveByRegex(".*", true).error(),
              ErrorCode::NOT_SUPPORTED);
}

// Switching a key to memory-only Upsert must not resurrect an older file.
TEST_F(MetadataOffloadClientTest, MemoryOnlyUpsertInvalidatesOldFile) {
    std::string value(4096, 'a');
    auto slices = Slices(value);
    ASSERT_TRUE(client->Upsert("k", slices, config));
    ASSERT_TRUE(backend->Query("k"));
    value.front() = 'b';
    ASSERT_TRUE(client->Upsert("k", slices, {}));
    ASSERT_TRUE(master.service()->Remove("k", true));
    EXPECT_EQ(client->Query("k").error(), ErrorCode::OBJECT_NOT_FOUND);
}
}  // namespace
}  // namespace mooncake::test
