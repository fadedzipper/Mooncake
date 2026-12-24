#include <gtest/gtest.h>

#include <atomic>
#include <barrier>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>

#include "client_service.h"
#include "common/client_buffer_allocation.h"
#include "real_client.h"
#include "test_server_helpers.h"

namespace mooncake::test {
namespace {
namespace fs = std::filesystem;
using Mode = DfsKvBackend::WriteMode;

std::vector<Slice> Slices(std::string& value) {
    return {{value.data(), value.size()}};
}

class DfsKvTest : public ::testing::Test {
   protected:
    void SetUp() override {
        auto dir = (fs::temp_directory_path() / "mc-kv-XXXXXX").string();
        ASSERT_NE(::mkdtemp(dir.data()), nullptr);
        root = dir;
        auto opened = DfsKvBackend::Open(root);
        ASSERT_TRUE(opened);
        dfs = std::move(*opened);
    }
    void TearDown() override {
        dfs.reset();
        if (!root.empty()) fs::remove_all(root);
    }

    std::string root;
    std::unique_ptr<DfsKvBackend> dfs;
};

// Without a Master, two clients share an opaque key, but other tenants cannot.
TEST_F(DfsKvTest, IndependentClientsAndLayout) {
    auto second = DfsKvBackend::Open(root);
    auto other = DfsKvBackend::Open(root, "other");
    ASSERT_TRUE(second && other);
    std::string key("abc");
    std::string a = "first", b = "second";
    std::vector<Slice> parts{{a.data(), a.size()}, {b.data(), b.size()}};
    ASSERT_TRUE(dfs->Write(key, parts));
    EXPECT_TRUE(
        fs::exists(fs::path(root) / "ba/781/"
                                    "ba7816bf8f01cfea414140de5dae2223b00361a396"
                                    "177a9cb410ff61f20015ad.data"));
    auto size = (*second)->Query(key);
    ASSERT_TRUE(size);
    EXPECT_EQ(*size, a.size() + b.size());
    std::string dst(*size, '?');
    ASSERT_TRUE((*second)->Read(key, Slices(dst)));
    EXPECT_EQ(dst, a + b);
    EXPECT_EQ((*other)->Query(key).error(), ErrorCode::OBJECT_NOT_FOUND);
    EXPECT_TRUE(dfs->Write(key, parts));
    EXPECT_EQ(dfs->Write(key, Slices(b)).error(), ErrorCode::CHECKSUM_MISMATCH);
    ASSERT_TRUE(dfs->Write(key, Slices(b), Mode::Replace));
    EXPECT_FALSE((*second)->Read(key, Slices(dst), *size));
    const std::string binary("../x\0y", 6);
    ASSERT_TRUE(dfs->Write(binary, Slices(b)));
    EXPECT_TRUE((*second)->Query(binary));
    EXPECT_FALSE((*second)->Query("../x"));
}

// A GC race is a miss. Damaged data, invalid buffers and missing mounts are
// errors.
TEST_F(DfsKvTest, MissingAndDamagedFiles) {
    EXPECT_FALSE(DfsKvBackend::Open(root + "/absent"));
    EXPECT_FALSE(DfsKvBackend::Open("relative"));
    std::string value = "payload";
    ASSERT_TRUE(dfs->Write("broken", Slices(value)));
    std::string small(2, '?');
    EXPECT_FALSE(dfs->Read("broken", Slices(small)));
    fs::path file;
    for (const auto& e : fs::recursive_directory_iterator(root)) {
        if (e.path().extension() == ".data") file = e.path();
    }
    ASSERT_FALSE(file.empty());
    std::fstream out(file, std::ios::in | std::ios::out | std::ios::binary);
    out.seekp(-9, std::ios::end);
    out.put('!');
    out.close();
    EXPECT_EQ(dfs->Read("broken", Slices(value)).error(),
              ErrorCode::CHECKSUM_MISMATCH);
    fs::resize_file(file, 1);
    EXPECT_EQ(dfs->Query("broken").error(), ErrorCode::FILE_READ_FAIL);
    fs::remove(file);
    EXPECT_EQ(dfs->Read("broken", Slices(value)).error(),
              ErrorCode::OBJECT_NOT_FOUND);
}

// Concurrent replace exposes one complete version. Retired names never target
// the next Put, including while the cleanup queue drains during destruction.
TEST_F(DfsKvTest, ConcurrentReplaceAndImmediateReuse) {
    auto other = DfsKvBackend::Open(root);
    ASSERT_TRUE(other);
    std::string a(65536, 'a'), b(65536, 'b'), dst(a.size(), '?');
    ASSERT_TRUE(dfs->Write("k", Slices(a)));
    std::atomic<bool> ok{true};
    std::thread writer([&] {
        for (int i = 0; i < 32; ++i) {
            if (!(*other)->Write("k", Slices(i % 2 ? a : b), Mode::Replace)) {
                ok = false;
            }
        }
    });
    for (int i = 0; i < 32; ++i) {
        if (!dfs->Read("k", Slices(dst)) || (dst != a && dst != b)) ok = false;
    }
    writer.join();
    ASSERT_TRUE(ok);
    for (int i = 0; i < 32; ++i) {
        ASSERT_TRUE(dfs->Remove("k"));
        ASSERT_FALSE((*other)->Query("k"));
        ASSERT_TRUE((*other)->Write("k", Slices(b)));
    }
    dfs.reset();
    ASSERT_TRUE((*other)->Read("k", Slices(dst)));
    EXPECT_EQ(dst, b);
    for (const auto& e : fs::recursive_directory_iterator(root)) {
        EXPECT_EQ(e.path().string().find(".deleted."), std::string::npos);
        EXPECT_EQ(e.path().string().find(".tmp."), std::string::npos);
    }
}

class DfsKvClientTest : public DfsKvTest {
   protected:
    void SetUp() override {
        DfsKvTest::SetUp();
        if (const auto* env = ::getenv(kRoot)) saved = env;
        ::unsetenv(kRoot);
        ASSERT_TRUE(master.Start(InProcMasterConfigBuilder().build()));
        auto plain = Client::Create("127.0.0.1:18591", "P2PHANDSHAKE", "tcp",
                                    std::nullopt, master.master_address());
        ASSERT_TRUE(plain);
        provider = *plain;
        ASSERT_FALSE(provider->UsesDfsKv());
        segment = allocate_buffer_allocator_memory(kSegment);
        ASSERT_NE(segment, nullptr);
        ASSERT_TRUE(provider->MountSegment(segment, kSegment, "tcp"));
        ::setenv(kRoot, root.c_str(), 1);
        auto enabled = Client::Create("127.0.0.1:18592", "P2PHANDSHAKE", "tcp",
                                      std::nullopt, master.master_address());
        ASSERT_TRUE(enabled);
        client = *enabled;
        ASSERT_TRUE(client->UsesDfsKv());
    }
    void TearDown() override {
        if (saved)
            ::setenv(kRoot, saved->c_str(), 1);
        else
            ::unsetenv(kRoot);
        client.reset();
        if (provider && segment)
            (void)provider->UnmountSegment(segment, kSegment);
        provider.reset();
        master.Stop();
        std::free(segment);
        DfsKvTest::TearDown();
    }

    static constexpr auto kRoot = "MOONCAKE_DFS_KV_ROOT";
    static constexpr size_t kSegment = 16 * 1024 * 1024;
    std::optional<std::string> saved;
    testing::InProcMaster master;
    std::shared_ptr<Client> client, provider;
    void* segment = nullptr;
};

// Master sees only MEMORY. A client without DFS removes only the DRAM copy.
TEST_F(DfsKvClientTest, PutUpsertEvictAndRemove) {
    std::string value(4096, 'a'), updated(8192, 'b'), dst(updated.size(), '?');
    auto slices = Slices(value), next = Slices(updated), target = Slices(dst);
    ASSERT_TRUE(client->Put("k", slices, {}));
    auto q = provider->Query("k");
    ASSERT_TRUE(q);
    ASSERT_EQ(q->replicas.size(), 1u);
    EXPECT_TRUE(q->replicas.front().is_memory_replica());
    ASSERT_TRUE(dfs->Read("k", target));
    EXPECT_EQ(dst.substr(0, value.size()), value);
    ASSERT_TRUE(client->Upsert("k", next, {}));
    ASSERT_TRUE(provider->Remove("k", true));
    ASSERT_FALSE(provider->Query("k"));
    ASSERT_TRUE(client->IsExist("k").value());
    auto local = client->Query("k");
    ASSERT_TRUE(local);
    EXPECT_TRUE(local->client_dfs);
    EXPECT_TRUE(local->IsLeaseExpired());
    ASSERT_TRUE(client->Get("k", target));
    EXPECT_EQ(dst, updated);
    ASSERT_TRUE(client->Remove("k", true));
    EXPECT_FALSE(client->IsExist("k").value());
    EXPECT_EQ(client->Get("k", *local, target).error(),
              ErrorCode::OBJECT_NOT_FOUND);
    ASSERT_TRUE(client->Put("k", slices, {}));
    ASSERT_TRUE(client->Remove("k", true));
    EXPECT_FALSE(provider->Query("k"));
    EXPECT_FALSE(dfs->Query("k"));
}

// Duplicate Put must repair a missing file from committed DRAM, not its input.
TEST_F(DfsKvClientTest, DuplicatePutRepairsEvictedFile) {
    std::string a(4096, 'a'), b(4096, 'b'), dst(4096, '?');
    auto original = Slices(a), duplicate = Slices(b);
    ASSERT_TRUE(client->Put("dup", original, {}));
    ASSERT_TRUE(dfs->Remove("dup"));
    ASSERT_TRUE(client->Put("dup", duplicate, {}));
    ASSERT_TRUE(dfs->Read("dup", Slices(dst)));
    EXPECT_EQ(dst, a);
}

// Mixed batches keep order, reject conflicting modes and leave leased files
// intact.
TEST_F(DfsKvClientTest, MixedBatchAndLeaseRefusal) {
    std::string a(4096, 'a'), b(4096, 'b'), x(4096, '?'), y(4096, '?');
    std::vector<std::vector<Slice>> slices{Slices(a), Slices(b)};
    std::vector<std::string> keys{"a", "b"};
    auto written = client->BatchPut(keys, slices, {});
    ASSERT_TRUE(written[0] && written[1]);
    std::swap(slices[0], slices[1]);
    auto updated = client->BatchUpsert(keys, slices, {});
    ASSERT_TRUE(updated[0] && updated[1]);
    ASSERT_TRUE(provider->Remove("b", true));
    keys.push_back("absent");
    EXPECT_TRUE(client->ProbeKey("b").value());
    auto probed = client->BatchProbeKey(keys, GrantLeasePolicy{});
    ASSERT_EQ(probed.size(), keys.size());
    EXPECT_TRUE(probed[0].value() && probed[1].value() && !probed[2].value());
    auto queried = client->BatchQuery(keys);
    ASSERT_TRUE(queried[0] && queried[1]);
    EXPECT_FALSE(queried[0]->client_dfs);
    EXPECT_TRUE(queried[1]->client_dfs);
    EXPECT_EQ(queried[2].error(), ErrorCode::OBJECT_NOT_FOUND);
    auto exists = client->BatchIsExist(keys);
    EXPECT_TRUE(exists[0].value() && exists[1].value() && !exists[2].value());
    std::unordered_map<std::string, std::vector<Slice>> targets{
        {"a", Slices(x)}, {"b", Slices(y)}};
    auto read = client->BatchGet(keys, targets);
    ASSERT_TRUE(read[0] && read[1]);
    EXPECT_EQ(read[2].error(), ErrorCode::OBJECT_NOT_FOUND);
    EXPECT_EQ(x, b);
    EXPECT_EQ(y, a);
    EXPECT_EQ(client->Remove("a", false).error(), ErrorCode::OBJECT_HAS_LEASE);
    EXPECT_TRUE(dfs->Query("a"));
    auto removed = client->BatchRemove(keys, true);
    EXPECT_TRUE(removed[0] && removed[1]);
    EXPECT_EQ(removed[2].error(), ErrorCode::OBJECT_NOT_FOUND);
    ReplicateConfig invalid;
    invalid.dfs_replica_num = 1;
    EXPECT_EQ(client->Put("bad", slices[0], invalid).error(),
              ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(client->RemoveAll(true).error(), ErrorCode::NOT_SUPPORTED);
}

// The second key cannot publish a new conflicting value. Only its DRAM
// reservation is revoked, and its original DFS object remains readable.
TEST_F(DfsKvClientTest, PerKeyPublicationFailure) {
    std::string a(4096, 'a'), b(4096, 'b'), dst(4096, '?');
    ASSERT_TRUE(dfs->Write("exists", Slices(a)));
    std::vector<std::vector<Slice>> slices{Slices(b), Slices(b)};
    auto results = client->BatchPut({"new", "exists"}, slices, {});
    ASSERT_TRUE(results[0]);
    EXPECT_EQ(results[1].error(), ErrorCode::CHECKSUM_MISMATCH);
    EXPECT_TRUE(provider->Query("new"));
    EXPECT_FALSE(provider->Query("exists"));
    ASSERT_TRUE(dfs->Read("exists", Slices(dst)));
    EXPECT_EQ(dst, a);
}

// Duplicates in one batch retain Put-first and Upsert-last semantics.
TEST_F(DfsKvClientTest, DuplicateBatchKeys) {
    std::string a(4096, 'a'), b(4096, 'b'), mem(4096, '?'), file(4096, '?');
    std::vector<std::vector<Slice>> both{Slices(a), Slices(b)};
    auto put = client->BatchPut({"left", "left"}, both, {});
    ASSERT_TRUE(put[0] && put[1]);
    ASSERT_TRUE(dfs->Read("left", Slices(file)));
    EXPECT_EQ(file, a);
    auto replace = client->BatchUpsert({"left", "left"}, both, {});
    ASSERT_TRUE(replace[0] && replace[1]);
    ASSERT_TRUE(dfs->Read("left", Slices(file)));
    EXPECT_EQ(file, b);
    auto target = Slices(mem);
    ASSERT_TRUE(provider->Get("left", target));
    EXPECT_EQ(mem, b);
    EXPECT_FALSE(fs::exists(fs::path(root) / ".mc-kv.lock"));
}

// Multiple writers can publish the same bytes concurrently. No coordination
// file is needed, and readers see complete data after the writes finish.
TEST_F(DfsKvTest, ConcurrentIdenticalWrites) {
    auto other = DfsKvBackend::Open(root);
    ASSERT_TRUE(other);
    std::string value(65536, 'a'), dst(value.size(), '?');
    auto slices = Slices(value);
    std::barrier start(2);
    auto run = [&](DfsKvBackend& backend) {
        for (int i = 0; i < 16; ++i) {
            const auto key = std::to_string(i);
            start.arrive_and_wait();
            EXPECT_TRUE(backend.Write(key, slices));
            start.arrive_and_wait();
            EXPECT_TRUE(backend.Write(key, slices, Mode::Replace));
        }
    };
    std::thread thread([&] { run(**other); });
    run(*dfs);
    thread.join();
    for (int i = 0; i < 16; ++i) {
        ASSERT_TRUE(dfs->Read(std::to_string(i), Slices(dst)));
        EXPECT_EQ(dst, value);
    }
    EXPECT_FALSE(fs::exists(fs::path(root) / ".mc-kv.lock"));
}

// A GC race returns a miss. A failed prepare must revoke the DRAM reservation
// and a storage path error must not be masked as an ordinary miss.
TEST_F(DfsKvClientTest, GcAfterProbeAndFailedPreparation) {
    std::string value(4096, 'a'), dst(4096, '?');
    auto slices = Slices(value), target = Slices(dst);
    ASSERT_TRUE(dfs->Write("abc", slices));
    auto hint = client->Query("abc");
    ASSERT_TRUE(hint && hint->client_dfs);
    ASSERT_TRUE(dfs->Remove("abc"));
    EXPECT_EQ(client->Get("abc", *hint, target).error(),
              ErrorCode::OBJECT_NOT_FOUND);
    // An ordinary file in place of a shard directory prevents temp creation.
    std::ofstream obstruction(fs::path(root) / "2c");
    obstruction.close();
    EXPECT_EQ(client->Put("hello", slices, {}).error(),
              ErrorCode::FILE_OPEN_FAIL);
    EXPECT_FALSE(provider->Query("hello"));
    EXPECT_EQ(client->IsExist("hello").error(), ErrorCode::FILE_READ_FAIL);
}

// Exercise the Python-facing allocator and scatter paths on a DFS-only hit.
TEST_F(DfsKvClientTest, RealClientRead) {
    auto reader = RealClient::create();
    ASSERT_EQ(reader->setup_real("127.0.0.1:18593", "P2PHANDSHAKE", 0, kSegment,
                                 "tcp", "", master.master_address()),
              0);
    std::string a(4096, 'a'), dst(a.size(), '?');
    ASSERT_TRUE(dfs->Write("key", Slices(a)));
    auto buffer = reader->get_buffer("key");
    ASSERT_NE(buffer, nullptr);
    EXPECT_EQ(buffer->size(), a.size());
    EXPECT_EQ(std::memcmp(buffer->ptr(), a.data(), a.size()), 0);
    auto batch = reader->batch_get_buffer({"absent", "key"});
    ASSERT_EQ(batch.size(), 2u);
    EXPECT_EQ(batch[0], nullptr);
    ASSERT_NE(batch[1], nullptr);
    EXPECT_EQ(std::memcmp(batch[1]->ptr(), a.data(), a.size()), 0);
    EXPECT_EQ(reader->get_into("key", dst.data(), dst.size()),
              static_cast<int64_t>(a.size()));
    EXPECT_EQ(dst, a);
    std::fill(dst.begin(), dst.end(), '?');
    auto lengths = reader->batch_get_into({"key"}, {dst.data()}, {dst.size()});
    EXPECT_EQ(lengths.front(), static_cast<int64_t>(a.size()));
    EXPECT_EQ(dst, a);
    auto* out = static_cast<char*>(buffer->ptr());
    std::memset(out, 0, a.size());
    auto sizes = reader->batch_get_into_multi_buffers(
        {"key"}, {{out, out + 1024}}, {{1024, a.size() - 1024}}, false);
    ASSERT_EQ(sizes.size(), 1u);
    EXPECT_EQ(sizes[0], static_cast<int>(a.size()));
    EXPECT_EQ(std::memcmp(out, a.data(), a.size()), 0);
}

}  // namespace
}  // namespace mooncake::test
