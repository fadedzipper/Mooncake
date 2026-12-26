#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "real_client.h"
#include "storage/metadata_offload/metadata_offload_storage_backend.h"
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

class MetadataOffloadClientTest : public MetadataOffloadTest {
   protected:
    void SetUp() override {
        MetadataOffloadTest::SetUp();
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
        MetadataOffloadTest::TearDown();
    }
    testing::InProcMaster master;
    std::shared_ptr<RealClient> real;
    std::shared_ptr<Client> client;
    ReplicateConfig config;
};

// Removing only the Master copy simulates eviction. Local file hints must
// survive RealClient filtering and must never be reusable as leased locations.
TEST_F(MetadataOffloadClientTest, EvictionReadAndExplicitRemove) {
    std::string value(4096, 'x'), dst(value.size(), '?');
    auto src = Slices(value), target = Slices(dst);
    ASSERT_TRUE(client->Put("k", src, config));
    ASSERT_FALSE(client->Query("k").value().metadata_offload);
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
    ASSERT_TRUE(client->Put("k", slices, config));
    ASSERT_TRUE(backend->Query("k"));
    value.front() = 'b';
    ASSERT_TRUE(client->Upsert("k", slices, {}));
    ASSERT_TRUE(master.service()->Remove("k", true));
    EXPECT_EQ(client->Query("k").error(), ErrorCode::OBJECT_NOT_FOUND);
}
}  // namespace
}  // namespace mooncake::test
