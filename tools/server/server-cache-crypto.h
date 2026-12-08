#pragma once

// multi-stage encryption for the prompt cache (--cache-disk-key), OpenSSL only
//
// stage keys are derived from the arg:
//   master = SHA256(key)
//   K_disk = HMAC-SHA256(master, "lcp-disk-v1") - files at rest
//   K_ram  = HMAC-SHA256(master, "lcp-ram-v1")  - states in the RAM cache
// data is decrypted and re-encrypted at every stage boundary (disk <-> RAM <-> KV)
// sealed blob layout: nonce(12) | ciphertext | tag(16), AES-256-GCM

#include <array>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef SERVER_CACHE_CRYPTO
#include <openssl/evp.h>
#include <openssl/hmac.h>
#include <openssl/rand.h>
#include <openssl/sha.h>
#endif

struct server_cache_crypto {
    static constexpr size_t SEAL_OVERHEAD = 12 + 16; // nonce + tag

    bool enabled = false;

#ifdef SERVER_CACHE_CRYPTO
    std::array<uint8_t, 32> k_disk{};
    std::array<uint8_t, 32> k_ram{};
#endif
    std::string tok_disk;
    std::string tok_ram;

    static bool available() {
#ifdef SERVER_CACHE_CRYPTO
        return true;
#else
        return false;
#endif
    }

    void init(const std::string & key) {
        if (key.empty()) {
            return;
        }
        if (!available()) {
            throw std::runtime_error("--cache-disk-key requires a build with SSL support");
        }
#ifdef SERVER_CACHE_CRYPTO
        uint8_t master[32];
        SHA256((const uint8_t *) key.data(), key.size(), master);

        unsigned int len = 0;
        HMAC(EVP_sha256(), master, 32, (const uint8_t *) "lcp-disk-v1", 11, k_disk.data(), &len);
        HMAC(EVP_sha256(), master, 32, (const uint8_t *) "lcp-ram-v1",  10, k_ram.data(),  &len);

        tok_disk = fp(k_disk);
        tok_ram  = fp(k_ram);

        enabled = true;
#endif
    }

#ifdef SERVER_CACHE_CRYPTO
    static std::string fp(const std::array<uint8_t, 32> & k) {
        static const char hex[] = "0123456789abcdef";
        std::string res;
        for (size_t i = 0; i < 4; i++) {
            res += hex[k[i] >> 4];
            res += hex[k[i] & 0xf];
        }
        return res;
    }

    // seal into a raw buffer of size n + SEAL_OVERHEAD
    void seal_raw(const std::array<uint8_t, 32> & k, const uint8_t * in, size_t n, uint8_t * out) const {
        if (RAND_bytes(out, 12) != 1) {
            throw std::runtime_error("RAND_bytes failed");
        }
        EVP_CIPHER_CTX * ctx = EVP_CIPHER_CTX_new();
        int len = 0;
        size_t total = 0;
        bool ok = ctx != nullptr &&
            EVP_EncryptInit_ex(ctx, EVP_aes_256_gcm(), nullptr, k.data(), out) == 1 &&
            EVP_EncryptUpdate(ctx, out + 12, &len, in, (int) n) == 1;
        total = len;
        if (ok) {
            ok = EVP_EncryptFinal_ex(ctx, out + 12 + total, &len) == 1;
            total += len;
        }
        if (ok) {
            ok = EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_GET_TAG, 16, out + 12 + total) == 1;
        }
        EVP_CIPHER_CTX_free(ctx);
        if (!ok) {
            throw std::runtime_error("encryption failed");
        }
    }

    // open a sealed blob of size n, plaintext is n - SEAL_OVERHEAD
    void open_raw(const std::array<uint8_t, 32> & k, const uint8_t * in, size_t n, uint8_t * out) const {
        if (n < SEAL_OVERHEAD) {
            throw std::runtime_error("sealed blob too small");
        }
        const size_t ct = n - SEAL_OVERHEAD;
        EVP_CIPHER_CTX * ctx = EVP_CIPHER_CTX_new();
        int len = 0;
        bool ok = ctx != nullptr &&
            EVP_DecryptInit_ex(ctx, EVP_aes_256_gcm(), nullptr, k.data(), in) == 1 &&
            EVP_DecryptUpdate(ctx, out, &len, in + 12, (int) ct) == 1;
        const size_t total = len;
        if (ok) {
            ok = EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, 16, (void *) (in + 12 + ct)) == 1;
        }
        if (ok) {
            ok = EVP_DecryptFinal_ex(ctx, out + total, &len) == 1;
        }
        EVP_CIPHER_CTX_free(ctx);
        if (!ok) {
            throw std::runtime_error("decryption failed (wrong key or corrupt data)");
        }
    }
#endif

    // RAM-state helpers, no-op when disabled, empty blobs stay empty
    template <typename V>
    void seal_ram(const V & in, V & out) const {
#ifdef SERVER_CACHE_CRYPTO
        if (!enabled || in.empty()) {
            out = in;
            return;
        }
        out.resize(in.size() + SEAL_OVERHEAD);
        seal_raw(k_ram, in.data(), in.size(), out.data());
#else
        out = in;
#endif
    }

    template <typename V>
    void open_ram(const V & in, V & out) const {
#ifdef SERVER_CACHE_CRYPTO
        if (!enabled || in.empty()) {
            out = in;
            return;
        }
        if (in.size() < SEAL_OVERHEAD) {
            throw std::runtime_error("sealed blob too small");
        }
        out.resize(in.size() - SEAL_OVERHEAD);
        open_raw(k_ram, in.data(), in.size(), out.data());
#else
        out = in;
#endif
    }
};

// streaming AES-256-GCM for the large payload stage of a cache file
#ifdef SERVER_CACHE_CRYPTO
struct server_cache_gcm_writer {
    std::ofstream & out;
    EVP_CIPHER_CTX * ctx = nullptr;

    server_cache_gcm_writer(std::ofstream & out, const std::array<uint8_t, 32> & k) : out(out) {
        uint8_t nonce[12];
        if (RAND_bytes(nonce, 12) != 1) {
            throw std::runtime_error("RAND_bytes failed");
        }
        out.write((const char *) nonce, 12);
        ctx = EVP_CIPHER_CTX_new();
        if (ctx == nullptr || EVP_EncryptInit_ex(ctx, EVP_aes_256_gcm(), nullptr, k.data(), nonce) != 1) {
            EVP_CIPHER_CTX_free(ctx);
            throw std::runtime_error("encryption init failed");
        }
    }

    ~server_cache_gcm_writer() {
        EVP_CIPHER_CTX_free(ctx);
    }

    void write(const void * data, size_t n) {
        std::vector<uint8_t> buf(n);
        int len = 0;
        if (EVP_EncryptUpdate(ctx, buf.data(), &len, (const uint8_t *) data, (int) n) != 1) {
            throw std::runtime_error("encryption failed");
        }
        out.write((const char *) buf.data(), len);
    }

    void finish() {
        uint8_t tail[32];
        int len = 0;
        if (EVP_EncryptFinal_ex(ctx, tail, &len) != 1) {
            throw std::runtime_error("encryption final failed");
        }
        out.write((const char *) tail, len);
        if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_GET_TAG, 16, tail) != 1) {
            throw std::runtime_error("encryption tag failed");
        }
        out.write((const char *) tail, 16);
    }
};

struct server_cache_gcm_reader {
    std::ifstream & in;
    EVP_CIPHER_CTX * ctx = nullptr;

    server_cache_gcm_reader(std::ifstream & in, const std::array<uint8_t, 32> & k) : in(in) {
        uint8_t nonce[12];
        in.read((char *) nonce, 12);
        if (!in.good()) {
            throw std::runtime_error("unexpected end of file");
        }
        ctx = EVP_CIPHER_CTX_new();
        if (ctx == nullptr || EVP_DecryptInit_ex(ctx, EVP_aes_256_gcm(), nullptr, k.data(), nonce) != 1) {
            EVP_CIPHER_CTX_free(ctx);
            throw std::runtime_error("decryption init failed");
        }
    }

    ~server_cache_gcm_reader() {
        EVP_CIPHER_CTX_free(ctx);
    }

    void read(void * data, size_t n) {
        std::vector<uint8_t> buf(n);
        in.read((char *) buf.data(), n);
        if (!in.good()) {
            throw std::runtime_error("unexpected end of file");
        }
        int len = 0;
        if (EVP_DecryptUpdate(ctx, (uint8_t *) data, &len, buf.data(), (int) n) != 1) {
            throw std::runtime_error("decryption failed");
        }
    }

    // verify the tag at the end of the payload
    void finish() {
        uint8_t tag[16];
        in.read((char *) tag, 16);
        if (!in.good()) {
            throw std::runtime_error("unexpected end of file");
        }
        int len = 0;
        uint8_t tail[32];
        if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, 16, tag) != 1 ||
                EVP_DecryptFinal_ex(ctx, tail, &len) != 1) {
            throw std::runtime_error("decryption failed (wrong key or corrupt data)");
        }
    }
};
#endif
