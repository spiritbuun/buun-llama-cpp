#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <cstdio>
#include <string>

// staging buffer size for direct I/O reads, 64MB works well for NVMe drives
#define LLAMA_DIRECT_IO_BUFFER_SIZE (64 * 1024 * 1024)

struct llama_file;
struct llama_mmap;
struct llama_mlock;

using llama_files  = std::vector<std::unique_ptr<llama_file>>;
using llama_mmaps  = std::vector<std::unique_ptr<llama_mmap>>;
using llama_mlocks = std::vector<std::unique_ptr<llama_mlock>>;

struct llama_file {
    llama_file(const char * fname, const char * mode, bool use_direct_io = false);
    llama_file(FILE * file);
    ~llama_file();

    // Disposable disk backing, owned until the last mapping/handle is closed.
    static const bool TEMP_SUPPORTED;
    static std::unique_ptr<llama_file> create_temp(const std::string & directory);
    void sync_write(); // drain buffered writes without changing the file position
    void finish_write();

    size_t tell() const;
    size_t size() const;

    int file_id() const; // fileno overload

    void seek(size_t offset, int whence) const;

    void read_raw(void * ptr, size_t len);
    void read_raw_unsafe(void * ptr, size_t len);
    void read_aligned_chunk(void * dest, size_t size);
    uint32_t read_u32();

    void write_raw(const void * ptr, size_t len) const;
    void write_u32(uint32_t val) const;

    size_t read_alignment() const;
    bool has_direct_io() const;
    // Best-effort read-ahead hint for this open handle; false restores NORMAL.
    void advise_random(bool enabled) const;
private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mmap {
    // list of [first, last) byte ranges within a file
    using ranges = std::vector<std::pair<size_t, size_t>>;

    llama_mmap(const llama_mmap &) = delete;
    llama_mmap(struct llama_file * file, size_t prefetch = (size_t) -1, bool numa = false,
               const ranges & lazy_ranges = {});
    ~llama_mmap();

    size_t size() const;
    void * addr() const;

    void unmap_fragment(size_t first, size_t last);
    // Best-effort hint over a live mapped range; false restores NORMAL.
    void advise_random(size_t first, size_t last, bool enabled) const;
    // Best-effort: map [first, last) now if it is page-cached, so its first touch does not fault.
    bool populate(size_t first, size_t last) const;
    // Linux: replace the pages of [first, last) with an anonymous copy read from file, at the same
    // addresses, so page-cache reclaim cannot evict them; false leaves the mapping as it was.
    bool make_resident(const struct llama_file * file, size_t first, size_t last);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mlock {
    llama_mlock();
    ~llama_mlock();

    void init(void * ptr);
    void grow_to(size_t target_size);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_memory_range {
    const void * addr;
    size_t size;
};

using llama_memory_ranges = std::vector<llama_memory_range>;

// Prefetch the host pages covering these memory ranges.
void llama_prefetch(llama_memory_ranges mr);
// The same on a background thread, in call order; llama_prefetch_wait() returns once every queued prefetch is issued.
void llama_prefetch_async(llama_memory_ranges mr);
void llama_prefetch_wait();

size_t llama_path_max();
