#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

struct ggml_tensor;

class llama_io_write_i {
public:
    llama_io_write_i() = default;
    virtual ~llama_io_write_i() = default;

    virtual void write(const void * src, size_t size) = 0;
    virtual void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // bytes written so far
    virtual size_t n_bytes() = 0;

    void write_string(const std::string & str);
};

class llama_io_read_i {
public:
    llama_io_read_i() = default;
    virtual ~llama_io_read_i() = default;

    virtual void read(void * dst, size_t size) = 0;
    virtual void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // drop tensor data that has been read but not yet applied (e.g. when a restore fails)
    virtual void discard() {}

    // bytes read so far
    virtual size_t n_bytes() = 0;

    // remaining unread bytes in the underlying source, or SIZE_MAX if unknown
    virtual size_t remaining_bytes() const { return SIZE_MAX; }

    // whether read_tensor() consumes tensor payload bytes from this stream
    // (false for on-device readers whose tensor copies live in separate device buffers)
    virtual bool tensors_in_stream() const { return true; }

    // non-consuming lookahead of up to `size` bytes; returns false if unavailable or too few bytes remain
    virtual bool peek(void * dst, size_t size) const {
        (void) dst;
        (void) size;
        return false;
    }

    // lookahead permitted even on deprecated unsized host readers when the caller has proven
    // the destination format mandates at least `size` upcoming bytes
    virtual bool peek_unbounded(void * dst, size_t size) const {
        return peek(dst, size);
    }

    void read_string(std::string & str);
};
