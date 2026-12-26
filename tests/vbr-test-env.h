#pragma once

#include <cstdlib>
#include <string>

struct test_env {
    const char * name;
    bool present;
    std::string saved;
    explicit test_env(const char * n) : name(n), present(std::getenv(n) != nullptr),
        saved(present ? std::getenv(n) : "") { set(nullptr); }
    void set(const char * value) const {
#ifdef _WIN32
        _putenv_s(name, value ? value : "");
#else
        if (value) { setenv(name, value, 1); } else { unsetenv(name); }
#endif
    }
    ~test_env() { set(present ? saved.c_str() : nullptr); }
};
