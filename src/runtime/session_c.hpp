#pragma once
#include <cstdint>
extern "C" {
const char* ra_source_error();
int ra_source_open(const char*,const std::uint8_t*,std::uint64_t,void**);
void ra_source_close(void*);
int ra_source_now(void*,std::uint64_t*);
int ra_source_submit(void*,std::uint64_t,std::uint64_t,std::uint64_t,int,std::uint64_t*);
int ra_source_resolve(void*,std::uint64_t,std::uint8_t*,std::uint64_t,std::uint64_t*,std::uint64_t*,int*);
const char* ra_source_stats(void*);
}
