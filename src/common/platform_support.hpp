#pragma once
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#include <nlohmann/json.hpp>
#include <array>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpu_ra {
using Json = nlohmann::ordered_json;
namespace fs = std::filesystem;
inline void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
inline std::string file_sha256(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    require(input.is_open(), "cannot read " + path.u8string());
    struct Hash {
        BCRYPT_ALG_HANDLE algorithm{};
        BCRYPT_HASH_HANDLE hash{};
        ~Hash() { if(hash) BCryptDestroyHash(hash); if(algorithm) BCryptCloseAlgorithmProvider(algorithm,0); }
    } state;
    require(BCryptOpenAlgorithmProvider(&state.algorithm,BCRYPT_SHA256_ALGORITHM,nullptr,0)>=0 &&
            BCryptCreateHash(state.algorithm,&state.hash,nullptr,0,nullptr,0,0)>=0,"SHA-256 initialization");
    std::vector<unsigned char> block(1024*1024);
    while (input) {
        input.read(reinterpret_cast<char*>(block.data()),block.size());
        const auto n=input.gcount();
        if (n) require(BCryptHashData(state.hash,block.data(),ULONG(n),0)>=0,"SHA-256 update");
    }
    require(input.eof() && !input.bad(),"file read error");
    std::array<unsigned char,32> digest{};
    require(BCryptFinishHash(state.hash,digest.data(),ULONG(digest.size()),0)>=0,"SHA-256 finish");
    const char digits[]="0123456789abcdef";
    std::string hex;
    for(auto b:digest) { hex+=digits[b>>4]; hex+=digits[b&15]; }
    return hex;
}
inline Json read_json(const fs::path& p) {
    std::ifstream f(p,std::ios::binary); require(f.is_open(),"cannot open " + p.u8string());
    return Json::parse(f);
}
inline void write_json(const fs::path& p, const Json& v) {
    std::ofstream f(p,std::ios::binary); f.exceptions(std::ios::badbit | std::ios::failbit);
    f<<v.dump(2)<<'\n'; f.close();
}
inline void new_directory(const fs::path& dir) {
    if (!dir.empty()) require(fs::create_directories(dir),"output directory already exists: "+dir.u8string());
}
inline fs::path loaded_module(const wchar_t* name) {
    auto h=GetModuleHandleW(name);
    require(h!=nullptr,"Windows module is not loaded");
    std::vector<wchar_t> path(32768);
    DWORD n=GetModuleFileNameW(h,path.data(),DWORD(path.size()));
    require(n && n<path.size(),"cannot resolve loaded module");
    return std::wstring(path.data(),n);
}
inline int windows_main(int argc,wchar_t** wide,int (*command)(int,char**)) {
    std::vector<std::string> strings;
    strings.reserve(argc);
    for(int i=0;i<argc;++i) {
        const int size=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,wide[i],-1,nullptr,0,nullptr,nullptr);
        require(size>0,"invalid Windows command-line text");
        std::string utf8(size,char(0));
        require(WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,wide[i],-1,utf8.data(),size,nullptr,nullptr)==size,
                "cannot encode command line as UTF-8");
        utf8.pop_back();
        strings.push_back(std::move(utf8));
    }
    std::vector<char*> argv;
    for(auto& value:strings) argv.push_back(value.data());
    argv.push_back(nullptr);
    return command(argc,argv.data());
}

}
