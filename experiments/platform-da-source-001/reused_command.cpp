#include "selected_image.hpp"
#include <fstream>
#include <iostream>

using namespace hbf_eventlab;
using gpu_ra::SelectedImage;
using Bytes=SelectedImage::Bytes;

namespace {
void check(bool value,const char* message) {if(!value) throw std::runtime_error(message);}

// Contract fixture: a transport may recycle its channel-local command number
// after assessment. Parent 1 keeps the old pinned extent across this reuse.
struct ReusingCommands final : gpu_ra::ReadMappingSink {
    SelectedImage& image;
    bool measuring=false;
    explicit ReusingCommands(SelectedImage& data):image(data) {}
    void freeze(const GpuRemappedInterleaver& mapping) override {image.freeze(mapping);measuring=true;}
    void observe(const StatisticsEvent& event) override {
        if(measuring) {
            if(auto* start=std::get_if<StatAttemptStarted>(&event)) {
                auto copy=*start;copy.command.id.value=13;image.observe(copy);return;
            }
            if(auto* selected=std::get_if<StatReadSourceSelected>(&event)) {
                auto copy=*selected;copy.command.second.value=13;image.observe(copy);return;
            }
        }
        image.observe(event);
    }
    void bind(U64 parent,U64 global,U64 address,U64 bytes,bool merged) override {
        image.bind(parent,global,address,bytes,merged);
    }
};
}

int main(int argc,char** argv) {
    if(argc!=2) return 2;
    try {
        const auto config=std::filesystem::u8path(argv[1]);
        std::ifstream in(config);
        auto settings=gpu_ra::read_media_settings(nlohmann::json::parse(in),config.parent_path());
        Bytes first(96,0x31),second(128,0x8c);
        for(std::size_t i=0;i<second.size();++i) second[i]^=i;
        SelectedImage image(settings,0,first,2,true);
        image.add_object(8192,second);
        bool overlap=false;
        try {image.add_object(8192,Bytes{7});} catch(const std::invalid_argument&) {overlap=true;}
        check(overlap,"overlap accepted");
        ReusingCommands port(image);settings.data_port=&port;
        gpu_ra::ConfiguredMedia media(settings);
        media.preload(0,4096);media.preload(8192,4096);media.begin_reads();
        auto read=[&](std::uint64_t id,std::uint64_t address) {
            check(image.reserve(id),"DA lane unavailable");
            media.enqueue(id,media.now(),address,64);
            media.wait_parent(id);
            check(media.completions().at(id).success,"Host failure");
            media.retire(id);
        };
        read(1,64);read(2,8192+64);
        const auto latest=image.payload(2,8192+64,64);image.discard(2);
        const auto old=image.payload(1,64,64);image.discard(1);
        Bytes padded(first.begin()+64,first.end());padded.resize(64,0);
        check(old==padded && latest==Bytes(second.begin()+64,second.end()),"cross-generation transfer or bad padding");
        const auto& rows=image.trace();
        check(rows.size()==2 && rows[0][2]==rows[1][2] && rows[0][3]==rows[1][3] &&
              rows[0][0]!=rows[1][0] && rows[0][4]!=rows[1][4] && rows[0][6]!=rows[1][6],"unexpected selection identity");
        check(rows[0][11]==rows[1][11] && rows[0][12]!=rows[1][12],"same-slot turnover not exercised");
        std::cout<<nlohmann::json({{"status","passed"},{"fixture","recycled channel-local command number"},
            {"object_bases",{0,8192}},{"padded_bytes",32},{"overlap_rejected",true},{"selections",rows},
            {"data",image.summary()}}).dump(2)<<'\n';
    } catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
}
