#include "tile_consumer.hpp"
#include <iostream>
int main(int argc,char** argv) {
    try {std::cout<<gpu_ra::tile_probe(argc,argv).dump()<<'\n';return 0;}
    catch(const gpu_ra::core::Error& ex){std::cerr<<ex.code<<'\n';return ex.exit_code;}
    catch(const std::exception& ex){std::cerr<<ex.what()<<'\n';return 1;}
}
