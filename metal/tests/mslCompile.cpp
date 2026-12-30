// mslCompile: compile generated MSL libraries at run time, as the solver does.
//   mslCompile FILE.msl...
#include "gsMetal.h"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
int main(int argc, char** argv)
{
    int bad = argc < 2;
    for (int i = 1; i < argc; i++)
    {
        std::ifstream f(argv[i]);
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string s = ss.str();
        gsmLibrary lib = {argv[i], s.c_str(), nullptr};
        try
        {
            if (!f) throw std::string("cannot read the file");
            gsmCompileAll(lib);
            std::printf("compiles  %s\n", argv[i]);
        }
        catch (const std::string& e) { std::printf("FAIL  %s: %s\n", argv[i], e.c_str()); bad = 1; }
    }
    return bad;
}
