#pragma once

#include <sstream>
#include <stdexcept>
#include <string>

#include "../io/global_io.h"

// Capture only this fixture's rank diagnostics, including when file output is disabled.
class FFTTestLog
{
    std::ostringstream buffer;
    std::ostream &log = librpa_int::global::ofs_myid;
    std::streambuf *previous = log.rdbuf(buffer.rdbuf());

public:
    ~FFTTestLog() { log.rdbuf(previous); }

    void require(const std::string &marker) const
    {
        if (buffer.str().find(marker) == std::string::npos)
            throw std::runtime_error("Missing transform diagnostic: " + marker);
    }

    void check_fft(const std::string &label, bool expected = true) const
    {
#ifndef LIBRPA_ENABLE_SPATIAL_FFT
        expected = false;
#endif
        std::istringstream lines(buffer.str());
        std::string line;
        while (std::getline(lines, line))
        {
            if (line.compare(0, label.size(), label) != 0) continue;
            if (!expected) throw std::runtime_error("Unexpected FFT: " + line);
            if (std::stoul(line.substr(label.size())) > 0) return;
        }
        if (expected) throw std::runtime_error("No successful transform for " + label);
    }
};
