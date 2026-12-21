#pragma once
#include "solver.hpp"
#include <map>
#include <string>

namespace euler {
using Params = std::map<std::string, double>;
CaseDef make_case(const std::string& name, const Params& p);
}
