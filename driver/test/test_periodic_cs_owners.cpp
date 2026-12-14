#include "../reader/periodic_cs_owners.h"

int main()
{
    using namespace librpa::reader;
    const CsReadBlock first{{1,1,-1,2,-1},256}, image{{1,1,2,-1,2},256}, other{{1,2,0,1,2},256};
    const std::array<int,3> period{3,3,3};
    const auto owners = periodic_Cs_owners({image,other,first},period,4);
    if (owners.size() != 3 || owners[0] != owners[2] || owners[0] == owners[1]) return 1;
    if (!periodic_Cs_owners({first,image},period,1).empty()) return 2;
    if (!periodic_Cs_owners({first,first,image},period,4).empty()) return 3;
    if (!periodic_Cs_owners({first,other},period,4).empty()) return 4;
    if (!periodic_Cs_owners({first,image},{0,0,0},4).empty()) return 5;
}
