#ifndef LINFINITYUTIL_H
#define LINFINITYUTIL_H

#include "MMseqsNode.h"

class LinfinityUtil {
public:
    static void reportUnusableLocalTmp(const std::string &reason);
    static std::string checkLocalTmp(const std::string &localTmp, const std::string &dbFile);
};

#endif
