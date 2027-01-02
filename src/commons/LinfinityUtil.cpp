#include "LinfinityUtil.h"
#include "BatchReader.h"
#include "Debug.h"
#include "FileUtil.h"
#include "Util.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

void LinfinityUtil::reportUnusableLocalTmp(const std::string &reason) {
    Debug(Debug::WARNING) << "Node " << MMseqsNode::rank << ": " << reason << ". Continuing without --local-tmp\n";
}

std::string LinfinityUtil::checkLocalTmp(const std::string &localTmp, const std::string &dbFile) {
    if (FileUtil::makeDir(localTmp.c_str()) == false && FileUtil::directoryExists(localTmp.c_str()) == false) {
        Debug(Debug::ERROR) << "Cannot create local tmp dir " << localTmp << "\n";
        EXIT(EXIT_FAILURE);
    }
    int fd = open(localTmp.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) {
        return std::string("it cannot be opened: ") + strerror(errno);
    }
    StorageType storage = getStorageType(fd);
    struct stat localStat, dbStat;
    bool isDbDevice = fstat(fd, &localStat) == 0 && stat(dbFile.c_str(), &dbStat) == 0 && localStat.st_dev == dbStat.st_dev;
    close(fd);
    if (storage != STORAGE_LOCAL_FLASH) {
        return "it is not on local flash";
    }
    return isDbDevice ? "it is on the device of the database" : "";
}
