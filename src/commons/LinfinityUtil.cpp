#include "LinfinityUtil.h"
#include "BatchReader.h"
#include "DBReader.h"
#include "Debug.h"
#include "FileUtil.h"
#include "Util.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

static void writeKeyBits(const std::string &bitsFile, const uint64_t *bits, size_t firstKey, size_t keyCount) {
    FILE *file = FileUtil::openAndDelete(bitsFile.c_str(), "w");
    uint64_t header[2] = { firstKey, keyCount };
    size_t words = (keyCount + 63) / 64;
    if (fwrite(header, sizeof(uint64_t), 2, file) != 2 || fwrite(bits, sizeof(uint64_t), words, file) != words) {
        Debug(Debug::ERROR) << "Cannot write " << bitsFile << ". Please check the free disk space\n";
        EXIT(EXIT_FAILURE);
    }
    FileUtil::closeSharedFile(file, bitsFile);
}

void LinfinityUtil::writeRepBits(const std::string &db, DBReader<DBKeyType> &seqDbr, const uint64_t *bits, size_t firstKey, size_t keyCount) {
    writeKeyBits(db + ".bits." + SSTR(MMseqsNode::rank), bits, firstKey, keyCount);
    // sixth column rep count
    const DBReader<DBKeyType>::Index *index = seqDbr.getIndex();
    std::string repIndex;
    for (size_t range = 0; range < seqDbr.getIndexSize(); range++) {
        if (seqDbr.getRangeDataFile(range) != MMseqsNode::rank) {
            continue;
        }
        size_t rangeEndKey = seqDbr.getRangeEndId(range);
        size_t repCount = Util::countSetBits(bits, index[range].id - firstKey, rangeEndKey - firstKey);
        repIndex += SSTR(index[range].id) + "\t" + SSTR(index[range].offset) + "\t" + SSTR(index[range].length) + "\t"
                  + SSTR(rangeEndKey - index[range].id) + "\t" + SSTR(MMseqsNode::rank) + "\t" + SSTR(repCount) + "\n";
    }
    MMseqsNode::publishRunFile(db + ".index." + SSTR(MMseqsNode::rank), repIndex);
    if (MMseqsNode::isMaster()) {
        FileUtil::publishFile(db + ".index", MMseqsNode::gatherRunFiles(db + ".index."));
    }
}

void LinfinityUtil::writeThreadBuffers(BatchWriter &batchWriter, FILE *dataFile, const std::string &dataFileName, FILE *indexFile, const std::string &indexFileName,
                                       std::vector<std::string> &threadBuffers, std::vector<std::vector<uint64_t> > &threadEntries, size_t &dataSize, size_t &indexSize) {
    int threads = static_cast<int>(threadBuffers.size());
    std::vector<size_t> threadBufferOffsets(threads + 1);
    std::vector<size_t> threadEntryOffsets(threads + 1);
    threadBufferOffsets[0] = dataSize;
    threadEntryOffsets[0] = indexSize;
    for (int thread = 0; thread < threads; thread++) {
        threadBufferOffsets[thread + 1] = threadBufferOffsets[thread] + threadBuffers[thread].size();
        threadEntryOffsets[thread + 1] = threadEntryOffsets[thread] + threadEntries[thread].size() * sizeof(uint64_t);
    }
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int thread = 0; thread < threads; thread++) {
        std::vector<uint64_t> &entries = threadEntries[thread];
        for (size_t i = 1; i < entries.size(); i += 2) {
            entries[i] += threadBufferOffsets[thread];
        }
        batchWriter.write(fileno(dataFile), dataFileName.c_str(), threadBuffers[thread].data(), threadBuffers[thread].size(), threadBufferOffsets[thread]);
        batchWriter.write(fileno(indexFile), indexFileName.c_str(), (const char *) entries.data(), entries.size() * sizeof(uint64_t), threadEntryOffsets[thread]);
        threadBuffers[thread].clear();
        entries.clear();
    }
    dataSize = threadBufferOffsets[threads];
    indexSize = threadEntryOffsets[threads];
}

void LinfinityUtil::closeClusterFiles(FILE *dataFile, const std::string &dataFileName, FILE *indexFile, const std::string &indexFileName, size_t dataSize, size_t indexSize) {
    uint64_t endEntry[2] = { static_cast<uint64_t>(DB_KEY_INVALID), static_cast<uint64_t>(dataSize) };
    FileUtil::pwriteAll(fileno(indexFile), indexFileName.c_str(), (const char *) endEntry, sizeof(endEntry), indexSize);
    // the first blocks can be longer than the clusters
    if (ftruncate(fileno(indexFile), indexSize + sizeof(endEntry)) != 0 || (dataFile != NULL && ftruncate(fileno(dataFile), dataSize) != 0)) {
        Debug(Debug::ERROR) << "Cannot resize " << dataFileName << " or " << indexFileName << ": " << strerror(errno) << "\n";
        EXIT(EXIT_FAILURE);
    }
    if (dataFile != NULL) {
        FileUtil::closeSharedFile(dataFile, dataFileName);
    }
    FileUtil::closeSharedFile(indexFile, indexFileName);
}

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
