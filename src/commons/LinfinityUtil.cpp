#include "LinfinityUtil.h"
#include "BatchReader.h"
#include "DBReader.h"
#include "Debug.h"
#include "FastSort.h"
#include "FileUtil.h"
#include "Parameters.h"
#include "Util.h"
#include "itoa.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <sys/stat.h>
#include <unistd.h>

#ifdef OPENMP
#include <omp.h>
#endif

std::string LinfinityUtil::getSeedMemberRequestsFileName(const std::string &db, size_t node) {
    return db + ".seed_member_requests." + SSTR(node);
}

// about eight splits per memory limit, equal in bytes
std::vector<size_t> LinfinityUtil::setupTargetSplits(DBReader<DBKeyType> &seqDbr, size_t smallestMemoryLimit) {
    seqDbr.setBlockCacheSize(0);
    const std::vector<size_t> &blockIdOffsets = seqDbr.getBlockIdOffsets();
    const size_t blockCount = blockIdOffsets.size() - 1;
    std::vector<size_t> blockSizes(blockCount, seqDbr.getDataSize() / blockCount);
    const size_t dataSize = std::accumulate(blockSizes.begin(), blockSizes.end(), static_cast<size_t>(0));
    const size_t alignNodes = MMseqsNode::nodeCount - MMseqsNode::getFirstAlignNode();
    const size_t splitSize = dataSize / (8 * (dataSize / alignNodes / smallestMemoryLimit + 1) * alignNodes);
    std::vector<size_t> keyOffsets(1, blockIdOffsets[0]);
    for (size_t block = 0, size = 0; block + 1 < blockCount; block++) {
        size += blockSizes[block];
        if (size >= splitSize) {
            keyOffsets.push_back(blockIdOffsets[block + 1]);
            size = 0;
        }
    }
    keyOffsets.push_back(blockIdOffsets.back());
    return keyOffsets;
}

// sequences sorted by representative, then their members
void LinfinityUtil::writeMemberSequences(DBReader<DBKeyType> &seqDbr, ClusterPair *pairs, size_t pairCount, const std::vector<size_t> &splitKeyOffsets, BatchWriter &batchWriter,
                                         FILE *file, const std::string &fileName, std::vector<size_t> &flushOffsets, size_t &writtenSize) {
    SORT_PARALLEL(pairs, pairs + pairCount, ClusterPair::compareByRep);
    ClusterMember *members = new(std::nothrow) ClusterMember[pairCount + 1];
    Util::checkAllocation(members, "Can not allocate members memory in writeMemberSequences");
    std::vector<size_t> threadOffsets(Parameters::getInstance().threads + 1, 0);
    threadOffsets[0] = writtenSize;
#pragma omp parallel
    {
        unsigned int thread_idx = 0;
#ifdef OPENMP
        thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
        size_t range = SIZE_MAX;
        size_t threadSize = 0;
#pragma omp for schedule(static)
        for (size_t i = 0; i < pairCount; i++) {
            members[i] = { pairs[i].repKey, pairs[i].memberKey, threadSize };
            threadSize += seqDbr.getSeqLenFromRange(range, pairs[i].memberKey);
        }
        threadOffsets[thread_idx + 1] = threadSize;
#pragma omp barrier
#pragma omp single
        std::partial_sum(threadOffsets.begin(), threadOffsets.end(), threadOffsets.begin());
        // the same members per thread
#pragma omp for schedule(static)
        for (size_t i = 0; i < pairCount; i++) {
            members[i].offset += threadOffsets[thread_idx];
        }
    }
    // the last one ends the last sequence
    const size_t offset = threadOffsets.back();
    members[pairCount] = { DB_KEY_INVALID, DB_KEY_INVALID, offset };
    const size_t size = offset - writtenSize;
    const size_t membersSize = (pairCount + 1) * sizeof(ClusterMember);
    char *data = new(std::nothrow) char[size];
    Util::checkAllocation(data, "Can not allocate data memory in writeMemberSequences");
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (size_t i = 0; i < pairCount; i++) {
            memcpy(data + (members[i].offset - writtenSize), seqDbr.getDataFromLoadedBuffer(members[i].memberKey), members[i + 1].offset - members[i].offset);
        }
#pragma omp for schedule(dynamic, 1)
        for (size_t pos = 0; pos < size; pos += BatchReader::MAX_READ_REQUEST_SIZE) {
            batchWriter.write(fileno(file), fileName.c_str(), data + pos, std::min(BatchReader::MAX_READ_REQUEST_SIZE, size - pos), writtenSize + pos);
        }
#pragma omp for schedule(dynamic, 1)
        for (size_t pos = 0; pos < membersSize; pos += BatchReader::MAX_READ_REQUEST_SIZE) {
            batchWriter.write(fileno(file), fileName.c_str(), reinterpret_cast<const char *>(members) + pos, std::min(BatchReader::MAX_READ_REQUEST_SIZE, membersSize - pos), offset + pos);
        }
    }
    Util::releasePages(data, size);
    delete[] data;
    for (size_t split = 0; split < splitKeyOffsets.size(); split++) {
        ClusterMember splitFirstMember = { static_cast<DBKeyType>(splitKeyOffsets[split]), 0, 0 };
        size_t pos = std::lower_bound(members, members + pairCount, splitFirstMember, ClusterMember::compareByRep) - members;
        flushOffsets.push_back(offset + pos * sizeof(ClusterMember));
    }
    Util::releasePages(members, membersSize);
    delete[] members;
    writtenSize = offset + membersSize;
}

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

static void readKeyBits(int fd, const std::string &fileName, size_t fileOffset, size_t fileFirstKey, size_t from, size_t to, size_t firstKey, uint64_t *bits) {
    size_t firstWord = (from - fileFirstKey) / 64;
    std::vector<uint64_t> fileBits((to - 1 - fileFirstKey) / 64 + 1 - firstWord);
    FileUtil::preadAll(fd, fileName.c_str(), (char *) fileBits.data(), fileBits.size() * sizeof(uint64_t), fileOffset + firstWord * sizeof(uint64_t));
    for (size_t word = 0; word < fileBits.size(); word++) {
        size_t wordKey = fileFirstKey + (firstWord + word) * 64;
        uint64_t value = fileBits[word];
        value &= (wordKey < from) ? ~0ULL << (from - wordKey) : ~0ULL;
        value &= (to - wordKey < 64) ? (1ULL << (to - wordKey)) - 1 : ~0ULL;
        if (wordKey < firstKey) {
            value >>= firstKey - wordKey;
        }
        size_t bit = (wordKey < firstKey) ? 0 : wordKey - firstKey;
        bits[bit / 64] |= value << (bit % 64);
        if (bit % 64 != 0) {
            bits[bit / 64 + 1] |= value >> (64 - bit % 64);
        }
    }
}

uint64_t *LinfinityUtil::readRepBits(const std::string &db, const std::vector<size_t> &fileKeyOffsets, size_t firstKey, size_t keyCount) {
    size_t words = (keyCount + 63) / 64 + 1;
    uint64_t *bits = new(std::nothrow) uint64_t[words]();
    Util::checkAllocation(bits, "Can not allocate representative bit memory");
    for (size_t node = 0; node + 1 < fileKeyOffsets.size(); node++) {
        size_t from = std::max(firstKey, fileKeyOffsets[node]);
        size_t to = std::min(firstKey + keyCount, fileKeyOffsets[node + 1]);
        if (from >= to) {
            continue;
        }
        std::string bitsFile = db + ".bits." + SSTR(node);
        int fd = FileUtil::openSharedFd(bitsFile, O_RDONLY);
        uint64_t keyRange[2];
        FileUtil::preadAll(fd, bitsFile.c_str(), (char *) keyRange, sizeof(keyRange), 0);
        if (keyRange[0] > from || keyRange[0] + keyRange[1] < to) {
            Debug(Debug::ERROR) << bitsFile << " does not hold the keys " << from << " to " << to << ". Run all steps on the same number of nodes\n";
            EXIT(EXIT_FAILURE);
        }
        readKeyBits(fd, bitsFile, sizeof(keyRange), keyRange[0], from, to, firstKey, bits);
        close(fd);
    }
    return bits;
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

std::vector<size_t> LinfinityUtil::getClusterKeyOffsets(const std::string &barrierFile, const std::string &clu, size_t keyCount) {
    std::string cluIndex = clu + ".index." + SSTR(MMseqsNode::rank);
    int fd = FileUtil::openSharedFd(cluIndex, O_RDONLY);
    uint64_t firstKey;
    FileUtil::preadAll(fd, cluIndex.c_str(), (char *) &firstKey, sizeof(firstKey), 0);
    FileUtil::closeSharedFd(fd, cluIndex);
    std::string firstKeys = MMseqsNode::barrier(barrierFile, std::string((const char *) &firstKey, sizeof(firstKey)));
    MMseqsNode::removeOnceRead(barrierFile);
    std::vector<size_t> offsets(MMseqsNode::nodeCount + 1, keyCount);
    memcpy(offsets.data(), firstKeys.data(), firstKeys.size());
    for (size_t node = MMseqsNode::nodeCount; node > 0; node--) {
        offsets[node - 1] = std::min(offsets[node - 1], offsets[node]);
    }
    return offsets;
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

static DBKeyType getLastRepKey(const ClusterPair *pairs, const ClusterPair *singletons, size_t pairsBefore, size_t singletonsBefore) {
    bool isPair = singletonsBefore == 0 || (pairsBefore > 0 && ClusterPair::compareByRep(singletons[singletonsBefore - 1], pairs[pairsBefore - 1]));
    return isPair ? pairs[pairsBefore - 1].repKey : singletons[singletonsBefore - 1].repKey;
}

static size_t getMergePathSplit(const ClusterPair *first, size_t firstCount, const ClusterPair *second, size_t secondCount, size_t mergedCount) {
    size_t low = mergedCount - std::min(mergedCount, secondCount);
    size_t high = std::min(mergedCount, firstCount);
    while (low < high) {
        size_t mid = low + (high - low) / 2;
        if (ClusterPair::compareByRep(second[mergedCount - mid - 1], first[mid])) {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    return low;
}

void LinfinityUtil::writeClustering(const std::string &index, const std::string &exchange, const std::string &clu, const uint64_t *singletonBits, size_t firstKey, size_t keyCount) {
    const Parameters &par = Parameters::getInstance();
    std::vector<MMseqsNode::ExchangeReader> repReaders;
    std::vector<int> repFds;
    MMseqsNode::openExchange(index, exchange, repReaders, repFds);

    size_t memoryLimit = Util::computeMemory(par.splitMemoryLimit);
    std::string resultDb = clu + "." + SSTR(MMseqsNode::rank);
    std::string resultIndex = clu + ".index." + SSTR(MMseqsNode::rank);
    FILE *dataFile = FileUtil::openAndDelete(resultDb.c_str(), "w");
    FILE *indexFile = FileUtil::openAndDelete(resultIndex.c_str(), "w");
    size_t exchangeSize = 0;
    for (size_t i = 0; i < repReaders.size(); i++) {
        exchangeSize += repReaders[i].end - repReaders[i].pos;
    }
    FileUtil::writeFirstBlocks(dataFile, resultDb, exchangeSize);
    FileUtil::writeFirstBlocks(indexFile, resultIndex, exchangeSize);
    size_t dataSize = 0;
    size_t indexSize = 0;
    BatchWriter batchWriter(memoryLimit / 16, par.threads, fileno(dataFile));

    std::vector<char> records;
    std::vector<ClusterPair> singletons;
    std::vector<size_t> threadSingletonOffsets(par.threads + 1, 0);
    std::vector<std::string> threadBuffers(par.threads);
    std::vector<std::vector<uint64_t> > threadEntries(par.threads);
    DBKeyType prevRepKey = DB_KEY_INVALID;
    size_t splitKeys = std::max((size_t) 1, memoryLimit / 16 / sizeof(ClusterPair));
    size_t keyEnd = firstKey + keyCount;
    MMseqsNode::PrintedProgress progress;
    for (size_t splitBegin = firstKey; splitBegin < keyEnd; splitBegin += splitKeys) {
        size_t splitEnd = std::min(keyEnd, splitBegin + splitKeys);
        ClusterPair lastPair = { static_cast<DBKeyType>(splitEnd - 1), DB_KEY_INVALID };
        size_t nextSingletonKey = splitBegin;
        size_t pairCount;
        do {
            pairCount = MMseqsNode::readExchangeRecordsUpTo(repReaders, memoryLimit / 8, ClusterPair::compareByRep, lastPair, records);
            ClusterPair *pairs = (ClusterPair *) records.data();
            SORT_PARALLEL(pairs, pairs + pairCount, ClusterPair::compareByRep);
            size_t singletonCount = 0;
            if (singletonBits != NULL) {
                size_t singletonEnd = (pairCount > 0) ? std::max(nextSingletonKey, (size_t) (pairs[pairCount - 1].repKey + 1)) : splitEnd;
                size_t bitBegin = nextSingletonKey - firstKey;
                size_t bitEnd = singletonEnd - firstKey;
                size_t wordBegin = bitBegin / 64;
                size_t wordCount = (bitEnd + 63) / 64 - wordBegin;
#pragma omp parallel for schedule(dynamic, 1)
                for (int thread = 0; thread < par.threads; thread++) {
                    threadSingletonOffsets[thread + 1] = Util::countSetBits(singletonBits, std::max(bitBegin, (wordBegin + wordCount * thread / par.threads) * 64),
                                                                            std::min(bitEnd, (wordBegin + wordCount * (thread + 1) / par.threads) * 64));
                }
                std::partial_sum(threadSingletonOffsets.begin(), threadSingletonOffsets.end(), threadSingletonOffsets.begin());
                singletonCount = threadSingletonOffsets[par.threads];
                // never shrinks, a resize fills with zeros
                singletons.resize(std::max(singletons.size(), singletonCount));
#pragma omp parallel for schedule(dynamic, 1)
                for (int thread = 0; thread < par.threads; thread++) {
                    size_t singleton = threadSingletonOffsets[thread];
                    for (size_t word = wordBegin + wordCount * thread / par.threads; word < wordBegin + wordCount * (thread + 1) / par.threads; word++) {
                        uint64_t bits = singletonBits[word] & ((word == wordBegin) ? ~0ULL << (bitBegin % 64) : ~0ULL);
                        if (bitEnd - word * 64 < 64) {
                            bits &= (1ULL << (bitEnd - word * 64)) - 1;
                        }
                        for (; bits != 0; bits &= bits - 1) {
                            DBKeyType key = firstKey + word * 64 + __builtin_ctzll(bits);
                            singletons[singleton++] = { key, key };
                        }
                    }
                }
                nextSingletonKey = std::max(nextSingletonKey, singletonEnd);
            }

            size_t writeCount = pairCount + singletonCount;
            if (writeCount == 0) {
                break;
            }
#pragma omp parallel for schedule(dynamic, 1)
            for (int thread = 0; thread < par.threads; thread++) {
                std::string &data = threadBuffers[thread];
                std::vector<uint64_t> &entries = threadEntries[thread];
                char buffer[32];
                size_t begin = writeCount * thread / par.threads;
                size_t end = writeCount * (thread + 1) / par.threads;
                size_t singleton = getMergePathSplit(singletons.data(), singletonCount, pairs, pairCount, begin);
                size_t pair = begin - singleton;
                size_t endSingleton = getMergePathSplit(singletons.data(), singletonCount, pairs, pairCount, end);
                size_t endPair = end - endSingleton;
                DBKeyType repKey = (begin > 0) ? getLastRepKey(pairs, singletons.data(), pair, singleton) : prevRepKey;
                while (pair < endPair || singleton < endSingleton) {
                    const ClusterPair &next = (singleton == endSingleton || (pair < endPair && ClusterPair::compareByRep(pairs[pair], singletons[singleton]))) ? pairs[pair++] : singletons[singleton++];
                    if (next.repKey != repKey) {
                        if (repKey != DB_KEY_INVALID) {
                            data.push_back('\0');
                        }
                        repKey = next.repKey;
                        entries.push_back(static_cast<uint64_t>(repKey));
                        entries.push_back(data.size());
                        char *tmpBuff = Itoa::u64toa_sse2(static_cast<uint64_t>(repKey), buffer);
                        *(tmpBuff - 1) = '\n';
                        data.append(buffer, tmpBuff - buffer);
                    }
                    if (next.memberKey != repKey) {
                        char *tmpBuff = Itoa::u64toa_sse2(static_cast<uint64_t>(next.memberKey), buffer);
                        *(tmpBuff - 1) = '\n';
                        data.append(buffer, tmpBuff - buffer);
                    }
                }
            }
            writeThreadBuffers(batchWriter, dataFile, resultDb, indexFile, resultIndex, threadBuffers, threadEntries, dataSize, indexSize);
            prevRepKey = getLastRepKey(pairs, singletons.data(), pairCount, singletonCount);
            // closing the files ends the bar
            MMseqsNode::printProgress(progress, 0, prevRepKey + 1 - firstKey, keyCount + 1);
        } while (pairCount > 0);
    }

    batchWriter.waitForWrites();
    if (prevRepKey != DB_KEY_INVALID) {
        FileUtil::pwriteAll(fileno(dataFile), resultDb.c_str(), "\0", 1, dataSize);
        dataSize++;
    }
    closeClusterFiles(dataFile, resultDb, indexFile, resultIndex, dataSize, indexSize);
    MMseqsNode::printProgress(progress, 0, 1, 1);
    MMseqsNode::closeExchangeFiles(repFds, exchange);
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
