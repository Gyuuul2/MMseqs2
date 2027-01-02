#include "Parameters.h"
#include "FileUtil.h"
#include "DBReader.h"
#include "DBWriter.h"
#include "Debug.h"
#include "Util.h"
#include "LinfinityUtil.h"
#include "MMseqsNode.h"
#include "FastSort.h"
#include "S3Client.h"

#ifdef OPENMP
#include <omp.h>
#endif

int createsubdb(int argc, const char **argv, const Command& command) {
    MMseqsNode::init();
    Parameters& par = Parameters::getInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);

    const bool isLinfinity = DBReader<DBKeyType>::getExtendedDbtype(FileUtil::parseDbType(par.db2.c_str())) & Parameters::DBTYPE_EXTENDED_LINFINITY;
    if (isLinfinity) {
        S3Client::init(par, false);
        // write representatives and seed requests
        DBReader<DBKeyType> reader(par.db2.c_str(), par.db2Index.c_str(), 1, DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_LINFINITY);
        reader.open(DBReader<DBKeyType>::NOSORT);
        std::vector<size_t> fileKeyOffsets = reader.getFileKeyOffsets(MMseqsNode::nodeCount);
        std::vector<size_t> cluKeyOffsets = LinfinityUtil::getClusterKeyOffsets(par.db3 + ".cluster_key_offsets", par.db1, reader.getSize());
        size_t firstKey = fileKeyOffsets[MMseqsNode::rank];
        size_t keyCount = fileKeyOffsets[MMseqsNode::rank + 1] - firstKey;
        std::vector<uint64_t> representativeBits((keyCount + 63) / 64, 0);
        std::string requestFileName = LinfinityUtil::getSeedMemberRequestsFileName(par.db3, MMseqsNode::rank);
        FILE *requestFile = FileUtil::openAndDelete(requestFileName.c_str(), "w");
        size_t splitSize = Util::computeMemory(par.splitMemoryLimit) / 16;
        BatchWriter batchWriter(splitSize, par.threads, fileno(requestFile));
        std::vector<size_t> requestOffsets;
        size_t requestSize = 0;
        std::vector<size_t> rangeSeedMemberCounts(reader.getIndexSize(), 0);
        // bytes of the cluster members of the representatives in a block
        reader.setBlockCacheSize(0);
        const size_t firstBlock = reader.getIdBlock(firstKey);
        std::vector<size_t> memberSizes(reader.getIdBlock(firstKey + keyCount) - firstBlock, 0);
        const size_t seedMembersPerRep = static_cast<size_t>(par.seedMembersPerRep);
        size_t splitEntries = std::max((size_t) 1, splitSize / (2 * seedMembersPerRep * sizeof(ClusterPair)));
        const size_t seedMembersSize = std::min(splitEntries, keyCount) * seedMembersPerRep;
        ClusterPair *seedMembers = new(std::nothrow) ClusterPair[seedMembersSize];
        Util::checkAllocation(seedMembers, "Can not allocate seedMembers memory in createsubdb");

        MMseqsNode::PrintedProgress progress;
        for (size_t node = 0; node < MMseqsNode::nodeCount; node++) {
            size_t keyBegin = std::max(firstKey, cluKeyOffsets[node]);
            size_t keyEnd = std::min(firstKey + keyCount, cluKeyOffsets[node + 1]);
            if (keyBegin >= keyEnd) {
                continue;
            }
            DBReader<DBKeyType> cluDb((par.db1 + "." + SSTR(node)).c_str(), (par.db1 + ".index." + SSTR(node)).c_str(), par.threads,
                                      DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_LINFINITY);
            cluDb.open(DBReader<DBKeyType>::NOSORT);
            size_t entryEnd = cluDb.findEntryByKey(keyEnd);
            size_t splitBegin = cluDb.findEntryByKey(keyBegin);
            // read a larger entry alone
            size_t splitEnd = (splitBegin < entryEnd) ? std::max(splitBegin + 1, LinfinityUtil::findClusterSplitEnd(cluDb, splitBegin, cluDb.getIndexEntry(splitBegin).offset, splitSize, splitEntries, entryEnd)) : entryEnd;
            for (size_t nextSplitEnd = splitEnd; splitBegin < entryEnd; splitBegin = splitEnd, splitEnd = nextSplitEnd) {
                cluDb.loadData(splitBegin, splitEnd);
                if (splitEnd < entryEnd) {
                    nextSplitEnd = std::max(splitEnd + 1, LinfinityUtil::findClusterSplitEnd(cluDb, splitEnd, cluDb.getIndexEntry(splitEnd).offset, splitSize, splitEntries, entryEnd));
                    cluDb.prefetchData(splitEnd, nextSplitEnd);
                }
#pragma omp parallel
                {
                    unsigned int thread_idx = 0;
#ifdef OPENMP
                    thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
                    std::vector<DBKeyType> members;
                    std::vector<size_t> threadSeedMemberCounts(rangeSeedMemberCounts.size(), 0);
                    size_t block = firstBlock;
                    size_t blockMemberSize = 0;
                    size_t memberRange = SIZE_MAX;
#pragma omp for schedule(dynamic, 100)
                    for (size_t i = splitBegin; i < splitEnd; i++) {
                        DBKeyType repKey = cluDb.getDbKey(i);
                        if (reader.getIdBlock(repKey) != block) {
                            __sync_fetch_and_add(&memberSizes[block - firstBlock], blockMemberSize);
                            block = reader.getIdBlock(repKey);
                            blockMemberSize = 0;
                        }
                        members.clear();
                        for (char *data = cluDb.getData(i, thread_idx); *data != '\0'; data = Util::skipLine(data)) {
                            DBKeyType key = Util::fast_atoi<DBKeyType>(data);
                            if (key != repKey) {
                                members.push_back(key);
                                blockMemberSize += reader.getSeqLenFromRange(memberRange, key) + sizeof(ClusterMember);
                            }
                        }
                        // key order is length order
                        size_t memberCount = Util::pickSeedMembers(members, seedMembersPerRep, std::less<DBKeyType>());
                        for (size_t m = 0; m < seedMembersPerRep; m++) {
                            ClusterPair seedMember = { repKey, (m < memberCount) ? members[m] : DB_KEY_INVALID };
                            seedMembers[(i - splitBegin) * seedMembersPerRep + m] = seedMember;
                        }
                        threadSeedMemberCounts[reader.findIdRange(repKey)] += memberCount;
                        __sync_fetch_and_or(&representativeBits[(repKey - firstKey) / 64], 1ULL << ((repKey - firstKey) % 64));
                    }
                    __sync_fetch_and_add(&memberSizes[block - firstBlock], blockMemberSize);
#pragma omp critical
                    for (size_t range = 0; range < rangeSeedMemberCounts.size(); range++) {
                        rangeSeedMemberCounts[range] += threadSeedMemberCounts[range];
                    }
                }

                // unused slots have the largest member key
                ClusterPair *seedMembersEnd = seedMembers + (splitEnd - splitBegin) * seedMembersPerRep;
                SORT_PARALLEL(seedMembers, seedMembersEnd, ClusterPair::compareByMember);
                ClusterPair unusedPair = { DB_KEY_INVALID, DB_KEY_INVALID };
                size_t seedMemberCount = std::lower_bound(seedMembers, seedMembersEnd, unusedPair, ClusterPair::compareByMember) - seedMembers;
                requestOffsets.push_back(requestSize);
                size_t writeSize = seedMemberCount * sizeof(ClusterPair);
#pragma omp parallel for schedule(dynamic, 1)
                for (size_t pos = 0; pos < writeSize; pos += BatchReader::MAX_READ_REQUEST_SIZE) {
                    batchWriter.write(fileno(requestFile), requestFileName.c_str(), (char *) seedMembers + pos, std::min(writeSize - pos, BatchReader::MAX_READ_REQUEST_SIZE), requestSize + pos);
                }
                requestSize += writeSize;
                // the representative index ends the bar
                MMseqsNode::printProgress(progress, 0, cluDb.getDbKey(splitEnd - 1) + 1 - firstKey, keyCount + 1);
            }
            cluDb.close();
        }
        Util::releasePages(seedMembers, seedMembersSize * sizeof(ClusterPair));
        delete[] seedMembers;

        batchWriter.waitForWrites();
        MMseqsNode::closeExchangeTableFile(requestFile, requestFileName, requestOffsets, 1, requestSize);
        FileUtil::publishFile(par.db3 + ".member_sizes." + SSTR(MMseqsNode::rank), std::string(reinterpret_cast<const char *>(memberSizes.data()), memberSizes.size() * sizeof(size_t)));
        LinfinityUtil::writeRepBits(par.db3, reader, representativeBits.data(), firstKey, keyCount, rangeSeedMemberCounts);
        MMseqsNode::printProgress(progress, 0, 1, 1);
        MMseqsNode::printPeakMemory(par.db3 + ".merged");

        if (MMseqsNode::isMaster()) {
            DBReader<DBKeyType>::softlinkDb(par.db2, par.db3, DBFiles::DATA);
            DBWriter::writeDbtypeFile(par.db3.c_str(), reader.getDbtype(), reader.isCompressed());
        }
        reader.close();
        return EXIT_SUCCESS;
    }

    FILE *orderFile = NULL;
    if (FileUtil::fileExists(par.db1Index.c_str())) {
        orderFile = FileUtil::openFileOrDie(par.db1Index.c_str(), "r", true);
    } else {
        if(FileUtil::fileExists(par.db1.c_str())){
            orderFile = FileUtil::openFileOrDie(par.db1.c_str(), "r", true);
        }else{
            Debug(Debug::ERROR) << "File " << par.db1 << " does not exist.\n";
            EXIT(EXIT_FAILURE);
        }
    }

    const bool lookupMode = par.dbIdMode == Parameters::ID_MODE_LOOKUP;
    int dbMode = DBReader<DBKeyType>::USE_INDEX|DBReader<DBKeyType>::USE_DATA;
    if (lookupMode) {
        dbMode |= DBReader<DBKeyType>::USE_LOOKUP_REV;
    }
    DBReader<DBKeyType> reader(par.db2.c_str(), par.db2Index.c_str(), par.threads, dbMode);
    reader.open(DBReader<DBKeyType>::NOSORT);
    const bool isCompressed = reader.isCompressed();

    DBWriter writer(par.db3.c_str(), par.db3Index.c_str(), 1, 0, Parameters::DBTYPE_OMIT_FILE);
    writer.open();
    // read the list in blocks of whole lines
    std::vector<char> block(32 * 1024 * 1024 + 1);
    size_t blockSize = 0;
    std::vector<size_t> lineOffsets;
    std::vector<DBKeyType> keys;
    std::vector<size_t> ids;
    std::vector<DBReader<DBKeyType>::Index> entries;
    DBKeyType prevKey = 0;
    bool isOrdered = true;
    bool isEnd = false;
    while (isEnd == false) {
        if (blockSize == block.size() - 1) {
            block.resize(2 * block.size());
        }
        blockSize += fread(block.data() + blockSize, sizeof(char), block.size() - 1 - blockSize, orderFile);
        if (ferror(orderFile) != 0) {
            Debug(Debug::ERROR) << "Cannot read " << par.db1 << "\n";
            EXIT(EXIT_FAILURE);
        }
        isEnd = blockSize < block.size() - 1;
        block[blockSize] = '\0';
        lineOffsets.clear();
        size_t lineStart = 0;
        char *lineEnd;
        while ((lineEnd = (char *) memchr(block.data() + lineStart, '\n', blockSize - lineStart)) != NULL) {
            lineOffsets.push_back(lineStart);
            lineStart = lineEnd - block.data() + 1;
        }
        // the last line can end without a newline
        if (isEnd && lineStart < blockSize) {
            lineOffsets.push_back(lineStart);
            lineStart = blockSize;
        }

        keys.resize(lineOffsets.size());
        ids.resize(lineOffsets.size());
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < lineOffsets.size(); i++) {
            char dbKey[256];
            Util::parseKey(block.data() + lineOffsets[i], dbKey);
            if (lookupMode) {
                size_t lookupId = reader.getLookupIdByAccession(dbKey);
                keys[i] = (lookupId == SIZE_MAX) ? DB_KEY_INVALID : reader.getLookupKey(lookupId);
            } else {
                keys[i] = Util::fast_atoi<DBKeyType>(dbKey);
            }
            ids[i] = reader.getId(keys[i]);
        }

        for (size_t i = 0; i < lineOffsets.size(); i++) {
            const char *line = block.data() + lineOffsets[i];
            if (lookupMode && keys[i] == DB_KEY_INVALID) {
                Debug(Debug::WARNING) << "Could not find name " << std::string(line, Util::skipNoneWhitespace(line)) << " in lookup\n";
                continue;
            }
            isOrdered &= (prevKey <= keys[i]);
            prevKey = keys[i];
            const size_t id = ids[i];
            if (id == SIZE_MAX) {
                Debug(Debug::WARNING) << "Key " << std::string(line, Util::skipNoneWhitespace(line)) << " not found in database\n";
                continue;
            }
            if (par.subDbMode == Parameters::SUBDB_MODE_SOFT) {
                entries.push_back({ keys[i], reader.getOffset(id), reader.getEntryLen(id) });
            } else {
                char* data = reader.getDataUncompressed(id);
                size_t originalLength = reader.getEntryLen(id);
                size_t entryLength = std::max(originalLength, static_cast<size_t>(1)) - 1;

                if (isCompressed) {
                    // copy also the null byte since it contains the information if compressed or not
                    entryLength = *(reinterpret_cast<unsigned int *>(data)) + sizeof(unsigned int) + 1;
                    writer.writeData(data, entryLength, keys[i], 0, false, false);
                } else {
                    writer.writeData(data, entryLength, keys[i], 0, true, false);
                }
                entries.push_back({ keys[i], writer.getStart(0), originalLength });
            }
        }
        writer.writeIndexEntries(entries.data(), entries.size(), 0);
        entries.clear();

        // keep the unfinished line for the next block
        memmove(block.data(), block.data() + lineStart, blockSize - lineStart);
        blockSize -= lineStart;
    }
    // merge any kind of sequence database
    const bool shouldMerge = Parameters::isEqualDbtype(reader.getDbtype(), Parameters::DBTYPE_HMM_PROFILE)
                             || Parameters::isEqualDbtype(reader.getDbtype(), Parameters::DBTYPE_AMINO_ACIDS)
                             || Parameters::isEqualDbtype(reader.getDbtype(), Parameters::DBTYPE_NUCLEOTIDES);
    writer.close(shouldMerge, !isOrdered);
    if (par.subDbMode == Parameters::SUBDB_MODE_SOFT) {
        DBReader<DBKeyType>::softlinkDb(par.db2, par.db3, DBFiles::DATA);
    }
    DBWriter::writeDbtypeFile(par.db3.c_str(), reader.getDbtype(), isCompressed);
    DBReader<DBKeyType>::softlinkDb(par.db2, par.db3, DBFiles::SEQUENCE_ANCILLARY);

    reader.close();
    if (fclose(orderFile) != 0) {
        Debug(Debug::ERROR) << "Cannot close file " << par.db1 << "\n";
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
