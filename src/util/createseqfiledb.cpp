#include "BatchReader.h"
#include "DBReader.h"
#include "DBWriter.h"
#include "Debug.h"
#include "FileUtil.h"
#include "LinfinityUtil.h"
#include "MMseqsNode.h"
#include "S3Client.h"
#include "Timer.h"

#include "Util.h"

#ifdef OPENMP
#include <omp.h>
#endif

int createseqfiledb(int argc, const char **argv, const Command &command) {
    MMseqsNode::init();
    Parameters &par = Parameters::getInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    const bool isLinfinity = DBReader<DBKeyType>::getExtendedDbtype(FileUtil::parseDbType(par.db1.c_str())) & Parameters::DBTYPE_EXTENDED_LINFINITY;
    S3Client::init(par);
    DBReader<DBKeyType> seqDb(par.db1.c_str(), par.db1Index.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_LINFINITY);
    seqDb.open(DBReader<DBKeyType>::NOSORT);
    if (isLinfinity) {
        // lin8clust removes the S3 objects
        S3Client::stopRemoving();
        size_t memoryLimit = Util::computeMemory(par.splitMemoryLimit);
        size_t smallestMemoryLimit = MMseqsNode::getSmallestMemoryLimit(par.db3 + ".memory", memoryLimit, 0);
        size_t alignNodes = MMseqsNode::nodeCount - MMseqsNode::getFirstAlignNode();
        std::string splitLines;
        // align2clust keeps the sequences in half of its memory, on one node in a quarter
        if (seqDb.getDataSize() / alignNodes > smallestMemoryLimit / ((MMseqsNode::nodeCount == 1) ? 4 : 2)) {
            Timer timer;
            Debug(Debug::INFO) << "The sequences of a node do not fit in memory. Writing the cluster members next to each other\n";
            std::vector<size_t> nodeKeyOffsets = seqDb.getFileKeyOffsets(MMseqsNode::nodeCount);
            std::string sortedByMember = par.db3 + "_by_member";
            std::string sortedByMemberIndex = LinfinityUtil::writeClusterPairs(par.db2, false, ClusterPair::compareByMember, nodeKeyOffsets, sortedByMember);
            std::vector<MMseqsNode::ExchangeReader> memberReaders;
            std::vector<int> memberFds;
            MMseqsNode::openExchange(sortedByMemberIndex, sortedByMember, memberReaders, memberFds);

            std::vector<size_t> splitKeyOffsets = LinfinityUtil::setupTargetSplits(par.db1, seqDb, smallestMemoryLimit);
            std::vector<size_t> splitSizes(splitKeyOffsets.size() - 1, 0);

            std::string dataFileName = par.db3 + "." + SSTR(MMseqsNode::rank);
            FILE *dataFile = S3Client::createFile(dataFileName);
            BatchWriter batchWriter(memoryLimit / 16, par.threads, fileno(dataFile));
            std::vector<size_t> flushOffsets;
            size_t dataSize = 0;
            std::vector<char> receivedPairs;
            std::vector<ClusterPair> pairs;
            // two loads and the sorted sequences in memory
            std::vector<size_t> loadKeyOffsets = seqDb.getSplitKeyOffsets(nodeKeyOffsets[MMseqsNode::rank], nodeKeyOffsets[MMseqsNode::rank + 1], memoryLimit / 6, (sizeof(ClusterPair) + sizeof(ClusterMember)) / 2);
            MMseqsNode::PrintedProgress progress;
            for (size_t load = 0; load + 1 < loadKeyOffsets.size() && loadKeyOffsets[load] < loadKeyOffsets[load + 1]; load++) {
                seqDb.loadData(loadKeyOffsets[load], loadKeyOffsets[load + 1]);
                if (load + 2 < loadKeyOffsets.size()) {
                    seqDb.prefetchData(loadKeyOffsets[load + 1], loadKeyOffsets[load + 2]);
                }
                size_t loadPairCount = 0;
                ClusterPair lastPair = { DB_KEY_INVALID, static_cast<DBKeyType>(loadKeyOffsets[load + 1] - 1) };
                size_t pairCount;
                while ((pairCount = MMseqsNode::readExchangeRecordsUpTo(memberReaders, memoryLimit / 64, ClusterPair::compareByMember, lastPair, receivedPairs, NULL)) > 0) {
                    const ClusterPair *received = reinterpret_cast<const ClusterPair *>(receivedPairs.data());
                    pairs.resize(std::max(pairs.size(), loadPairCount + pairCount));
#pragma omp parallel for schedule(static)
                    for (size_t i = 0; i < pairCount; i++) {
                        pairs[loadPairCount + i] = received[i];
                    }
                    loadPairCount += pairCount;
                }
                LinfinityUtil::writeMemberSequences(seqDb, pairs.data(), loadPairCount, splitKeyOffsets, batchWriter, dataFile, dataFileName, flushOffsets, dataSize, &splitSizes);
                MMseqsNode::printProgress(progress, load, load + 1, loadKeyOffsets.size() - 1);
            }
            MMseqsNode::closeExchangeFiles(memberFds, sortedByMember);
            batchWriter.waitForWrites();
            MMseqsNode::closeExchangeTableFile(dataFile, dataFileName, flushOffsets, splitKeyOffsets.size(), dataSize);

            // first key and bytes of every target split
            for (size_t split = 0; split < splitSizes.size(); split++) {
                splitLines += SSTR(splitKeyOffsets[split]) + "\t" + SSTR(splitSizes[split]) + "\n";
            }
            MMseqsNode::removeExchanges(par.db3, std::vector<std::string>(1, sortedByMember));
            MMseqsNode::printPhaseTime("writing the cluster members", timer);
        } else {
            Debug(Debug::INFO) << "The sequences of a node fit in memory. No cluster members are written\n";
        }
        seqDb.close();
        // the lines of all nodes
        splitLines = MMseqsNode::removeOnceRead(par.db3 + ".memory", splitLines);
        if (MMseqsNode::isMaster()) {
            if (splitLines.empty() == false) {
                FileUtil::publishFile(par.db3Index, splitLines);
            }
            DBWriter::writeDbtypeFile(par.db3.c_str(), DBReader<DBKeyType>::setExtendedDbtype(Parameters::DBTYPE_GENERIC_DB, Parameters::DBTYPE_EXTENDED_LINFINITY), false);
        }
        return EXIT_SUCCESS;
    }

    DBReader<DBKeyType> headerDb(par.hdr1.c_str(), par.hdr1Index.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA);
    headerDb.open(DBReader<DBKeyType>::NOSORT);
    if (par.preloadMode != Parameters::PRELOAD_MODE_MMAP) {
        headerDb.readMmapedDataInMemory();
        seqDb.readMmapedDataInMemory();
    }

    DBReader<DBKeyType> resultDb(par.db2.c_str(), par.db2Index.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA);
    resultDb.open(DBReader<DBKeyType>::LINEAR_ACCCESS);

    DBWriter writer(par.db3.c_str(), par.db3Index.c_str(), static_cast<unsigned int>(par.threads), par.compressed, Parameters::DBTYPE_GENERIC_DB);
    writer.open();

    Debug::Progress progress(resultDb.getSize());
#pragma omp parallel
    {
        unsigned int thread_idx = 0;
#ifdef OPENMP
        thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
        std::string result;
        result.reserve(1024);

        char dbKey[255];
#pragma omp for schedule(dynamic, 100)
        for (size_t i = 0; i < resultDb.getSize(); ++i) {
            progress.updateProgress();

            DBKeyType key = resultDb.getDbKey(i);
            char *data = resultDb.getData(i, thread_idx);

            size_t entries = Util::countLines(data, resultDb.getEntryLen(i) - 1);
            if (entries < (unsigned int) par.minSequences || entries > (unsigned int) par.maxSequences) {
                continue;
            }

            size_t entries_num = 0;
            while (*data != '\0') {
                entries_num++;
                Util::parseKey(data, dbKey);
                data = Util::skipLine(data);

                const DBKeyType memberKey = Util::fast_atoi<DBKeyType>(dbKey);
                size_t headerId = headerDb.getId(memberKey);
                if (headerId == DB_ENTRY_NOT_FOUND) {
                    Debug(Debug::ERROR) << "Entry " << key << " does not contain a sequence!" << "\n";
                    EXIT(EXIT_FAILURE);
                }
                size_t seqId = seqDb.getId(memberKey);
                if (seqId == DB_ENTRY_NOT_FOUND) {
                    Debug(Debug::ERROR) << "Entry " << key << " does not contain a sequence!" << "\n";
                    EXIT(EXIT_FAILURE);
                }
                if (entries_num == 1 && par.hhFormat) {
                    char *header = headerDb.getData(headerId, thread_idx);
                    size_t headerLen = headerDb.getEntryLen(headerId) - 1;
                    size_t accessionLen = Util::skipNoneWhitespace(header);
                    char *sequence = seqDb.getData(seqId, thread_idx);
                    size_t sequenceLen = seqDb.getEntryLen(seqId) - 1;
                    result.append(1, '#');
                    result.append(header, headerLen);
                    result.append(1, '>');
                    result.append(header, accessionLen);
                    result.append("_consensus\n");
                    result.append(sequence, seqDb.getEntryLen(seqId) - 1);
                    result.append(1, '>');
                    result.append(header, headerLen);
                    result.append(sequence, sequenceLen);
                } else {
                    result.append(1, '>');
                    result.append(headerDb.getData(headerId, thread_idx), headerDb.getEntryLen(headerId) - 1);
                    result.append(seqDb.getData(headerId, thread_idx), seqDb.getEntryLen(headerId) - 1);
                }
            }
            writer.writeData(result.c_str(), result.length(), key, thread_idx);
            result.clear();
        }
    }

    writer.close();
    resultDb.close();
    seqDb.close();
    headerDb.close();

    return EXIT_SUCCESS;
}
