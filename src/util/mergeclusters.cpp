#include "Debug.h"
#include "DBReader.h"
#include "DBWriter.h"
#include "Util.h"
#include "itoa.h"
#include "FileUtil.h"
#include "LinfinityUtil.h"
#include "MMseqsNode.h"
#include "MemoryMapped.h"
#include "S3Client.h"
#include "AlignmentSymmetry.h"

#include <list>

#ifdef OPENMP
#include <omp.h>
#endif

int mergeclusters(int argc, const char **argv, const Command &command) {
    MMseqsNode::init();
    Parameters &par = Parameters::getInstance();
    par.parseParameters(argc, argv, command, true, true, 0);
    const bool isLinfinity = DBReader<DBKeyType>::getExtendedDbtype(FileUtil::parseDbType(par.db1.c_str())) & Parameters::DBTYPE_EXTENDED_LINFINITY;
    if (isLinfinity) {
        S3Client::init(par);
        // lin8clust removes the S3 objects
        S3Client::stopRemoving();
        DBReader<DBKeyType> headerReader(par.hdr1.c_str(), (par.db1 + ".file_keys").c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_LINFINITY);
        headerReader.open(DBReader<DBKeyType>::NOSORT);
        std::vector<size_t> evenKeyOffsets = headerReader.getEvenNodeKeyOffsets(MMseqsNode::nodeCount);
        bool hasSecondClu = par.filenames.size() > 3;
        // clusthashfast keeps its singletons in representative bits
        std::string repDb = par.filenames[2] + "_redundancy";
        bool hasRepresentativeBits = FileUtil::statSharedFile(repDb + ".dbtype");
        std::vector<size_t> firstCluKeyOffsets;
        if (hasSecondClu || hasRepresentativeBits) {
            std::string firstKeyFile = hasRepresentativeBits ? repDb + ".bits." + SSTR(MMseqsNode::rank) : "";
            firstCluKeyOffsets = LinfinityUtil::getClusterKeyOffsets(par.db2 + ".cluster_key_offsets", par.filenames[2], headerReader.getSize(), firstKeyFile);
        }
        headerReader.close();

        bool keepCluFiles = hasSecondClu && hasRepresentativeBits == false;
        const std::vector<size_t> &nodeKeyOffsets = keepCluFiles ? firstCluKeyOffsets : evenKeyOffsets;
        size_t firstKey = nodeKeyOffsets[MMseqsNode::rank];
        size_t keyCount = nodeKeyOffsets[MMseqsNode::rank + 1] - firstKey;
        uint64_t *representativeBits = hasRepresentativeBits ? LinfinityUtil::readRepBits(repDb, firstCluKeyOffsets, firstKey, keyCount) : NULL;
        Timer timer;

        std::string sortedByMember = par.db2 + "_by_member";
        std::string sortedByMemberIndex;
        if (hasSecondClu) {
            Debug(Debug::INFO) << "Sending the cluster pairs to the nodes of their members\n";
            sortedByMemberIndex = LinfinityUtil::writeClusterPairs(par.filenames[3], false, ClusterPair::compareByMember, nodeKeyOffsets, sortedByMember);
        }
        std::string sortedByRep = par.db2 + "_by_rep";
        std::vector<size_t> repKeyOffsets = nodeKeyOffsets;
        Debug(Debug::INFO) << "Sending the cluster pairs to the nodes of their " << (hasSecondClu ? "final " : "") << "representatives\n";
        std::string sortedByRepIndex = LinfinityUtil::writeClusterPairs(par.filenames[2], true, ClusterPair::compareByRep, nodeKeyOffsets, sortedByRep,
                                                                        sortedByMemberIndex, hasSecondClu ? sortedByMember : "", representativeBits,
                                                                        firstCluKeyOffsets, firstKey, keyCount, keepCluFiles ? NULL : &repKeyOffsets);
        delete[] representativeBits;
        MMseqsNode::printPhaseTime("sending cluster pairs", timer);
        S3Client::removeFile(sortedByMember + "." + SSTR(MMseqsNode::rank));

        size_t repFirstKey = repKeyOffsets[MMseqsNode::rank];
        size_t repKeyCount = repKeyOffsets[MMseqsNode::rank + 1] - repFirstKey;
        Debug(Debug::INFO) << "Writing the merged clusters on all nodes\n";
        uint64_t *singletonBits = hasRepresentativeBits ? LinfinityUtil::readRepBits(sortedByRep, evenKeyOffsets, repFirstKey, repKeyCount) : NULL;
        LinfinityUtil::writeClustering(sortedByRepIndex, sortedByRep, par.db2, singletonBits, repFirstKey, repKeyCount);
        delete[] singletonBits;
        MMseqsNode::printPhaseTime("writing clusters", timer);

        MMseqsNode::removeExchanges(par.db2, {sortedByMember, sortedByRep});
        FileUtil::remove((sortedByRep + ".bits." + SSTR(MMseqsNode::rank)).c_str());
        if (MMseqsNode::isMaster()) {
            DBWriter::writeDbtypeFile(par.db2.c_str(), DBReader<DBKeyType>::setExtendedDbtype(Parameters::DBTYPE_CLUSTER_RES, Parameters::DBTYPE_EXTENDED_LINFINITY), false);
        }
        return EXIT_SUCCESS;
    }

    MemoryMapped sourceIndex(par.db1Index, MemoryMapped::WholeFile, MemoryMapped::SequentialScan);
    size_t sourceSize = Util::ompCountLines((char *) sourceIndex.getData(), sourceIndex.size(), par.threads);
    sourceIndex.close();

    // memory of the merge with linked member arrays
    const size_t indexEntrySize = sizeof(DBReader<DBKeyType>::Index);
    const size_t memberLinkSize = (indexEntrySize + 3 * sizeof(size_t)) * sourceSize;
    const size_t cluOpenSize = indexEntrySize + sizeof(std::pair<size_t, size_t>) + 2 * sizeof(DBLocalId);
    size_t memoryNeeded = memberLinkSize + static_cast<size_t>(par.threads) * 1024 * 1024;
    bool isCompressed = false;
    for (size_t i = 2; i < par.filenames.size(); i++) {
        MemoryMapped cluIndex(par.filenames[i] + ".index", MemoryMapped::WholeFile, MemoryMapped::SequentialScan);
        size_t cluSize = Util::ompCountLines((char *) cluIndex.getData(), cluIndex.size(), par.threads);
        cluIndex.close();
        memoryNeeded = std::max(memoryNeeded, memberLinkSize + cluOpenSize * cluSize);
        isCompressed = isCompressed || DBReader<DBKeyType>::isCompressed(FileUtil::parseDbType(par.filenames[i].c_str()));
    }
    size_t memoryLimit = Util::computeMemory(par.splitMemoryLimit);
    if (memoryNeeded > memoryLimit && isCompressed) {
        Debug(Debug::WARNING) << "The clusterings are compressed and are merged in memory, which needs " << memoryNeeded << " bytes and might not fit into the memory limit " << memoryLimit << "\n";
    }

    if (memoryNeeded > memoryLimit && isCompressed == false) {
        DBReader<DBKeyType> sourceDbr(par.db1.c_str(), par.db1Index.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_LAZY_INDEX);
        sourceDbr.open(DBReader<DBKeyType>::NOSORT);
        size_t keyCount = static_cast<size_t>(sourceDbr.getLastKey()) + 1;
        sourceDbr.close();
        size_t *clusterOffsets = new(std::nothrow) size_t[keyCount + 1];
        Util::checkAllocation(clusterOffsets, "Can not allocate clusterOffsets memory in mergeclusters");
        size_t *memberOffsets = new(std::nothrow) size_t[keyCount + 1];
        Util::checkAllocation(memberOffsets, "Can not allocate memberOffsets memory in mergeclusters");
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i <= keyCount; i++) {
            clusterOffsets[i] = 0;
            memberOffsets[i] = SIZE_MAX;
        }

        std::vector<DBReader<DBKeyType> *> cluDbs;
        for (size_t i = 2; i < par.filenames.size(); i++) {
            cluDbs.push_back(new DBReader<DBKeyType>(par.filenames[i].c_str(), (par.filenames[i] + ".index").c_str(), par.threads,
                                                     DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_LAZY_INDEX));
            cluDbs.back()->open(DBReader<DBKeyType>::NOSORT);
        }
        const size_t pageSize = Util::getPageSize();
        Debug::Progress progress;

        // add member sizes to their representative
        for (size_t step = 0; step < cluDbs.size(); step++) {
            Debug(Debug::INFO) << "Clustering step " << (step + 1) << "\n";
            MemoryMapped indexData;
            char *indexDataChar = cluDbs[step]->mapIndexData(indexData);
            size_t indexDataSize = indexData.size();
            progress.reset((indexDataSize + pageSize - 1) / pageSize);
#pragma omp parallel
            {
                std::vector<DBReader<DBKeyType>::Index> indexEntries;
                char keyStr[32];
#pragma omp for schedule(dynamic, 1)
                for (size_t page = 0; page < indexDataSize; page += pageSize) {
                    progress.updateProgress();
                    cluDbs[step]->readIndexLines(indexDataChar, page, std::min(indexDataSize, page + pageSize), indexEntries);
                    for (size_t i = 0; i < indexEntries.size(); i++) {
                        size_t cluKey = indexEntries[i].id;
                        size_t repSize = clusterOffsets[cluKey];
                        for (char *data = cluDbs[step]->getDataByOffset(indexEntries[i].offset); *data != '\0'; data = Util::skipLine(data)) {
                            DBKeyType key = Util::fast_atoi<DBKeyType>(data);
                            if (step == 0) {
                                repSize += Itoa::u64toa_sse2(static_cast<uint64_t>(key), keyStr) - keyStr;
                            } else if (key != cluKey) {
                                memberOffsets[key] = repSize;
                                repSize += clusterOffsets[key];
                                clusterOffsets[key] = 0;
                            }
                        }
                        clusterOffsets[cluKey] = repSize;
                    }
                }
            }
            indexData.close();
        }
        AlignmentSymmetry::computeOffsetFromCounts(clusterOffsets, keyCount);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < keyCount; i++) {
            if (memberOffsets[i] == SIZE_MAX) {
                memberOffsets[i] = clusterOffsets[i];
            }
        }
        // resolve member offsets in reverse
        for (size_t step = cluDbs.size() - 1; step > 0; step--) {
            MemoryMapped indexData;
            char *indexDataChar = cluDbs[step]->mapIndexData(indexData);
            size_t indexDataSize = indexData.size();
            progress.reset((indexDataSize + pageSize - 1) / pageSize);
#pragma omp parallel
            {
                std::vector<DBReader<DBKeyType>::Index> indexEntries;
#pragma omp for schedule(dynamic, 1)
                for (size_t page = 0; page < indexDataSize; page += pageSize) {
                    progress.updateProgress();
                    cluDbs[step]->readIndexLines(indexDataChar, page, std::min(indexDataSize, page + pageSize), indexEntries);
                    for (size_t i = 0; i < indexEntries.size(); i++) {
                        size_t cluKey = indexEntries[i].id;
                        size_t repOffset = memberOffsets[cluKey];
                        for (char *data = cluDbs[step]->getDataByOffset(indexEntries[i].offset); *data != '\0'; data = Util::skipLine(data)) {
                            DBKeyType key = Util::fast_atoi<DBKeyType>(data);
                            if (key != cluKey) {
                                memberOffsets[key] += repOffset;
                            }
                        }
                    }
                }
            }
            indexData.close();
            cluDbs[step]->close();
            delete cluDbs[step];
        }

        Debug(Debug::INFO) << "Write merged clustering\n";
        DBWriter dbw(par.db2.c_str(), par.db2Index.c_str(), par.threads, par.compressed, Parameters::DBTYPE_CLUSTER_RES);
        dbw.open();
        size_t fixedSize = 2 * sizeof(size_t) * (keyCount + 1) + static_cast<size_t>(par.threads) * pageSize * indexEntrySize;
        size_t splitMemory = (memoryLimit > fixedSize) ? (memoryLimit - fixedSize) : 0;
        char *splitData = new(std::nothrow) char[std::min(splitMemory, clusterOffsets[keyCount])];
        Util::checkAllocation(splitData, "Can not allocate splitData memory in mergeclusters");
        for (size_t first = 0, last = 0; first < keyCount; first = last) {
            while (last < keyCount && clusterOffsets[last + 1] - clusterOffsets[first] <= splitMemory) {
                last++;
            }
            if (last == first) {
                Debug(Debug::ERROR) << "Cannot fit cluster " << first << " of " << (clusterOffsets[first + 1] - clusterOffsets[first]) << " bytes into the memory limit " << splitMemory << ". Raise --split-memory-limit\n";
                EXIT(EXIT_FAILURE);
            }
            // copy the keys of the split to their positions
            size_t splitBegin = clusterOffsets[first];
            size_t splitEnd = clusterOffsets[last];
            MemoryMapped indexData;
            char *indexDataChar = cluDbs[0]->mapIndexData(indexData);
            size_t indexDataSize = indexData.size();
            progress.reset((indexDataSize + pageSize - 1) / pageSize);
#pragma omp parallel
            {
                std::vector<DBReader<DBKeyType>::Index> indexEntries;
                char keyStr[32];
#pragma omp for schedule(dynamic, 1)
                for (size_t page = 0; page < indexDataSize; page += pageSize) {
                    progress.updateProgress();
                    cluDbs[0]->readIndexLines(indexDataChar, page, std::min(indexDataSize, page + pageSize), indexEntries);
                    for (size_t i = 0; i < indexEntries.size(); i++) {
                        size_t pos = memberOffsets[indexEntries[i].id];
                        if (pos < splitBegin || pos >= splitEnd) {
                            continue;
                        }
                        for (char *data = cluDbs[0]->getDataByOffset(indexEntries[i].offset); *data != '\0'; data = Util::skipLine(data)) {
                            DBKeyType key = Util::fast_atoi<DBKeyType>(data);
                            size_t length = Itoa::u64toa_sse2(static_cast<uint64_t>(key), keyStr) - keyStr;
                            if (pos + length <= splitEnd) {
                                keyStr[length - 1] = '\n';
                                memcpy(splitData + pos - splitBegin, keyStr, length);
                            }
                            pos += length;
                        }
                    }
                }
            }
            indexData.close();
            progress.reset(last - first);
#pragma omp parallel
            {
                unsigned int thread_idx = 0;
#ifdef OPENMP
                thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
#pragma omp for schedule(dynamic, 100)
                for (size_t key = first; key < last; key++) {
                    progress.updateProgress();
                    size_t length = clusterOffsets[key + 1] - clusterOffsets[key];
                    if (length > 0) {
                        dbw.writeData(splitData + clusterOffsets[key] - splitBegin, length, static_cast<DBKeyType>(key), thread_idx);
                    }
                }
            }
        }
        cluDbs[0]->close();
        delete cluDbs[0];
        delete[] splitData;
        delete[] clusterOffsets;
        delete[] memberOffsets;
        dbw.close();
        return EXIT_SUCCESS;
    }

    std::list<std::string> clusterings;
    for (size_t i = 2; i < par.filenames.size(); i++) {
        clusterings.push_back(par.filenames[i]);
    }

    // the sequence database will serve as the reference for sequence indexes
    DBReader<DBKeyType> dbr(par.db1.c_str(), par.db1Index.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX);
    dbr.open(DBReader<DBKeyType>::NOSORT);

    // init the structure for cluster merging
    // it has the size of all possible cluster (sequence amount)
    // link the members of a cluster by sequence id
    size_t *firstMember = new(std::nothrow) size_t[dbr.getSize()];
    Util::checkAllocation(firstMember, "Can not allocate firstMember memory in mergeclusters");
    size_t *lastMember = new(std::nothrow) size_t[dbr.getSize()];
    Util::checkAllocation(lastMember, "Can not allocate lastMember memory in mergeclusters");
    size_t *nextMember = new(std::nothrow) size_t[dbr.getSize()];
    Util::checkAllocation(nextMember, "Can not allocate nextMember memory in mergeclusters");
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < dbr.getSize(); i++) {
        firstMember[i] = SIZE_MAX;
        nextMember[i] = SIZE_MAX;
    }

    // read the clustering from the first clustering step
    std::string firstClu = clusterings.front();
    std::string firstCluStepIndex = firstClu + ".index";
    clusterings.pop_front();

    Debug(Debug::INFO) << "Clustering step 1\n";
    DBReader<DBKeyType> cluDb(firstClu.c_str(), firstCluStepIndex.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA);
    cluDb.open(DBReader<DBKeyType>::LINEAR_ACCCESS);

    Debug::Progress progress(cluDb.getSize());
#pragma omp parallel
    {
        int thread_idx = 0;
#ifdef OPENMP
        thread_idx = omp_get_thread_num();
#endif

        char keyBuffer[255];
#pragma omp for schedule(dynamic, 100)
        for (size_t i = 0; i < cluDb.getSize(); i++) {
            progress.updateProgress();
            DBKeyType clusterId = cluDb.getDbKey(i);
            size_t cluId = dbr.getId(clusterId);
            char *data = cluDb.getData(i, thread_idx);
            // go through the sequences in the cluster and add them to the initial clustering
            while (*data != '\0') {
                Util::parseKey(data, keyBuffer);
                DBKeyType key = Util::fast_atoi<DBKeyType>(keyBuffer);
                size_t seqId = dbr.getId(key);
                if (seqId == DB_ENTRY_NOT_FOUND) {
                    Debug(Debug::ERROR) << "Key " << key << " of cluster " << cluDb.getDbKey(i) << " is not in the sequence database\n";
                    EXIT(EXIT_FAILURE);
                }
                if (firstMember[cluId] == SIZE_MAX) {
                    firstMember[cluId] = seqId;
                } else {
                    nextMember[lastMember[cluId]] = seqId;
                }
                lastMember[cluId] = seqId;
                data = Util::skipLine(data);
            }
        }
    }
    cluDb.close();

    // merge later clustering steps into the initial clustering step
    int cnt = 2;
    while (!clusterings.empty()) {
        Debug(Debug::INFO) << "Clustering step " << cnt << "\n";

        std::string cluStep = clusterings.front();
        std::string cluStepIndex = cluStep + ".index";
        clusterings.pop_front();

        DBReader<DBKeyType> cluDb(cluStep.c_str(), cluStepIndex.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA);
        cluDb.open(DBReader<DBKeyType>::LINEAR_ACCCESS);

        progress.reset(cluDb.getSize());
        // go through the clusters and merge them into the clusters from the previous clustering step
#pragma omp parallel
        {
            int thread_idx = 0;
#ifdef OPENMP
            thread_idx = omp_get_thread_num();
#endif
            char keyBuffer[255];
#pragma omp for schedule(dynamic, 100)
            for (size_t i = 0; i < cluDb.getSize(); i++) {
                progress.updateProgress();
                // go through the sequences in the cluster and add them and their clusters to the cluster of cluId
                // afterwards, delete the added cluster from the clustering
                size_t cluId = dbr.getId(cluDb.getDbKey(i));
                char *data = cluDb.getData(i, thread_idx);
                while (*data != '\0') {
                    Util::parseKey(data, keyBuffer);
                    DBKeyType key = Util::fast_atoi<DBKeyType>(keyBuffer);
                    size_t seqId = dbr.getId(key);
                    if (seqId == DB_ENTRY_NOT_FOUND) {
                        Debug(Debug::ERROR) << "Key " << key << " of cluster " << cluDb.getDbKey(i) << " is not in the sequence database\n";
                        EXIT(EXIT_FAILURE);
                    }
                    if (seqId != cluId && firstMember[seqId] != SIZE_MAX) { // to avoid copies of the same cluster list
                        if (firstMember[cluId] == SIZE_MAX) {
                            firstMember[cluId] = firstMember[seqId];
                        } else {
                            nextMember[lastMember[cluId]] = firstMember[seqId];
                        }
                        lastMember[cluId] = lastMember[seqId];
                        firstMember[seqId] = SIZE_MAX;
                    }
                    data = Util::skipLine(data);
                }
            }
        }
        cluDb.close();
        cnt++;
    }

    Debug(Debug::INFO) << "Write merged clustering\n";
    DBWriter dbw(par.db2.c_str(), par.db2Index.c_str(), par.threads, par.compressed, Parameters::DBTYPE_CLUSTER_RES);
    dbw.open();
    progress.reset(dbr.getSize());
#pragma omp parallel
    {
        int thread_idx = 0;
#ifdef OPENMP
        thread_idx = omp_get_thread_num();
#endif

        std::string res;
        res.reserve(1024 * 1024);

        char buffer[32];

        // go through all sequences in the database
#pragma omp for schedule(dynamic, 100)
        for (size_t i = 0; i < dbr.getSize(); i++) {
            progress.updateProgress();

            // no cluster for this representative
            if (firstMember[i] == SIZE_MAX) {
                continue;
            }

            // representative
            DBKeyType dbKey = dbr.getDbKey(i);
            for (size_t id = firstMember[i]; id != SIZE_MAX; id = nextMember[id]) {
                char *tmpBuff = Itoa::u64toa_sse2(static_cast<uint64_t>(dbr.getDbKey(id)), buffer);
                size_t length = tmpBuff - buffer - 1;
                res.append(buffer, length);
                res.push_back('\n');
            }

            dbw.writeData(res.c_str(), res.length(), dbKey, thread_idx);
            res.clear();
        }
    }
    dbw.close();
    dbr.close();

    delete[] firstMember;
    delete[] lastMember;
    delete[] nextMember;

    return EXIT_SUCCESS;
}
