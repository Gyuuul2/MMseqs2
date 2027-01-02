#include "DBReader.h"
#include "DBWriter.h"
#include "Debug.h"
#include "DistanceCalculator.h"
#include "FastSort.h"
#include "FileUtil.h"
#include "LinfinityUtil.h"
#include "MMseqsNode.h"
#include "Orf.h"
#include "Parameters.h"
#include "ReducedMatrix.h"
#include "S3Client.h"
#include "SubstitutionMatrix.h"
#include "Util.h"
#include "itoa.h"

#ifdef OPENMP
#include <omp.h>
#endif

struct HashRecord {
    uint64_t hash;
    DBKeyType id;

    bool operator<(const HashRecord &other) const {
        return hash < other.hash || (hash == other.hash && id < other.id);
    }
};

// sequences of one length, sorted by id
struct CandidateSequences {
    std::vector<DBKeyType> ids;
    char *data;
    size_t entryLen;
};

static const char *getSequence(DBReader<DBKeyType> &reader, const CandidateSequences &candidates, size_t id, unsigned int thread_idx) {
    if (candidates.data == NULL) {
        return reader.getData(id, thread_idx);
    }
    size_t candidate = std::lower_bound(candidates.ids.begin(), candidates.ids.end(), id) - candidates.ids.begin();
    return candidates.data + candidate * candidates.entryLen;
}

static size_t findRep(const char **repSeqs, const size_t *repLens, size_t repCount, const char *seq, size_t seqLen, float seqIdThr) {
    for (size_t i = 0; i < repCount; i++) {
        if (repLens[i] != seqLen) {
            continue;
        }
        unsigned int distance = DistanceCalculator::computeInverseHammingDistance(repSeqs[i], seq, seqLen);
        if (static_cast<float>(distance) / static_cast<float>(seqLen) >= seqIdThr) {
            return i;
        }
    }
    return repCount;
}

static void clusterGroup(DBReader<DBKeyType> &reader, const CandidateSequences &candidateSeqs, HashRecord *group, size_t size, float seqIdThr,
                         std::vector<size_t> &unassigned, unsigned int thread_idx, int MAYBE_UNUSED(threads)) {
    unassigned.resize(size);
    for (size_t i = 0; i < size; i++) {
        unassigned[i] = i;
    }
    DBKeyType repIds[64];
    const char *repSeqs[64];
    size_t repLens[64];
    const bool hasPlainEntries = reader.hasPlainEntries();
    std::vector<std::string> repCopies(hasPlainEntries ? 0 : 64);
    while (unassigned.empty() == false) {
        size_t candidateCount = std::min(unassigned.size(), static_cast<size_t>(64));
        size_t repCount = 0;
        for (size_t i = 0; i < candidateCount; i++) {
            DBKeyType id = group[unassigned[i]].id;
            size_t seqLen = reader.getSeqLen(id);
            const char *seq = getSequence(reader, candidateSeqs, id, thread_idx);
            size_t rep = findRep(repSeqs, repLens, repCount, seq, seqLen, seqIdThr);
            if (rep == repCount) {
                if (hasPlainEntries == false) {
                    repCopies[rep].assign(seq, seqLen);
                    seq = repCopies[rep].c_str();
                }
                repIds[rep] = id;
                repSeqs[rep] = seq;
                repLens[rep] = seqLen;
                repCount++;
            }
            group[unassigned[i]].hash = repIds[rep];
        }
        if (candidateCount == unassigned.size()) {
            break;
        }
#pragma omp parallel num_threads(threads)
        {
            unsigned int thrIdx = thread_idx;
#ifdef OPENMP
            if (threads > 1) {
                thrIdx = static_cast<unsigned int>(omp_get_thread_num());
            }
#endif
#pragma omp for schedule(dynamic, 100)
            for (size_t i = candidateCount; i < unassigned.size(); i++) {
                DBKeyType id = group[unassigned[i]].id;
                size_t seqLen = reader.getSeqLen(id);
                const char *seq = getSequence(reader, candidateSeqs, id, thrIdx);
                size_t rep = findRep(repSeqs, repLens, repCount, seq, seqLen, seqIdThr);
                if (rep < repCount) {
                    group[unassigned[i]].hash = repIds[rep];
                    unassigned[i] = SIZE_MAX;
                }
            }
        }
        unassigned.erase(std::remove(unassigned.begin() + candidateCount, unassigned.end(), SIZE_MAX), unassigned.end());
        unassigned.erase(unassigned.begin(), unassigned.begin() + candidateCount);
    }
}

int clusthashfast(int argc, const char **argv, const Command &command) {
    MMseqsNode::init();
    Parameters &par = Parameters::getInstance();
    par.alphabetSize = MultiParam<NuclAA<int>>(NuclAA<int>(Parameters::CLUST_HASH_DEFAULT_ALPH_SIZE, 5));
    par.seqIdThr = static_cast<float>(Parameters::CLUST_HASH_DEFAULT_MIN_SEQ_ID) / 100.0f;
    par.parseParameters(argc, argv, command, true, 0, 0);

    const bool isLinfinity = DBReader<DBKeyType>::getExtendedDbtype(FileUtil::parseDbType(par.db1.c_str())) & Parameters::DBTYPE_EXTENDED_LINFINITY;
    if (isLinfinity) {
        S3Client::init(par);
    }
    DBReader<DBKeyType> reader(par.db1.c_str(), par.db1Index.c_str(), par.threads,
                               DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_LINFINITY);
    reader.open(DBReader<DBKeyType>::NOSORT);
    const bool isNucl = Parameters::isEqualDbtype(reader.getDbtype(), Parameters::DBTYPE_NUCLEOTIDES);
    if (isNucl == false && Parameters::isEqualDbtype(reader.getDbtype(), Parameters::DBTYPE_AMINO_ACIDS) == false) {
        Debug(Debug::ERROR) << "Only amino acid and nucleotide databases are supported\n";
        EXIT(EXIT_FAILURE);
    }
    if (isLinfinity && par.compressed && MMseqsNode::isMaster()) {
        Debug(Debug::WARNING) << "--compressed cannot be combined with linfinity databases (--createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH << ")\n";
        Debug(Debug::WARNING) << "We recompute with --compressed 0\n";
    }
    const size_t threads = static_cast<size_t>(par.threads);
    size_t firstKey = 0;
    size_t keyCount = reader.getSize();
    if (isLinfinity) {
        std::vector<size_t> fileKeyOffsets = reader.getFileKeyOffsets(MMseqsNode::nodeCount);
        firstKey = fileKeyOffsets[MMseqsNode::rank];
        keyCount = fileKeyOffsets[MMseqsNode::rank + 1] - firstKey;
    }

    BaseMatrix *subMat = NULL;
    if (isNucl == false) {
        SubstitutionMatrix sMat(par.scoringMatrixFile.values.aminoacid().c_str(), 2.0, -0.2);
        subMat = new ReducedMatrix(sMat.probMatrix, sMat.subMatrixPseudoCounts, sMat.aa2num, sMat.num2aa, sMat.alphabetSize, par.alphabetSize.values.aminoacid(), 2.0);
    }
    Debug(Debug::INFO) << "Clustering sequences of the same length and the same hash in a "
                       << (isNucl ? par.alphabetSize.values.nucleotide() : par.alphabetSize.values.aminoacid()) << " letter alphabet at " << SSTR(par.seqIdThr) << " sequence identity\n";

    const size_t memoryLimit = Util::computeMemory(par.splitMemoryLimit);
    // key text and index entry, vectors double when they grow
    const size_t keyOutputSize = 2 * (22 + 2 * sizeof(uint64_t));
    const size_t outputKeys = isLinfinity ? std::min(keyCount, std::max(static_cast<size_t>(1) << 20, memoryLimit / 16 / keyOutputSize)) : 0;
    const size_t writeSize = isLinfinity ? std::max(std::min(outputKeys, threads << 20) * keyOutputSize, static_cast<size_t>(1) << 20) : 0;
    const size_t keyMemory = keyCount / 8 + outputKeys * keyOutputSize + writeSize;
    if (keyMemory >= memoryLimit) {
        Debug(Debug::ERROR) << "Not enough memory to run clusthashfast on " << keyCount << " sequences. Raise --split-memory-limit\n";
        EXIT(EXIT_FAILURE);
    }
    const size_t splitMemory = static_cast<size_t>(0.95 * static_cast<double>(memoryLimit - keyMemory));
    const size_t pageSize = Util::getPageSize();

    std::vector<size_t> splitKeyOffsets(1, firstKey);
    std::vector<char> isWholeSplit;
    if (isLinfinity) {
        DBReader<DBKeyType>::Index *index = reader.getIndex();
        size_t splitSize = 0;
        size_t splitKeys = 0;
        for (size_t range = 0; range < reader.getIndexSize(); range++) {
            if (reader.getRangeDataFile(range) != MMseqsNode::rank) {
                continue;
            }
            size_t rangeKeys = reader.getRangeEndId(range) - index[range].id;
            size_t rangeSize = rangeKeys * index[range].length;
            bool isWhole = rangeSize + rangeKeys * sizeof(HashRecord) <= splitMemory;
            if (splitKeys > 0 && (isWhole == false || splitSize + rangeSize + 2 * pageSize > splitMemory / 3
                                 || (splitKeys + rangeKeys) * (sizeof(HashRecord) + 1) > splitMemory / 3)) {
                splitKeyOffsets.push_back(index[range].id);
                isWholeSplit.push_back(true);
                splitSize = 0;
                splitKeys = 0;
            }
            if (isWhole == false) {
                splitKeyOffsets.push_back(reader.getRangeEndId(range));
                isWholeSplit.push_back(false);
                continue;
            }
            splitSize += rangeSize;
            splitKeys += rangeKeys;
        }
        if (splitKeys > 0) {
            splitKeyOffsets.push_back(firstKey + keyCount);
            isWholeSplit.push_back(true);
        }
    } else if (keyCount > 0) {
        bool isWhole = reader.getTotalDataSize() + keyCount * (sizeof(HashRecord) + 1) <= splitMemory;
        if (isWhole == false && (reader.isSortedByOffset() == false || reader.hasPlainEntries() == false)) {
            Debug(Debug::WARNING) << "Cannot read the sequences in batches, they are read through the page cache\n";
            isWhole = true;
        }
        if (isWhole == false) {
            reader.openBatchReader();
        } else if (par.preloadMode != Parameters::PRELOAD_MODE_MMAP) {
            reader.readMmapedDataInMemory();
        }
        splitKeyOffsets.push_back(keyCount);
        isWholeSplit.push_back(isWhole);
    }

    const size_t bitWords = keyCount / 64 + 1;
    uint64_t *representativeBits = new(std::nothrow) uint64_t[bitWords];
    Util::checkAllocation(representativeBits, "Cannot allocate representativeBits memory in clusthashfast");
    std::fill(representativeBits, representativeBits + bitWords - 1, ~0ULL);
    representativeBits[bitWords - 1] = (1ULL << (keyCount % 64)) - 1;

    const std::string repDb = par.db2 + "_redundancy";
    const std::string dataName = par.db2 + "." + SSTR(MMseqsNode::rank);
    const std::string indexName = par.db2 + ".index." + SSTR(MMseqsNode::rank);
    FILE *dataFile = NULL;
    FILE *indexFile = NULL;
    BatchWriter *batchWriter = NULL;
    DBWriter *writer = NULL;
    DBWriter *repWriter = NULL;
    size_t dataSize = 0;
    size_t indexSize = 0;
    if (isLinfinity) {
        dataFile = S3Client::createFile(dataName);
        indexFile = S3Client::createFile(indexName);
        FileUtil::writeFirstBlocks(dataFile, dataName, keyCount);
        FileUtil::writeFirstBlocks(indexFile, indexName, keyCount);
        batchWriter = new BatchWriter(writeSize, par.threads, fileno(dataFile));
    } else {
        writer = new DBWriter(par.db2.c_str(), par.db2Index.c_str(), par.threads, par.compressed, Parameters::DBTYPE_CLUSTER_RES);
        writer->open();
        repWriter = new DBWriter(repDb.c_str(), (repDb + ".index").c_str(), par.threads, 0, Parameters::DBTYPE_OMIT_FILE);
        repWriter->open();
    }
    std::vector<std::string> threadBuffers(threads);
    std::vector<std::vector<uint64_t> > threadEntries(threads);
    std::vector<size_t> hashCounts;
    std::vector<size_t> hashRangeOffsets;
    std::vector<size_t> chunkOffsets;
    std::vector<size_t> groupOffsets;
    std::vector<std::vector<std::pair<size_t, size_t> > > threadLargeGroups(threads);
    CandidateSequences candidates = { std::vector<DBKeyType>(), NULL, 0 };
    std::vector<DBKeyType> &candidateIds = candidates.ids;
    // single entries are too small for S3
    const bool isReadingGroups = isLinfinity && S3Client::isEnabled();
    const size_t candidateOverhead = isReadingGroups ? sizeof(DBKeyType) : pageSize;
    std::vector<HashRecord> hashRangePairs;
    std::vector<Sequence *> threadSeqs(threads, NULL);
    for (size_t i = 0; isNucl == false && i < threads; i++) {
        threadSeqs[i] = new Sequence(par.maxSeqLen, reader.getDbtype(), subMat, 0, false, false);
    }
    HashRecord *records = NULL;
    size_t recordsSize = 0;
    size_t clusterCount = 0;
    MMseqsNode::PrintedProgress nodeProgress;

    for (size_t split = 0; split < isWholeSplit.size(); split++) {
        const size_t splitBegin = splitKeyOffsets[split];
        const size_t splitEnd = splitKeyOffsets[split + 1];
        const size_t splitKeys = splitEnd - splitBegin;
        const bool isWhole = isWholeSplit[split];
        // four requests per S3 connection
        const size_t readSize = std::min(4 * par.threads * BatchReader::MAX_READ_REQUEST_SIZE, splitMemory / (isWhole ? 4 : 8));
        // hash in read chunks, reread shared hashes
        size_t recordCapacity = splitKeys;
        size_t candidateMemory = 0;
        size_t pairMemory = 0;
        hashRangeOffsets.assign(1, 0);
        hashRangeOffsets.push_back(65536);
        if (isWhole == false) {
            // room for two read chunks
            size_t freeMemory = splitMemory - 2 * readSize;
            chunkOffsets = reader.getSplitKeyOffsets(splitBegin, splitEnd, readSize, 0);
            candidateMemory = isReadingGroups ? freeMemory / 4 : 2 * readSize;
            freeMemory -= isReadingGroups ? candidateMemory : 0;
            if (splitKeys * sizeof(HashRecord) <= freeMemory) {
                candidateMemory += freeMemory - splitKeys * sizeof(HashRecord);
            } else {
                // one hash range at a time
                pairMemory = freeMemory / 2;
                recordCapacity = (freeMemory - pairMemory) / sizeof(HashRecord);
                hashCounts.assign(65536, 0);
                hashRangeOffsets.resize(1);
            }
        }
        if (recordCapacity > recordsSize) {
            delete[] records;
            records = new(std::nothrow) HashRecord[recordCapacity];
            Util::checkAllocation(records, "Cannot allocate records memory in clusthashfast");
            recordsSize = recordCapacity;
        }
        hashRangePairs.clear();
        hashRangePairs.reserve(pairMemory / sizeof(HashRecord));
        size_t pairCount = 0;

        // pass 0 counts the low hash bits
        for (size_t pass = (hashRangeOffsets.size() == 1) ? 0 : 1; pass < hashRangeOffsets.size(); pass++) {
            const bool isFiltered = hashRangeOffsets.size() > 2;
            const size_t hashStartRange = (pass == 0) ? 0 : hashRangeOffsets[pass - 1];
            const size_t hashEndRange = (pass == 0) ? 0 : hashRangeOffsets[pass];
            size_t recordCount = 0;
            if (isWhole && isLinfinity) {
                reader.startLoadData(splitBegin, splitEnd, readSize);
            }
            size_t chunk = 0;
            for (size_t chunkBegin = splitBegin, chunkEnd = splitEnd; chunkBegin < splitEnd; chunkBegin = chunkEnd) {
                if (isWhole == false) {
                    chunkEnd = chunkOffsets[++chunk];
                    reader.loadData(chunkBegin, chunkEnd);
                    if (chunk + 1 < chunkOffsets.size()) {
                        reader.prefetchData(chunkEnd, chunkOffsets[chunk + 1]);
                    }
                } else if (isLinfinity) {
                    chunkEnd = reader.waitForLoadedData();
                    if (chunkEnd == splitEnd && split + 1 < isWholeSplit.size() && isWholeSplit[split + 1]
                        && reader.getPrefetchBufferSize(splitEnd, splitKeyOffsets[split + 2]) + std::max(splitKeys, splitKeyOffsets[split + 2] - splitEnd) * (sizeof(HashRecord) + 1) <= splitMemory) {
                        reader.prefetchData(splitEnd, splitKeyOffsets[split + 2]);
                    }
                }
#pragma omp parallel
                {
                    unsigned int thread_idx = 0;
#ifdef OPENMP
                    thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
                    Sequence *seq = threadSeqs[thread_idx];
                    DBReader<DBKeyType>::LoadedBufferCursor cursor;
#pragma omp for schedule(dynamic, 100)
                    for (size_t id = chunkBegin; id < chunkEnd; id++) {
                        size_t seqLen;
                        const char *data;
                        if (isLinfinity) {
                            seqLen = reader.getSeqLenFromRange(cursor.range, id);
                            data = reader.getDataFromLoadedBuffer(id, cursor);
                        } else {
                            seqLen = reader.getSeqLen(id);
                            data = reader.getData(id, thread_idx);
                        }
                        size_t hash = 0;
                        if (isNucl) {
                            size_t reverseHash = 0;
                            for (size_t i = 0; i < seqLen; i++) {
                                hash = hash * 31 + data[i];
                                reverseHash = reverseHash * 31 + Orf::complement(data[seqLen - i - 1]);
                            }
                            hash = std::min(hash, reverseHash);
                        } else {
                            seq->mapSequence(id, id, data, seqLen);
                            hash = Util::hash(seq->numSequence, seq->L);
                        }
                        hash ^= seqLen + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
                        if (pass == 0) {
                            __sync_fetch_and_add(&hashCounts[hash & 0xFFFF], 1);
                        } else if (isFiltered == false) {
                            records[id - splitBegin].hash = hash;
                            records[id - splitBegin].id = id;
                        } else if ((hash & 0xFFFF) >= hashStartRange && (hash & 0xFFFF) < hashEndRange) {
                            size_t pos = __sync_fetch_and_add(&recordCount, 1);
                            records[pos].hash = hash;
                            records[pos].id = id;
                        }
                    }
                }
            }
            if (pass == 0) {
                size_t rangeHashCount = 0;
                for (size_t i = 0; i < hashCounts.size(); i++) {
                    if (hashCounts[i] > recordCapacity) {
                        Debug(Debug::ERROR) << "Not enough memory to hash " << splitKeys << " sequences. Raise --split-memory-limit\n";
                        EXIT(EXIT_FAILURE);
                    }
                    if (rangeHashCount + hashCounts[i] > recordCapacity) {
                        hashRangeOffsets.push_back(i);
                        rangeHashCount = 0;
                    }
                    rangeHashCount += hashCounts[i];
                }
                hashRangeOffsets.push_back(65536);
                continue;
            }
            if (isFiltered == false) {
                recordCount = splitKeys;
            }
            SORT_PARALLEL(records, records + recordCount);
            if (isWhole == false) {
                reader.releaseDataPages();
                // drop hashes of one sequence
                size_t keptCount = 0;
                for (size_t groupBegin = 0, groupEnd; groupBegin < recordCount; groupBegin = groupEnd) {
                    groupEnd = groupBegin + 1;
                    while (groupEnd < recordCount && records[groupEnd].hash == records[groupBegin].hash) {
                        groupEnd++;
                    }
                    if (groupEnd - groupBegin > 1) {
                        std::copy(records + groupBegin, records + groupEnd, records + keptCount);
                        keptCount += groupEnd - groupBegin;
                    }
                }
                recordCount = keptCount;
            }

            for (size_t batchBegin = 0, batchEnd = recordCount; batchBegin < recordCount; batchBegin = batchEnd) {
                if (isWhole == false) {
                    // whole hash groups per batch
                    size_t batchSize = 0;
                    for (batchEnd = batchBegin; batchEnd < recordCount;) {
                        size_t groupEnd = batchEnd;
                        size_t groupSize = 0;
                        do {
                            groupSize += reader.getEntryLen(records[groupEnd].id) + candidateOverhead;
                            groupEnd++;
                        } while (groupEnd < recordCount && records[groupEnd].hash == records[batchEnd].hash);
                        if (batchEnd > batchBegin && batchSize + groupSize > candidateMemory) {
                            break;
                        }
                        if (groupSize - (groupEnd - batchEnd) * candidateOverhead > candidateMemory) {
                            Debug(Debug::ERROR) << "Not enough memory to hash " << groupEnd - batchEnd << " sequences with the same hash. Raise --split-memory-limit\n";
                            EXIT(EXIT_FAILURE);
                        }
                        batchSize += groupSize;
                        batchEnd = groupEnd;
                    }
                    candidateIds.resize(batchEnd - batchBegin);
                    for (size_t i = batchBegin; i < batchEnd; i++) {
                        candidateIds[i - batchBegin] = records[i].id;
                    }
                    SORT_PARALLEL(candidateIds.begin(), candidateIds.end());
                    if (isReadingGroups) {
                        candidates.entryLen = reader.getEntryLen(splitBegin);
                        candidates.data = static_cast<char *>(malloc(candidateIds.size() * candidates.entryLen));
                        Util::checkAllocation(candidates.data, "Can not allocate candidate memory in clusthashfast");
                        size_t candidateBegin = 0;
                        for (size_t chunk = 1; chunk < chunkOffsets.size(); chunk++) {
                            reader.loadData(chunkOffsets[chunk - 1], chunkOffsets[chunk]);
                            if (chunk + 1 < chunkOffsets.size()) {
                                reader.prefetchData(chunkOffsets[chunk], chunkOffsets[chunk + 1]);
                            }
                            size_t candidateEnd = std::lower_bound(candidateIds.begin(), candidateIds.end(), chunkOffsets[chunk]) - candidateIds.begin();
#pragma omp parallel for schedule(static)
                            for (size_t i = candidateBegin; i < candidateEnd; i++) {
                                memcpy(candidates.data + i * candidates.entryLen, reader.getDataFromLoadedBuffer(candidateIds[i]), candidates.entryLen);
                            }
                            candidateBegin = candidateEnd;
                        }
                    } else {
                        reader.loadData(candidateIds);
                    }
                }
                const size_t chunkCount = (batchEnd - batchBegin + 1023) / 1024;
                groupOffsets.resize(chunkCount + 1);
                groupOffsets[chunkCount] = batchEnd;
#pragma omp parallel
                {
                    unsigned int thread_idx = 0;
#ifdef OPENMP
                    thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
                    std::vector<size_t> unassigned;
#pragma omp for schedule(dynamic, 10)
                    for (size_t i = 0; i < chunkCount; i++) {
                        size_t pos = batchBegin + i * 1024;
                        if (i > 0 && records[pos].hash == records[pos - 1].hash) {
                            HashRecord last = { records[pos].hash, static_cast<DBKeyType>(-1) };
                            pos = std::upper_bound(records + pos, records + batchEnd, last) - records;
                        }
                        groupOffsets[i] = pos;
                    }
#pragma omp for schedule(dynamic, 10)
                    for (size_t i = 0; i < chunkCount; i++) {
                        for (size_t groupBegin = groupOffsets[i], groupEnd; groupBegin < groupOffsets[i + 1]; groupBegin = groupEnd) {
                            groupEnd = groupBegin + 1;
                            while (groupEnd < groupOffsets[i + 1] && records[groupEnd].hash == records[groupBegin].hash) {
                                groupEnd++;
                            }
                            if (groupEnd - groupBegin == 1) {
                                records[groupBegin].hash = records[groupBegin].id;
                            } else if (groupEnd - groupBegin > 4096) {
                                threadLargeGroups[thread_idx].push_back(std::make_pair(groupBegin, groupEnd));
                            } else {
                                clusterGroup(reader, candidates, records + groupBegin, groupEnd - groupBegin, par.seqIdThr, unassigned, thread_idx, 1);
                            }
                        }
                    }
                }
                // large groups use all threads
                std::vector<size_t> unassigned;
                for (size_t thread = 0; thread < threads; thread++) {
                    std::vector<std::pair<size_t, size_t> > &largeGroups = threadLargeGroups[thread];
                    for (size_t i = 0; i < largeGroups.size(); i++) {
                        clusterGroup(reader, candidates, records + largeGroups[i].first, largeGroups[i].second - largeGroups[i].first, par.seqIdThr, unassigned, 0, par.threads);
                    }
                    largeGroups.clear();
                }
                free(candidates.data);
                candidates.data = NULL;
            }

            // keep the (representative, member) pairs
            std::vector<size_t> threadMemberCounts(threads, 0);
#pragma omp parallel for schedule(static, 1)
            for (size_t thread = 0; thread < threads; thread++) {
                size_t recordBegin = recordCount * thread / threads;
                size_t memberEnd = recordBegin;
                for (size_t i = recordBegin; i < recordCount * (thread + 1) / threads; i++) {
                    if (records[i].hash != records[i].id) {
                        __sync_fetch_and_and(&representativeBits[(records[i].id - firstKey) / 64], ~(1ULL << ((records[i].id - firstKey) % 64)));
                        records[memberEnd++] = records[i];
                    }
                }
                threadMemberCounts[thread] = memberEnd - recordBegin;
            }
            size_t memberCount = threadMemberCounts[0];
            for (size_t thread = 1; thread < threads; thread++) {
                const HashRecord *members = records + recordCount * thread / threads;
                std::copy(members, members + threadMemberCounts[thread], records + memberCount);
                memberCount += threadMemberCounts[thread];
            }
            if (isFiltered) {
                hashRangePairs.insert(hashRangePairs.end(), records, records + memberCount);
                if (hashRangePairs.size() * sizeof(HashRecord) > pairMemory) {
                    Debug(Debug::ERROR) << "Not enough memory to keep the cluster members of " << splitKeys << " sequences. Raise --split-memory-limit\n";
                    EXIT(EXIT_FAILURE);
                }
            }
            pairCount += memberCount;
        }
        if (isWhole == false || (isLinfinity && (split + 1 == isWholeSplit.size() || isWholeSplit[split + 1] == false))) {
            reader.releaseDataPages();
        }
        HashRecord *pairs = (hashRangeOffsets.size() > 2) ? hashRangePairs.data() : records;
        SORT_PARALLEL(pairs, pairs + pairCount);

        // one chunk keeps standard thread files in order
        const size_t chunkKeys = isLinfinity ? outputKeys / 2 + 1 : splitKeys;
        size_t pairBegin = 0;
        for (size_t idBegin = splitBegin, idEnd = splitEnd; idBegin < splitEnd; idBegin = idEnd) {
            idEnd = std::min(splitEnd, idBegin + chunkKeys);
            HashRecord last = { idEnd, 0 };
            size_t pairEnd = std::lower_bound(pairs + pairBegin, pairs + pairCount, last) - pairs;
            if (pairEnd - pairBegin > chunkKeys) {
                // a cluster larger than a chunk is written alone
                idEnd = std::max(static_cast<size_t>(pairs[pairBegin + chunkKeys].hash), idBegin + 1);
                last.hash = idEnd;
                pairEnd = std::lower_bound(pairs + pairBegin, pairs + pairCount, last) - pairs;
                if (pairEnd - pairBegin > outputKeys) {
                    Debug(Debug::ERROR) << "Not enough memory to write the cluster of representative " << reader.getDbKey(idBegin) << ". Raise --split-memory-limit\n";
                    EXIT(EXIT_FAILURE);
                }
            }
#pragma omp parallel reduction(+:clusterCount)
            {
                unsigned int thread_idx = 0;
                size_t teamSize = 1;
#ifdef OPENMP
                thread_idx = static_cast<unsigned int>(omp_get_thread_num());
                teamSize = static_cast<size_t>(omp_get_num_threads());
#endif
                const size_t threadEnd = idBegin + (idEnd - idBegin) * (thread_idx + 1) / teamSize;
                HashRecord first = { idBegin + (idEnd - idBegin) * thread_idx / teamSize, 0 };
                const HashRecord *pair = std::lower_bound(pairs + pairBegin, pairs + pairEnd, first);
                std::string &data = threadBuffers[thread_idx];
                char buffer[32];
                for (size_t id = first.hash; id < threadEnd; id++) {
                    if (((representativeBits[(id - firstKey) / 64] >> ((id - firstKey) % 64)) & 1) == 0) {
                        continue;
                    }
                    clusterCount++;
                    const HashRecord *members = pair;
                    while (pair < pairs + pairEnd && pair->hash == id) {
                        pair++;
                    }
                    if (isLinfinity && pair == members) {
                        continue;
                    }
                    if (isLinfinity) {
                        threadEntries[thread_idx].push_back(id);
                        threadEntries[thread_idx].push_back(data.size());
                    }
                    DBKeyType key = reader.getDbKey(id);
                    data.append(buffer, Itoa::u64toa_sse2(key, buffer) - buffer - 1);
                    data.push_back('\n');
                    for (; members < pair; members++) {
                        data.append(buffer, Itoa::u64toa_sse2(reader.getDbKey(members->id), buffer) - buffer - 1);
                        data.push_back('\n');
                    }
                    if (isLinfinity) {
                        data.push_back('\0');
                    } else {
                        writer->writeData(data.c_str(), data.size(), key, thread_idx);
                        repWriter->writeIndexEntry(key, reader.getOffset(id), reader.getEntryLen(id), thread_idx);
                        data.clear();
                    }
                }
            }
            if (isLinfinity) {
                LinfinityUtil::writeThreadBuffers(*batchWriter, dataFile, dataName, indexFile, indexName, threadBuffers, threadEntries, dataSize, indexSize);
            }
            pairBegin = pairEnd;
        }
        if (isWhole == false) {
            delete[] records;
            records = NULL;
            recordsSize = 0;
        }
        if (isLinfinity) {
            MMseqsNode::printProgress(nodeProgress, split, split + 1, isWholeSplit.size());
        }
    }
    Util::releasePages(records, recordsSize * sizeof(HashRecord));
    delete[] records;
    for (size_t i = 0; i < threads; i++) {
        delete threadSeqs[i];
    }
    delete subMat;
    Debug(Debug::INFO) << "Size of the sequence database: " << reader.getSize() << "\n";

    if (isLinfinity) {
        delete batchWriter;
        LinfinityUtil::closeClusterFiles(dataFile, dataName, indexFile, indexName, dataSize, indexSize);
        LinfinityUtil::writeRepBits(repDb, reader, representativeBits, firstKey, keyCount);
        MMseqsNode::printPeakMemory(par.db2 + ".merged");
        if (MMseqsNode::isMaster()) {
            DBReader<DBKeyType>::softlinkDb(par.db1, repDb, DBFiles::DATA);
            DBWriter::writeDbtypeFile(repDb.c_str(), reader.getDbtype(), false);
            DBReader<DBKeyType> repReader(repDb.c_str(), (repDb + ".index").c_str(), 1, DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_LINFINITY);
            repReader.open(DBReader<DBKeyType>::NOSORT);
            clusterCount = 0;
            for (size_t range = 0; range < repReader.getIndexSize(); range++) {
                clusterCount += repReader.getRangeRepresentativeCount(range);
            }
            repReader.close();
            DBWriter::writeDbtypeFile(par.db2.c_str(), DBReader<DBKeyType>::setExtendedDbtype(Parameters::DBTYPE_CLUSTER_RES, Parameters::DBTYPE_EXTENDED_LINFINITY), false);
        }
    } else {
        repWriter->close(true, false);
        delete repWriter;
        DBReader<DBKeyType>::softlinkDb(par.db1, repDb, DBFiles::DATA);
        DBWriter::writeDbtypeFile(repDb.c_str(), reader.getDbtype(), reader.isCompressed());
        DBReader<DBKeyType>::softlinkDb(par.db1, repDb, DBFiles::SEQUENCE_ANCILLARY);
        writer->close(true, false);
        delete writer;
    }
    Debug(Debug::INFO) << "Number of clusters: " << clusterCount << "\n";
    delete[] representativeBits;
    reader.close();
    return EXIT_SUCCESS;
}
