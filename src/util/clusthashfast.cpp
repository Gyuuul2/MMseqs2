#include "DBWriter.h"
#include "Util.h"
#include "Parameters.h"
#include "Debug.h"
#include "DBReader.h"
#include "ReducedMatrix.h"
#include "SubstitutionMatrix.h"
#include "DistanceCalculator.h"
#include "Orf.h"
#include "FastSort.h"
#include "itoa.h"
#include "FileUtil.h"
#include <algorithm>
#include <climits>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#ifdef OPENMP
#include <omp.h>
#endif

struct __attribute__((__packed__)) HashIdPair {
    size_t hash;
    DBLocalId id;

    static bool compareByHashAndId(const HashIdPair &first, const HashIdPair &second) {
        if (first.hash != second.hash) {
            return first.hash < second.hash;
        }
        return first.id < second.id;
    }

    static bool compareById(const HashIdPair &first, const HashIdPair &second) {
        return first.id < second.id;
    }
};

struct BatchSeqBits {
    uint64_t seqMask;
    size_t seqsBefore;
};

static size_t getBatchSeqIndex(const BatchSeqBits *batchSeqBits, size_t pos) {
    return batchSeqBits[pos / 64].seqsBefore + __builtin_popcountll(batchSeqBits[pos / 64].seqMask & ((1ull << (pos % 64)) - 1));
}

static size_t findRepresentative(const std::vector<std::string> &repSeqs, const char *seq, size_t length, float seqIdThr) {
    for (size_t rep = 0; rep < repSeqs.size(); rep++) {
        if (repSeqs[rep].size() == length
            && static_cast<float>(DistanceCalculator::computeInverseHammingDistance(repSeqs[rep].data(), seq, length)) / static_cast<float>(length) >= seqIdThr) {
            return rep;
        }
    }
    return repSeqs.size();
}

static const size_t WRITE_SEQS_PER_THREAD = 1024 * 1024;

static size_t findHashStart(const HashIdPair *hashIdPairs, size_t pos, size_t end) {
    if (pos == 0) {
        return 0;
    }
    HashIdPair last = { hashIdPairs[pos - 1].hash, std::numeric_limits<DBLocalId>::max() };
    return std::upper_bound(hashIdPairs + pos, hashIdPairs + end, last, HashIdPair::compareByHashAndId) - hashIdPairs;
}

static void cutOffsetsAtHashStarts(const HashIdPair *hashIdPairs, size_t begin, size_t end, std::vector<size_t> &offsets) {
    size_t threads = offsets.size() - 1;
    for (size_t thread = 0; thread < threads; thread++) {
        offsets[thread] = findHashStart(hashIdPairs, begin + (end - begin) * thread / threads, end);
    }
    offsets[threads] = end;
}

static size_t computeSeqHash(Sequence &seq, size_t id, const char *data, size_t length) {
    size_t hash;
    if (Parameters::isEqualDbtype(seq.getSequenceType(), Parameters::DBTYPE_NUCLEOTIDES)) {
        // like clusthash, the smaller hash of both strands
        size_t forwardHash = 0;
        size_t reverseHash = 0;
        for (size_t i = 0; i < length; i++) {
            forwardHash = forwardHash * 31 + data[i];
            reverseHash = reverseHash * 31 + Orf::complement(data[length - i - 1]);
        }
        hash = std::min(forwardHash, reverseHash);
    } else {
        seq.mapSequence(id, 0, data, length);
        hash = Util::hash(seq.numSequence, seq.L);
    }
    return hash ^ (length + static_cast<size_t>(0x9e3779b97f4a7c15ULL) + (hash << 6) + (hash >> 2));
}

static void fillHashIdPairs(DBReader<DBKeyType> &reader, const BaseMatrix *subMat, size_t maxSeqLen,
                            size_t keyBegin, size_t keyEnd, HashIdPair *hashIdPairs) {
#pragma omp parallel
    {
        unsigned int thread_idx = 0;
#ifdef OPENMP
        thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
        Sequence seq(maxSeqLen, reader.getDbtype(), subMat, 0, false, false);
#pragma omp for schedule(dynamic, 100) nowait
        for (size_t id = keyBegin; id < keyEnd; id++) {
            const char *data = reader.getData(id, thread_idx);
            size_t length = reader.getSeqLen(id);
            hashIdPairs[id - keyBegin].hash = computeSeqHash(seq, id, data, length);
            hashIdPairs[id - keyBegin].id = id;
        }
    }
}

static void loadReadChunk(DBReader<DBKeyType> &reader, size_t firstKey, const std::vector<size_t> &readChunkOffsets, size_t chunk) {
    reader.loadData(firstKey + readChunkOffsets[chunk], firstKey + readChunkOffsets[chunk + 1]);
    if (chunk + 2 < readChunkOffsets.size()) {
        reader.prefetchData(firstKey + readChunkOffsets[chunk + 1], firstKey + readChunkOffsets[chunk + 2]);
    }
}

static std::vector<std::pair<size_t, size_t>> setupHashRanges(DBReader<DBKeyType> &reader, const BaseMatrix *subMat, size_t maxSeqLen,
                                                              size_t firstKey, const std::vector<size_t> &readChunkOffsets, size_t maxRangeSeqCount) {
    size_t *hashDist = new(std::nothrow) size_t[USHRT_MAX + 1];
    Util::checkAllocation(hashDist, "Can not allocate hashDist memory in clusthashfast");
    memset(hashDist, 0, sizeof(size_t) * (USHRT_MAX + 1));
    for (size_t chunk = 0; chunk + 1 < readChunkOffsets.size(); chunk++) {
        size_t readChunkBegin = readChunkOffsets[chunk];
        size_t readChunkEnd = readChunkOffsets[chunk + 1];
        loadReadChunk(reader, firstKey, readChunkOffsets, chunk);
#pragma omp parallel
        {
            unsigned int thread_idx = 0;
#ifdef OPENMP
            thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
            Sequence seq(maxSeqLen, reader.getDbtype(), subMat, 0, false, false);
#pragma omp for schedule(dynamic, 100)
            for (size_t i = readChunkBegin; i < readChunkEnd; i++) {
                size_t id = firstKey + i;
                unsigned short hashValue = static_cast<unsigned short>(computeSeqHash(seq, id, reader.getData(id, thread_idx), reader.getSeqLen(id)));
                __sync_fetch_and_add(&hashDist[hashValue], 1);
            }
        }
    }

    std::vector<std::pair<size_t, size_t>> hashRanges;
    size_t rangeStart = 0;
    size_t rangeSeqCount = 0;
    for (size_t hashValue = 0; hashValue <= USHRT_MAX; hashValue++) {
        if (hashDist[hashValue] > maxRangeSeqCount) {
            Debug(Debug::ERROR) << "Not enough memory to hash " << hashDist[hashValue] << " sequences with the same hash\n"
                                << "Raise --split-memory-limit or use nodes with more memory.\n";
            EXIT(EXIT_FAILURE);
        }
        if (rangeSeqCount + hashDist[hashValue] > maxRangeSeqCount) {
            hashRanges.emplace_back(rangeStart, hashValue);
            rangeStart = hashValue;
            rangeSeqCount = 0;
        }
        rangeSeqCount += hashDist[hashValue];
    }
    hashRanges.emplace_back(rangeStart, USHRT_MAX + 1);
    delete[] hashDist;
    return hashRanges;
}

static size_t fillHashRange(DBReader<DBKeyType> &reader, const BaseMatrix *subMat, size_t maxSeqLen, size_t firstKey, const std::vector<size_t> &readChunkOffsets,
                            const std::pair<size_t, size_t> &hashRange, HashIdPair *hashIdPairs, BatchSeqBits *batchSeqBits) {
    size_t rangeSeqCount = 0;
    for (size_t chunk = 0; chunk + 1 < readChunkOffsets.size(); chunk++) {
        size_t readChunkBegin = readChunkOffsets[chunk];
        size_t readChunkEnd = readChunkOffsets[chunk + 1];
        loadReadChunk(reader, firstKey, readChunkOffsets, chunk);
#pragma omp parallel
        {
            unsigned int thread_idx = 0;
#ifdef OPENMP
            thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
            Sequence seq(maxSeqLen, reader.getDbtype(), subMat, 0, false, false);
            // read chunks start at a multiple of 64
#pragma omp for schedule(dynamic, 1)
            for (size_t i = readChunkBegin / 64; i < (readChunkEnd + 63) / 64; i++) {
                batchSeqBits[i].seqMask = 0;
                for (size_t pos = i * 64; pos < std::min(i * 64 + 64, readChunkEnd); pos++) {
                    size_t id = firstKey + pos;
                    unsigned short hashValue = static_cast<unsigned short>(computeSeqHash(seq, id, reader.getData(id, thread_idx), reader.getSeqLen(id)));
                    if (hashValue >= hashRange.first && hashValue < hashRange.second) {
                        batchSeqBits[i].seqMask |= 1ull << (pos % 64);
                    }
                }
            }
#pragma omp single
            for (size_t i = readChunkBegin / 64; i < (readChunkEnd + 63) / 64; i++) {
                batchSeqBits[i].seqsBefore = rangeSeqCount;
                rangeSeqCount += __builtin_popcountll(batchSeqBits[i].seqMask);
            }
#pragma omp for schedule(dynamic, 1)
            for (size_t i = readChunkBegin / 64; i < (readChunkEnd + 63) / 64; i++) {
                size_t writePos = batchSeqBits[i].seqsBefore;
                for (uint64_t seqMask = batchSeqBits[i].seqMask; seqMask != 0; seqMask &= seqMask - 1) {
                    size_t id = firstKey + i * 64 + __builtin_ctzll(seqMask);
                    hashIdPairs[writePos].hash = computeSeqHash(seq, id, reader.getData(id, thread_idx), reader.getSeqLen(id));
                    hashIdPairs[writePos].id = id;
                    writePos++;
                }
            }
        }
    }
    return rangeSeqCount;
}

static bool isSingleton(const HashIdPair *hashIdPairs, size_t seqCount, size_t pos) {
    return (pos == 0 || hashIdPairs[pos - 1].hash != hashIdPairs[pos].hash) && (pos + 1 == seqCount || hashIdPairs[pos + 1].hash != hashIdPairs[pos].hash);
}

static const char *getBatchSeq(const BatchSeqBits *batchSeqBits, const char *batchSeqs, const size_t *batchSeqOffsets, size_t pos) {
    size_t member = getBatchSeqIndex(batchSeqBits, pos);
    return batchSeqs + batchSeqOffsets[member];
}

static void copyBatchSeqs(DBReader<DBKeyType> &reader, size_t firstKey, size_t seqCount, const std::vector<size_t> &readChunkOffsets, const HashIdPair *batchHashIdPairs, size_t batchSeqCount,
                          BatchSeqBits *batchSeqBits, char *batchSeqs, size_t *batchSeqOffsets) {
    if (batchSeqCount == 0) {
        reader.releaseDataPages();
        return;
    }
    memset(batchSeqBits, 0, sizeof(BatchSeqBits) * (seqCount / 64 + 1));
#pragma omp parallel for
    for (size_t i = 0; i < batchSeqCount; i++) {
        if (isSingleton(batchHashIdPairs, batchSeqCount, i)) {
            continue;
        }
        size_t pos = batchHashIdPairs[i].id - firstKey;
        __sync_fetch_and_or(&batchSeqBits[pos / 64].seqMask, 1ull << (pos % 64));
    }

    size_t memberCount = 0;
    for (size_t i = 0; i < seqCount / 64 + 1; i++) {
        batchSeqBits[i].seqsBefore = memberCount;
        memberCount += __builtin_popcountll(batchSeqBits[i].seqMask);
    }

#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < seqCount / 64 + 1; i++) {
        size_t member = batchSeqBits[i].seqsBefore;
        for (uint64_t seqMask = batchSeqBits[i].seqMask; seqMask != 0; seqMask &= seqMask - 1) {
            batchSeqOffsets[member++] = reader.getSeqLen(firstKey + i * 64 + __builtin_ctzll(seqMask));
        }
    }
    size_t offset = memberCount * sizeof(size_t);
    for (size_t member = 0; member < memberCount; member++) {
        size_t seqLength = batchSeqOffsets[member];
        batchSeqOffsets[member] = offset;
        offset += seqLength;
    }

    // free the prefetched read chunk for the key list
    reader.releaseDataPages();
    std::vector<DBKeyType> readChunkKeys;
    for (size_t chunk = 0; chunk + 1 < readChunkOffsets.size(); chunk++) {
        size_t readChunkBegin = readChunkOffsets[chunk];
        size_t readChunkEnd = readChunkOffsets[chunk + 1];
        size_t firstMember = batchSeqBits[readChunkBegin / 64].seqsBefore;
        size_t endMember = (readChunkEnd < seqCount) ? batchSeqBits[readChunkEnd / 64].seqsBefore : memberCount;
        if (firstMember == endMember) {
            continue;
        }
        readChunkKeys.resize(endMember - firstMember);
#pragma omp parallel for schedule(static)
        for (size_t i = readChunkBegin / 64; i < (readChunkEnd + 63) / 64; i++) {
            size_t member = batchSeqBits[i].seqsBefore - firstMember;
            for (uint64_t seqMask = batchSeqBits[i].seqMask; seqMask != 0; seqMask &= seqMask - 1) {
                readChunkKeys[member++] = firstKey + i * 64 + __builtin_ctzll(seqMask);
            }
        }
        reader.loadData(readChunkKeys);
#pragma omp parallel
        {
            unsigned int thread_idx = 0;
#ifdef OPENMP
            thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
#pragma omp for schedule(dynamic, 1)
            for (size_t i = readChunkBegin / 64; i < (readChunkEnd + 63) / 64; i++) {
                size_t member = batchSeqBits[i].seqsBefore;
                for (uint64_t seqMask = batchSeqBits[i].seqMask; seqMask != 0; seqMask &= seqMask - 1) {
                    size_t id = firstKey + i * 64 + __builtin_ctzll(seqMask);
                    memcpy(batchSeqs + batchSeqOffsets[member], reader.getData(id, thread_idx), reader.getSeqLen(id));
                    member++;
                }
            }
        }
    }
}

int clusthashfast(int argc, const char **argv, const Command &command) {
    Parameters &par = Parameters::getInstance();
    par.alphabetSize = MultiParam<NuclAA<int>>(NuclAA<int>(Parameters::CLUST_HASH_DEFAULT_ALPH_SIZE, 5));
    par.seqIdThr = (float)Parameters::CLUST_HASH_DEFAULT_MIN_SEQ_ID / 100.0f;
    par.parseParameters(argc, argv, command, true, 0, 0);

    DBReader<DBKeyType> reader(par.db1.c_str(), par.db1Index.c_str(), par.threads, DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_INDEX);
    reader.open(DBReader<DBKeyType>::NOSORT);
    const bool isNucleotide = Parameters::isEqualDbtype(reader.getDbtype(), Parameters::DBTYPE_NUCLEOTIDES);
    if (isNucleotide == false && Parameters::isEqualDbtype(reader.getDbtype(), Parameters::DBTYPE_AMINO_ACIDS) == false) {
        Debug(Debug::ERROR) << "Only amino acid and nucleotide databases are supported\n";
        EXIT(EXIT_FAILURE);
    }

    // compressed or padded entries share one buffer per thread
    const bool isCopyingRepSeq = reader.hasPlainEntries() == false;

    const size_t seqCount = reader.getSize();
    DBWriter resultWriter(par.db2.c_str(), par.db2Index.c_str(), 1, par.compressed, Parameters::DBTYPE_CLUSTER_RES);
    resultWriter.open();

    std::string representativeDb = par.db2 + "_redundancy";
    DBWriter representativeWriter(representativeDb.c_str(), (representativeDb + ".index").c_str(), 1, 0, Parameters::DBTYPE_OMIT_FILE);
    representativeWriter.open();

    size_t memoryLimit = Util::computeMemory(par.splitMemoryLimit);
    // key, newline, entry end and index entry, doubled for growth
    size_t writeSeqSize = 2 * (20 + 1 + 1 + 2 * sizeof(uint64_t));
    // a sixteenth of the memory limit for one large cluster
    size_t writeBufferSize = std::min(seqCount, std::max(par.threads * WRITE_SEQS_PER_THREAD, memoryLimit / 16 / writeSeqSize)) * writeSeqSize;
    if (writeBufferSize >= memoryLimit) {
        Debug(Debug::ERROR) << "Not enough memory to run clusthashfast. Memory limit: " << memoryLimit
                            << " bytes, needed: " << writeBufferSize << " bytes.\n"
                            << "Raise --split-memory-limit or use nodes with more memory.\n";
        EXIT(EXIT_FAILURE);
    }
    size_t splitMemoryLimit = static_cast<size_t>(static_cast<double>(memoryLimit - writeBufferSize) * 0.95);

    size_t readChunkSize = std::min(BatchReader::MAX_INFLIGHT_READ_SIZE, splitMemoryLimit / 4);
    // an assigned byte per entry of a large hash group
    size_t hashIdPairSize = sizeof(HashIdPair) + 1;
    const bool splitHashes = seqCount * sizeof(HashIdPair) > splitMemoryLimit;
    size_t hashedSeqCapacity = seqCount;
    if (splitHashes) {
        size_t batchSeqBitsSize = (seqCount / 64 + 1) * sizeof(BatchSeqBits);
        if (splitMemoryLimit <= batchSeqBitsSize + hashIdPairSize) {
            Debug(Debug::ERROR) << "Not enough memory to hash " << seqCount << " sequences. Memory limit: " << splitMemoryLimit
                                << " bytes, needed: " << batchSeqBitsSize + hashIdPairSize << " bytes.\n"
                                << "Raise --split-memory-limit or use nodes with more memory.\n";
            EXIT(EXIT_FAILURE);
        }
        hashedSeqCapacity = (splitMemoryLimit - batchSeqBitsSize) / hashIdPairSize;
    }

    // read the sequences in batches if they do not fit
    bool isReadingBatches = false;
    size_t batchLimit = 0;
    if (par.preloadMode == Parameters::PRELOAD_MODE_AUTO) {
        // a subset maps about a page per entry
        size_t neededMemory = seqCount * hashIdPairSize + std::min(reader.getTotalDataSize(), reader.getDataSize() + seqCount * Util::getPageSize());
        if (neededMemory > splitMemoryLimit) {
            size_t batchSeqBitsSize = (seqCount / 64 + 1) * sizeof(BatchSeqBits);
            size_t freeMemory = splitMemoryLimit - std::min(splitMemoryLimit, seqCount * hashIdPairSize + batchSeqBitsSize);
            // two read buffers take at most half
            readChunkSize = std::min(readChunkSize, freeMemory / 4);
            batchLimit = freeMemory - 2 * readChunkSize;
            // each batch scans the member bits, do not scan more than a batch holds
            isReadingBatches = isCopyingRepSeq == false && reader.isSortedByOffset() && batchLimit > batchSeqBitsSize;
            if (isReadingBatches == false) {
                Debug(Debug::WARNING) << "The sequences and their hash entries need " << Util::formatBytes(neededMemory) << ", more than the free memory of "
                                      << Util::formatBytes(splitMemoryLimit) << ", the sequences are mapped and read in random order. This is slow if they do not fit into the page cache. Raise --split-memory-limit\n";
            }
        }
    }
    if (isReadingBatches) {
        reader.openBatchReader();
    } else if (par.preloadMode != Parameters::PRELOAD_MODE_MMAP) {
        reader.readMmapedDataInMemory();
    }

    std::vector<size_t> threadOffsets(par.threads + 1);
    std::vector<size_t> taskOffsets(par.threads * 16 + 1);
    std::vector<std::string> threadClusterText(par.threads);
    // (representative id, offset) per entry
    std::vector<std::vector<uint64_t> > threadEntries(par.threads);
    size_t clusters = 0;
    BaseMatrix *subMat = NULL;
    if (isNucleotide == false) {
        SubstitutionMatrix sMat(par.scoringMatrixFile.values.aminoacid().c_str(), 2.0, -0.2);
        subMat = new ReducedMatrix(sMat.probMatrix, sMat.subMatrixPseudoCounts, sMat.aa2num, sMat.num2aa, sMat.alphabetSize, par.alphabetSize.values.aminoacid(), 2.0);
    }

    Debug(Debug::INFO) << "Clustering sequences of the same length and the same hash "
                       << (isNucleotide ? "of both strands" : "in a " + SSTR(par.alphabetSize.values.aminoacid()) + " letter alphabet") << " at "
                       << SSTR(par.seqIdThr) << " sequence identity\n";

    std::vector<size_t> readChunkOffsets;
    if (isReadingBatches) {
        readChunkOffsets = reader.getSplitKeyOffsets(0, seqCount, readChunkSize);
    } else {
        readChunkOffsets.push_back(0);
        readChunkOffsets.push_back(seqCount);
    }
    HashIdPair *hashIdPairs = new(std::nothrow) HashIdPair[hashedSeqCapacity];
    Util::checkAllocation(hashIdPairs, "Can not allocate hash entry memory in clusthashfast");

    std::vector<std::pair<size_t, size_t>> hashRanges(1, std::make_pair(0, USHRT_MAX + 1));
    std::vector<size_t> copyBatchOffsets(1, 0);
    BatchSeqBits *batchSeqBits = NULL;
    char *batchSeqs = NULL;
    size_t *batchSeqOffsets = NULL;
    if (splitHashes || isReadingBatches) {
        batchSeqBits = new(std::nothrow) BatchSeqBits[seqCount / 64 + 1];
        Util::checkAllocation(batchSeqBits, "Can not allocate member bit memory in clusthashfast");
    }

    if (isReadingBatches) {
        for (size_t chunk = 0; chunk + 1 < readChunkOffsets.size(); chunk++) {
            loadReadChunk(reader, 0, readChunkOffsets, chunk);
            fillHashIdPairs(reader, subMat, par.maxSeqLen, readChunkOffsets[chunk], readChunkOffsets[chunk + 1], hashIdPairs + readChunkOffsets[chunk]);
        }
        SORT_PARALLEL(hashIdPairs, hashIdPairs + seqCount, HashIdPair::compareByHashAndId);
        // chunks start at whole member bit words
        for (size_t chunk = 1; chunk + 1 < readChunkOffsets.size(); chunk++) {
            readChunkOffsets[chunk] = readChunkOffsets[chunk] / 64 * 64;
        }
        readChunkOffsets.erase(std::unique(readChunkOffsets.begin(), readChunkOffsets.end()), readChunkOffsets.end());

        // pack whole hash groups into batches
        std::vector<size_t> partOffsets(16 * std::max(static_cast<size_t>(par.threads), reader.getDataSize() / batchLimit) + 1);
        cutOffsetsAtHashStarts(hashIdPairs, 0, seqCount, partOffsets);
        std::vector<size_t> partSizes(partOffsets.size() - 1);
#pragma omp parallel for schedule(dynamic, 1) num_threads(par.threads)
        for (size_t part = 0; part < partSizes.size(); part++) {
            size_t partSize = 0;
            for (size_t i = partOffsets[part]; i < partOffsets[part + 1]; i++) {
                partSize += isSingleton(hashIdPairs, seqCount, i) ? 0 : reader.getSeqLen(hashIdPairs[i].id) + sizeof(size_t);
            }
            partSizes[part] = partSize;
        }
        size_t batchSize = 0;
        size_t largestBatchSize = 0;
        for (size_t part = 0; part < partSizes.size(); part++) {
            if (batchSize > 0 && batchSize + partSizes[part] > batchLimit) {
                copyBatchOffsets.push_back(partOffsets[part]);
                batchSize = 0;
            }
            batchSize += partSizes[part];
            largestBatchSize = std::max(largestBatchSize, batchSize);
        }
        copyBatchOffsets.push_back(seqCount);
        Debug(Debug::INFO) << "Sequences do not fit into memory and are compared in " << copyBatchOffsets.size() - 1 << " batches\n";
        if (largestBatchSize > batchLimit) {
            Debug(Debug::WARNING) << "The largest batch of hash groups needs " << Util::formatBytes(largestBatchSize) << ", more than the free memory of "
                                  << Util::formatBytes(batchLimit) << ". Raise --split-memory-limit\n";
        }
        batchSeqs = new(std::nothrow) char[largestBatchSize];
        Util::checkAllocation(batchSeqs, "Can not allocate sequence memory in clusthashfast");
        batchSeqOffsets = (size_t *) batchSeqs;
    } else if (splitHashes) {
        hashRanges = setupHashRanges(reader, subMat, par.maxSeqLen, 0, readChunkOffsets, hashedSeqCapacity);
    } else {
        fillHashIdPairs(reader, subMat, par.maxSeqLen, 0, seqCount, hashIdPairs);
    }

    size_t rangeCount = isReadingBatches ? copyBatchOffsets.size() - 1 : hashRanges.size();
    const bool needsSort = hashRanges.size() > 1;
    for (size_t range = 0; range < rangeCount; range++) {
        HashIdPair *rangeHashIdPairs = hashIdPairs;
        size_t hashedSeqCount = 0;
        if (isReadingBatches) {
            // already sorted by hash and id
            rangeHashIdPairs = hashIdPairs + copyBatchOffsets[range];
            hashedSeqCount = copyBatchOffsets[range + 1] - copyBatchOffsets[range];
        } else {
            hashedSeqCount = seqCount;
            if (splitHashes) {
                hashedSeqCount = fillHashRange(reader, subMat, par.maxSeqLen, 0, readChunkOffsets, hashRanges[range], hashIdPairs, batchSeqBits);
            }
            SORT_PARALLEL(hashIdPairs, hashIdPairs + hashedSeqCount, HashIdPair::compareByHashAndId);
        }
        if (batchSeqs != NULL) {
            copyBatchSeqs(reader, 0, seqCount, readChunkOffsets, rangeHashIdPairs, hashedSeqCount, batchSeqBits, batchSeqs, batchSeqOffsets);
        }

        // cut tasks before hash becomes the representative id
        cutOffsetsAtHashStarts(rangeHashIdPairs, 0, hashedSeqCount, taskOffsets);
        std::vector<std::pair<size_t, size_t>> largeGroups;
#pragma omp parallel for schedule(dynamic, 1) num_threads(par.threads)
        for (size_t task = 0; task < taskOffsets.size() - 1; task++) {
            unsigned int thread_idx = 0;
#ifdef OPENMP
            thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
            size_t taskEnd = taskOffsets[task + 1];
            std::string repSeqCopy;
            for (size_t hashGroupBegin = taskOffsets[task]; hashGroupBegin < taskEnd;) {
                size_t hashGroupEnd = hashGroupBegin + 1;
                while (hashGroupEnd < taskEnd && rangeHashIdPairs[hashGroupEnd].hash == rangeHashIdPairs[hashGroupBegin].hash) {
                    hashGroupEnd++;
                }
                if (hashGroupEnd - hashGroupBegin > 4096) {
#pragma omp critical
                    {
                        largeGroups.emplace_back(hashGroupBegin, hashGroupEnd);
                    }
                    hashGroupBegin = hashGroupEnd;
                    continue;
                }
                // the first id is the smallest, swaps break the id order
                for (size_t i = hashGroupBegin; i < hashGroupEnd;) {
                    if (i > hashGroupBegin) {
                        std::iter_swap(rangeHashIdPairs + i, std::min_element(rangeHashIdPairs + i, rangeHashIdPairs + hashGroupEnd, HashIdPair::compareById));
                    }
                    DBLocalId repId = rangeHashIdPairs[i].id;
                    rangeHashIdPairs[i++].hash = repId;
                    if (i == hashGroupEnd) {
                        break;
                    }
                    unsigned int repLength = reader.getSeqLen(repId);
                    const char *repSeq = (batchSeqs == NULL) ? reader.getData(repId, thread_idx) : getBatchSeq(batchSeqBits, batchSeqs, batchSeqOffsets, repId);
                    if (isCopyingRepSeq) {
                        repSeqCopy.assign(repSeq, repLength);
                        repSeq = repSeqCopy.data();
                    }
                    for (size_t j = i; j < hashGroupEnd; j++) {
                        DBLocalId memberId = rangeHashIdPairs[j].id;
                        if (reader.getSeqLen(memberId) != repLength) {
                            continue;
                        }
                        const char *memberSeq = (batchSeqs == NULL) ? reader.getData(memberId, thread_idx) : getBatchSeq(batchSeqBits, batchSeqs, batchSeqOffsets, memberId);
                        unsigned int distance = DistanceCalculator::computeInverseHammingDistance(repSeq, memberSeq, repLength);
                        if (static_cast<float>(distance) / static_cast<float>(repLength) >= par.seqIdThr) {
                            std::swap(rangeHashIdPairs[i], rangeHashIdPairs[j]);
                            rangeHashIdPairs[i++].hash = repId;
                        }
                    }
                }
                hashGroupBegin = hashGroupEnd;
            }
        }

        // pick representatives serially, assign the rest in parallel
        SORT_SERIAL(largeGroups.begin(), largeGroups.end());
        std::vector<char> assigned;
        std::vector<DBLocalId> reps;
        std::vector<std::string> repSeqs;
        for (size_t group = 0; group < largeGroups.size(); group++) {
            size_t begin = largeGroups[group].first;
            size_t end = largeGroups[group].second;
            assigned.assign(end - begin, 0);
            for (size_t i = begin; i < end;) {
                reps.clear();
                repSeqs.clear();
                for (size_t candidates = 0; i < end && candidates < 64; i++) {
                    if (assigned[i - begin]) {
                        continue;
                    }
                    candidates++;
                    DBLocalId id = rangeHashIdPairs[i].id;
                    size_t seqLength = reader.getSeqLen(id);
                    const char *seq = (batchSeqs == NULL) ? reader.getData(id, 0) : getBatchSeq(batchSeqBits, batchSeqs, batchSeqOffsets, id);
                    size_t rep = findRepresentative(repSeqs, seq, seqLength, par.seqIdThr);
                    if (rep == repSeqs.size()) {
                        reps.push_back(id);
                        repSeqs.emplace_back(seq, seqLength);
                    }
                    rangeHashIdPairs[i].hash = reps[rep];
                }
#pragma omp parallel for schedule(dynamic, 100) num_threads(par.threads)
                for (size_t j = i; j < end; j++) {
                    unsigned int thread_idx = 0;
#ifdef OPENMP
                    thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
                    if (assigned[j - begin]) {
                        continue;
                    }
                    DBLocalId id = rangeHashIdPairs[j].id;
                    size_t seqLength = reader.getSeqLen(id);
                    const char *seq = (batchSeqs == NULL) ? reader.getData(id, thread_idx) : getBatchSeq(batchSeqBits, batchSeqs, batchSeqOffsets, id);
                    size_t rep = findRepresentative(repSeqs, seq, seqLength, par.seqIdThr);
                    if (rep < repSeqs.size()) {
                        rangeHashIdPairs[j].hash = reps[rep];
                        assigned[j - begin] = 1;
                    }
                }
            }
        }

        if (isReadingBatches) {
            if (range + 1 < rangeCount) {
                continue;
            }
            // write all batches in one order
            delete[] batchSeqs;
            batchSeqs = NULL;
            rangeHashIdPairs = hashIdPairs;
            hashedSeqCount = seqCount;
        }

        // gather each cluster, representative first
        SORT_PARALLEL(rangeHashIdPairs, rangeHashIdPairs + hashedSeqCount, HashIdPair::compareByHashAndId);
        for (size_t writeBegin = 0, writeEnd; writeBegin < hashedSeqCount; writeBegin = writeEnd) {
            writeEnd = findHashStart(rangeHashIdPairs, std::min(hashedSeqCount, writeBegin + WRITE_SEQS_PER_THREAD * par.threads), hashedSeqCount);
            cutOffsetsAtHashStarts(rangeHashIdPairs, writeBegin, writeEnd, threadOffsets);
#pragma omp parallel for schedule(dynamic, 1) num_threads(par.threads)
            for (int thread = 0; thread < par.threads; thread++) {
                std::string &data = threadClusterText[thread];
                std::vector<uint64_t> &entries = threadEntries[thread];
                data.clear();
                entries.clear();
                char keyBuffer[32];
                size_t threadEnd = threadOffsets[thread + 1];
                for (size_t clusterBegin = threadOffsets[thread]; clusterBegin < threadEnd;) {
                    size_t clusterEnd = clusterBegin + 1;
                    while (clusterEnd < threadEnd && rangeHashIdPairs[clusterEnd].hash == rangeHashIdPairs[clusterBegin].hash) {
                        clusterEnd++;
                    }
                    DBLocalId repId = rangeHashIdPairs[clusterBegin].id;
                    if ((clusterEnd - clusterBegin) * writeSeqSize > writeBufferSize) {
                        Debug(Debug::ERROR) << "Not enough memory to write the cluster of representative " << reader.getDbKey(repId) << " with " << clusterEnd - clusterBegin
                                            << " members. Write buffer: " << writeBufferSize << " bytes, needed: " << (clusterEnd - clusterBegin) * writeSeqSize << " bytes.\n"
                                            << "Raise --split-memory-limit or use nodes with more memory.\n";
                        EXIT(EXIT_FAILURE);
                    }
                    entries.push_back(repId);
                    entries.push_back(data.size());
                    for (size_t i = clusterBegin; i < clusterEnd; i++) {
                        char *end = Itoa::u64toa_sse2(static_cast<uint64_t>(reader.getDbKey(rangeHashIdPairs[i].id)), keyBuffer);
                        *(end - 1) = '\n';
                        data.append(keyBuffer, end - keyBuffer);
                    }
                    data.push_back('\0');
                    clusterBegin = clusterEnd;
                }
            }
            for (int thread = 0; thread < par.threads; thread++) {
                const std::string &data = threadClusterText[thread];
                const std::vector<uint64_t> &entries = threadEntries[thread];
                for (size_t i = 0; i < entries.size(); i += 2) {
                    DBLocalId repId = entries[i];
                    size_t entryEnd = (i + 2 < entries.size()) ? entries[i + 3] : data.size();
                    resultWriter.writeData(data.data() + entries[i + 1], entryEnd - entries[i + 1] - 1, reader.getDbKey(repId), 0);
                    representativeWriter.writeIndexEntry(reader.getDbKey(repId), reader.getOffset(repId), reader.getEntryLen(repId), 0);
                }
                clusters += entries.size() / 2;
            }
        }
    }

    delete[] batchSeqBits;
    reader.releaseDataPages();
    Util::releasePages(hashIdPairs, hashedSeqCapacity * sizeof(HashIdPair));
    delete[] hashIdPairs;

    const int dbtype = reader.getDbtype();
    const int isCompressed = reader.isCompressed();
    reader.close();
    // unsorted only if the input was split into hash ranges
    representativeWriter.close(false, needsSort);

    DBReader<DBKeyType>::softlinkDb(par.db1, representativeDb, DBFiles::DATA);
    DBWriter::writeDbtypeFile(representativeDb.c_str(), dbtype, isCompressed);
    DBReader<DBKeyType>::softlinkDb(par.db1, representativeDb, DBFiles::SEQUENCE_ANCILLARY);
    // close last, workflows skip this step once its dbtype exists
    resultWriter.close(false, needsSort);
    Debug(Debug::INFO) << "Size of the sequence database: " << seqCount << "\n";
    Debug(Debug::INFO) << "Number of clusters: " << clusters << "\n";
    delete subMat;
    return EXIT_SUCCESS;
}
