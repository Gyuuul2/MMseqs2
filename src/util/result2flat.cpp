#include <cstdio>
#include <Parameters.h>

#include "DBReader.h"
#include "Debug.h"
#include "Util.h"
#include "FileUtil.h"
#include "LinfinityUtil.h"
#include "MMseqsNode.h"
#include "S3Client.h"
#include "Timer.h"

#ifdef OPENMP
#include <omp.h>
#endif

static void appendFastaHeader(std::string &buffer, char *header, bool useHeader) {
    buffer.push_back('>');
    if (useHeader) {
        buffer.append(header, Util::skipLine(header) - header);
        if (buffer.back() == '\n') {
            buffer.back() = ' ';
        }
    } else {
        buffer.append(Util::parseFastaHeader(header));
    }
    buffer.push_back('\n');
}

static void readClusterKeys(const std::string &clu, const std::vector<size_t> &cluKeyOffsets, size_t keyBegin, size_t keyEnd, std::vector<DBKeyType> &keys) {
    keys.clear();
    size_t pairsPerRead = 1024 * 1024 / (2 * sizeof(uint64_t));
    for (size_t node = 0; node < MMseqsNode::nodeCount; node++) {
        size_t from = std::max(keyBegin, cluKeyOffsets[node]);
        size_t to = std::min(keyEnd, cluKeyOffsets[node + 1]);
        if (from >= to) {
            continue;
        }
        std::string cluData = clu + "." + SSTR(node);
        std::string cluIndex = clu + ".index." + SSTR(node);
        DBReader<DBKeyType> cluDb(cluData.c_str(), cluIndex.c_str(), 1, DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_LINFINITY);
        cluDb.open(DBReader<DBKeyType>::NOSORT);
        size_t entryBegin = cluDb.findEntryByKey(from);
        size_t entryEnd = cluDb.findEntryByKey(to);
        size_t nodeKeysBegin = keys.size();
        keys.resize(nodeKeysBegin + entryEnd - entryBegin);
#pragma omp parallel
        {
            std::vector<uint64_t> indexPairs(2 * pairsPerRead);
#pragma omp for schedule(dynamic, 1)
            for (size_t entry = entryBegin; entry < entryEnd; entry += pairsPerRead) {
                size_t pairCount = std::min(pairsPerRead, entryEnd - entry);
                cluDb.readIndexPairs(entry, entry + pairCount, indexPairs.data());
                for (size_t i = 0; i < pairCount; i++) {
                    keys[nodeKeysBegin + entry - entryBegin + i] = indexPairs[2 * i];
                }
            }
        }
        cluDb.close();
    }
}

int result2flat(int argc, const char **argv, const Command &command) {
    MMseqsNode::init();
    Parameters &par = Parameters::getInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    const bool isLinfinity = DBReader<DBKeyType>::getExtendedDbtype(FileUtil::parseDbType(par.db1.c_str())) & Parameters::DBTYPE_EXTENDED_LINFINITY;
    if (isLinfinity) {
        S3Client::init(par, false);
    }
    DBReader<DBKeyType> querydb_header(par.hdr1.c_str(), isLinfinity ? (par.db1 + ".file_keys").c_str() : par.hdr1Index.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX|DBReader<DBKeyType>::USE_DATA|DBReader<DBKeyType>::USE_LINFINITY);
    querydb_header.open(DBReader<DBKeyType>::NOSORT);
    if (isLinfinity) {
        Timer timer;
        DBReader<DBKeyType> seqDbr(par.db1.c_str(), par.db1Index.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX|DBReader<DBKeyType>::USE_DATA|DBReader<DBKeyType>::USE_LINFINITY);
        seqDbr.open(DBReader<DBKeyType>::NOSORT);

        std::string fastaFile = par.db4 + "." + SSTR(MMseqsNode::rank);
        FILE *fastaFP = FileUtil::openAndDelete(fastaFile.c_str(), "w");

        // node key splits that fit in memory
        std::vector<size_t> cluKeyOffsets = LinfinityUtil::getClusterKeyOffsets(par.db3 + "_fasta.cluster_key_offsets", par.db3, seqDbr.getSize());
        std::vector<size_t> fileKeyOffsets = seqDbr.getFileKeyOffsets(MMseqsNode::nodeCount);
        size_t fileFirstKey = fileKeyOffsets[MMseqsNode::rank];
        size_t fileEndKey = fileKeyOffsets[MMseqsNode::rank + 1];
        // name, offset and representative key
        size_t keySize = querydb_header.getHeadersSize(fileFirstKey, fileEndKey) / std::max((size_t) 1, fileEndKey - fileFirstKey) + 2 * sizeof(uint64_t);
        size_t splitSize = std::max((size_t) 1, Util::computeMemory(par.splitMemoryLimit) / 8);
        std::vector<size_t> sequenceKeyOffsets = seqDbr.getSplitKeyOffsets(fileFirstKey, fileEndKey, splitSize, keySize);
        // halve splits whose names do not fit
        std::vector<size_t> splitKeyOffsets(1, fileFirstKey);
        for (size_t split = 1; split < sequenceKeyOffsets.size(); split++) {
            LinfinityUtil::addHeaderSplits(querydb_header, sequenceKeyOffsets[split], splitSize, splitKeyOffsets);
        }
        Debug(Debug::INFO) << "Writing the representative sequences to " << par.db4 << ".<node>, one file per node\n";
        size_t splitCount = splitKeyOffsets.size() - 1;

        size_t entriesPerBatch = 4096;
        size_t batchesPerWrite = 4 * static_cast<size_t>(par.threads);
        std::vector<std::string> batchFastaText(batchesPerWrite);
        std::vector<size_t> batchOffsets(batchesPerWrite + 1);
        // unwritten tail of the file
        std::vector<char> writeBuffer;
        size_t bufferedSize = 0;
        size_t writtenSize = 0;
        std::vector<DBKeyType> repKeys;
        MMseqsNode::PrintedProgress progress;
        for (size_t split = 0; split < splitCount; split++) {
            querydb_header.loadData(splitKeyOffsets[split], splitKeyOffsets[split + 1]);
            seqDbr.loadData(splitKeyOffsets[split], splitKeyOffsets[split + 1]);
            if (split + 1 < splitCount) {
                querydb_header.prefetchData(splitKeyOffsets[split + 1], splitKeyOffsets[split + 2]);
                seqDbr.prefetchData(splitKeyOffsets[split + 1], splitKeyOffsets[split + 2]);
            }
            readClusterKeys(par.db3, cluKeyOffsets, splitKeyOffsets[split], splitKeyOffsets[split + 1], repKeys);
            for (size_t writeBegin = 0; writeBegin < repKeys.size(); writeBegin += batchesPerWrite * entriesPerBatch) {
                size_t writeEnd = std::min(repKeys.size(), writeBegin + batchesPerWrite * entriesPerBatch);
                size_t batchCount = (writeEnd - writeBegin + entriesPerBatch - 1) / entriesPerBatch;
#pragma omp parallel
                {
                    unsigned int thread_idx = 0;
#ifdef OPENMP
                    thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
#pragma omp for schedule(dynamic, 1)
                    for (size_t batch = 0; batch < batchCount; batch++) {
                        std::string &buffer = batchFastaText[batch];
                        buffer.clear();
                        for (size_t i = writeBegin + batch * entriesPerBatch; i < std::min(writeEnd, writeBegin + (batch + 1) * entriesPerBatch); i++) {
                            DBKeyType key = repKeys[i];
                            appendFastaHeader(buffer, querydb_header.getData(key, thread_idx), par.useHeader);
                            // sequence with newline, without the null byte
                            buffer.append(seqDbr.getData(key, thread_idx), seqDbr.getSeqLen(key) + 1);
                        }
                    }
                }
                batchOffsets[0] = bufferedSize;
                for (size_t batch = 0; batch < batchCount; batch++) {
                    batchOffsets[batch + 1] = batchOffsets[batch] + batchFastaText[batch].size();
                }
                bufferedSize = batchOffsets[batchCount];
                writeBuffer.resize(std::max(writeBuffer.size(), bufferedSize));
#pragma omp parallel for schedule(dynamic, 1)
                for (size_t batch = 0; batch < batchCount; batch++) {
                    memcpy(writeBuffer.data() + batchOffsets[batch], batchFastaText[batch].data(), batchFastaText[batch].size());
                }
                // concurrent writes share no page
                size_t alignedSize = bufferedSize / BatchReader::MAX_READ_REQUEST_SIZE * BatchReader::MAX_READ_REQUEST_SIZE;
#pragma omp parallel for schedule(dynamic, 1)
                for (size_t offset = 0; offset < alignedSize; offset += BatchReader::MAX_READ_REQUEST_SIZE) {
                    FileUtil::pwriteAll(fileno(fastaFP), fastaFile.c_str(), writeBuffer.data() + offset, BatchReader::MAX_READ_REQUEST_SIZE, writtenSize + offset);
                }
                bufferedSize -= alignedSize;
                memmove(writeBuffer.data(), writeBuffer.data() + alignedSize, bufferedSize);
                writtenSize += alignedSize;
            }
            MMseqsNode::printProgress(progress, split, split + 1, splitCount);
        }

        FileUtil::pwriteAll(fileno(fastaFP), fastaFile.c_str(), writeBuffer.data(), bufferedSize, writtenSize);
        FileUtil::closeSharedFile(fastaFP, fastaFile);
        MMseqsNode::printPhaseTime("writing the representative sequences", timer);
        MMseqsNode::printPeakMemory(par.db3 + ".merged");
        seqDbr.close();
        querydb_header.close();
        return EXIT_SUCCESS;
    }

    querydb_header.readMmapedDataInMemory();

    DBReader<DBKeyType> targetdb_header(par.hdr2.c_str(), par.hdr2Index.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX|DBReader<DBKeyType>::USE_DATA);
    targetdb_header.open(DBReader<DBKeyType>::NOSORT);
    targetdb_header.readMmapedDataInMemory();

    DBReader<DBKeyType> dbr_data(par.db3.c_str(), par.db3Index.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX|DBReader<DBKeyType>::USE_DATA);
    dbr_data.open(DBReader<DBKeyType>::LINEAR_ACCCESS);

    FILE *fastaFP = fopen(par.db4.c_str(), "w");
    if (fastaFP == NULL) {
        Debug(Debug::ERROR) << "Cannot open " << par.db4 << " for writing\n";
        EXIT(EXIT_FAILURE);
    }

    size_t entriesPerBatch = 1024;
    size_t batchesPerWrite = 16 * static_cast<size_t>(par.threads);
    size_t bytesPerWrite = 8 * 1024 * 1024 * static_cast<size_t>(par.threads);
    std::vector<std::string> batchFastaText(batchesPerWrite);
    size_t entryCount = dbr_data.getSize();
    for (size_t writeBegin = 0, writeEnd = 0; writeBegin < entryCount; writeBegin = writeEnd) {
        // fewer entries per write for long sequences
        for (size_t bytes = 0; writeEnd < entryCount && writeEnd - writeBegin < batchesPerWrite * entriesPerBatch && bytes < bytesPerWrite; writeEnd++) {
            bytes += dbr_data.getEntryLen(writeEnd);
        }
        size_t batchCount = (writeEnd - writeBegin + entriesPerBatch - 1) / entriesPerBatch;
#pragma omp parallel
        {
            unsigned int thread_idx = 0;
#ifdef OPENMP
            thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
#pragma omp for schedule(dynamic, 1)
            for (size_t batch = 0; batch < batchCount; batch++) {
                std::string &buffer = batchFastaText[batch];
                buffer.clear();
                for (size_t i = writeBegin + batch * entriesPerBatch; i < std::min(writeEnd, writeBegin + (batch + 1) * entriesPerBatch); i++) {
                    DBKeyType key = dbr_data.getDbKey(i);
                    appendFastaHeader(buffer, querydb_header.getDataByDBKey(key, thread_idx), par.useHeader);

                    // write data
                    char *data = dbr_data.getData(i, thread_idx);
                    const char * words[2];
                    while (*data != '\0') {
                        Util::getWordsOfLine(data, words, 2);
                        char *target_header_data = NULL;
                        size_t keyLen = 0;
                        for(size_t  i = 0; i < DbValidator::resultDb.size(); i++){
                            if(Parameters::isEqualDbtype(dbr_data.getDbtype(), DbValidator::resultDb[i])  ) {
                                keyLen = Util::skipNoneWhitespace(words[0]);
                                const DBKeyType dbKey = Util::fast_atoi<DBKeyType>(words[0]);
                                target_header_data = targetdb_header.getDataByDBKey(dbKey, thread_idx);
                            }
                        }
                        std::string dataStr;
                        if (par.useHeader == true && target_header_data != NULL)
                        {
                            dataStr = Util::parseFastaHeader(target_header_data);
                            char *endLenData = Util::skipLine(data);
                            char *dataWithoutKey = data + keyLen;
                            size_t dataToCopySize = endLenData - dataWithoutKey;
                            dataStr.append(dataWithoutKey, dataToCopySize);
                        } else {
                            char *startLine = data;
                            char *endLine = Util::skipLine(data);
                            size_t n = endLine - startLine;
                            dataStr = std::string(startLine, n);
                        }

                        // newline at the end
                        if (dataStr.length() > 0) {
                            if (dataStr[dataStr.length() - 1] != '\n') {
                                dataStr.push_back('\n');
                            }
                        }

                        buffer.append(dataStr);
                        data = Util::skipLine(data);
                    }
                }
            }
        }
        for (size_t batch = 0; batch < batchCount; batch++) {
            fwrite(batchFastaText[batch].data(), sizeof(char), batchFastaText[batch].size(), fastaFP);
        }
    }

    if (ferror(fastaFP) != 0 || fclose(fastaFP) != 0) {
        Debug(Debug::ERROR) << "Cannot write file " << par.db4 << "\n";
        EXIT(EXIT_FAILURE);
    }
    targetdb_header.close();
    querydb_header.close();
    dbr_data.close();

    return EXIT_SUCCESS;
}
