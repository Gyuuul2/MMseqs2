/*
 * createdb
 * written by Martin Steinegger <martin.steinegger@snu.ac.kr>.
 * modified by Maria Hauser <mhauser@genzentrum.lmu.de> (splitting into sequences/headers databases)
 * modified by Milot Mirdita <milot@mirdita.de>
 */
#include "ByteParser.h"
#include "FileUtil.h"
#include "DBWriter.h"
#include "Debug.h"
#include "Util.h"
#include "KSeqWrapper.h"
#include "LinfinityUtil.h"
#include "itoa.h"
#include "FastSort.h"
#include "Masker.h"
#include "MMseqsNode.h"
#include "S3Client.h"

#include "zstd/contrib/seekable_format/zstd_seekable.h"
#include <unistd.h>
#include <numeric>

#ifdef OPENMP
#include <omp.h>
#endif

// Sort the data file in-place using your index array
int sortWithIndex(const char *dataFileSeq,
                  const char *indexFileSeq,
                  const char *dataFileHeader,
                  const char *indexFileHeader)
{
    DBReader<DBKeyType> reader(dataFileSeq, indexFileSeq, 1, DBReader<DBKeyType>::USE_INDEX);
    reader.open(DBReader<DBKeyType>::HARDNOSORT);
    DBReader<DBKeyType>::Index *index = reader.getIndex();
    struct stat st;
    if (stat(dataFileSeq, &st) != 0) {
        Debug(Debug::ERROR) << "stat failed: " << dataFileSeq << "\n";
        EXIT(EXIT_FAILURE);
    }
    const size_t seqfileSize = st.st_size;

    FILE *fin = FileUtil::openFileOrDie(dataFileSeq, "rb", true);
    char * buf = new char [seqfileSize];
    size_t got = fread(buf, 1, seqfileSize, fin);
    if (got != seqfileSize) {
        Debug(Debug::ERROR) << "short read: " << dataFileSeq << "\n";
        EXIT(EXIT_FAILURE);
    }
    fclose(fin);
    // needed to keep the information in what line the id was originally
    for (size_t i = 0; i < reader.getSize(); i++) {
        index[i].id = i;
    }

    SORT_PARALLEL(index, index + reader.getSize(), DBReader<DBKeyType>::Index::compareByLength);

    FILE *seqOut = FileUtil::openFileOrDie(dataFileSeq, "wb", true);
    setvbuf(seqOut, NULL, _IOFBF, 1024*1024*50);
    size_t offset = 0;
    for (size_t i = 0; i < reader.getSize(); i++) {
        size_t written = fwrite(buf + index[i].offset, 1, index[i].length, seqOut);
        if (written != static_cast<size_t>(index[i].length)) {
            Debug(Debug::ERROR) << "Can not write to data file " << dataFileSeq << "\n";
            EXIT(EXIT_FAILURE);
        }
        index[i].offset = offset;
        offset += written;
    }
    fclose(seqOut);

    if (stat(dataFileHeader, &st) != 0) {
        Debug(Debug::ERROR) << "stat failed: " << dataFileHeader << "\n";
        EXIT(EXIT_FAILURE);
    }
    const size_t headFileSize = st.st_size;
    if(headFileSize > seqfileSize){
        delete [] buf;
        buf = new char [headFileSize];
    }
    fin = FileUtil::openFileOrDie(dataFileHeader, "rb", true);
    got = fread(buf, 1, headFileSize, fin);
    if (got != headFileSize) {
        Debug(Debug::ERROR) << "short read: " << dataFileHeader << "\n";
        EXIT(EXIT_FAILURE);
    }
    fclose(fin);

    DBReader<DBKeyType> header(dataFileHeader, indexFileHeader, 1, DBReader<DBKeyType>::USE_INDEX);
    header.open(DBReader<DBKeyType>::HARDNOSORT);
    DBReader<DBKeyType>::Index *headerIndex = header.getIndex();
    FILE *headerout = FileUtil::openFileOrDie(dataFileHeader, "wb", true);
    setvbuf(headerout, NULL, _IOFBF, 1024*1024*50);
    offset = 0;
    for (size_t i = 0; i < header.getSize(); i++) {
        size_t sortedId = static_cast<size_t>(index[i].id);
        size_t written = fwrite(buf + headerIndex[sortedId].offset, 1, headerIndex[sortedId].length, headerout);
        // reconstruct old id
        index[i].id = headerIndex[sortedId].id;
        if (written != static_cast<size_t>(headerIndex[sortedId].length)) {
            Debug(Debug::ERROR) << "Can not write to data file " << dataFileHeader << "\n";
            EXIT(EXIT_FAILURE);
        }
        headerIndex[sortedId].offset = offset;
        offset += written;
    }
    fclose(headerout);
    delete [] buf;

    SORT_PARALLEL(index, index + reader.getSize(), DBReader<DBKeyType>::Index::compareByOffset);
    {
        std::string tmpIndex = std::string(indexFileSeq) + ".tmp";
        FILE *indexout = FileUtil::openFileOrDie(tmpIndex.c_str(), "wb", false);
        DBWriter::writeIndex(indexout, reader.getSize(), index);
        fclose(indexout);
        FileUtil::move(tmpIndex.c_str(), indexFileSeq);

        std::string tmpHeaderIndex = std::string(indexFileHeader) + ".tmp";
        FILE *headerIndexOut = FileUtil::openFileOrDie(tmpHeaderIndex.c_str(), "wb", false);
        DBWriter::writeIndex(headerIndexOut, header.getSize(), headerIndex);
        fclose(headerIndexOut);
        FileUtil::move(tmpHeaderIndex.c_str(), indexFileHeader);
    }

    reader.close();
    header.close();
    return 0;
}

int mergeSequentialByJointIndex(
        char ** dataFiles,
        char ** indexFiles,
        char ** dataFilesHeader,
        char ** indexFilesHeader,
        char * outDataFile,
        char * outIndexFile,
        char * outHeaderDataFile,
        char * outHeaderIndexFile,
        const char * outLookupFile,
        std::vector<unsigned int>* sourceLookup,
        size_t totalEntries,
        size_t shuffleSplits
) {
    struct JointEntry {
        unsigned int fileIdx;
        DBKeyType id;
        unsigned int length;
        JointEntry(unsigned int fileIdx, DBKeyType id, unsigned int length)
            : fileIdx(fileIdx), id(id), length(length) {}

        bool operator<(JointEntry const &o) const {
            if (length != o.length){
                return length < o.length;
            }
            return id < o.id;
        }
    };

    std::vector<JointEntry> joint;
    joint.reserve(totalEntries);
    size_t maxLen = 0;
    for (size_t i = 0; i < shuffleSplits; i++) {
        DBReader<DBKeyType> reader(
                dataFiles[i],
                indexFiles[i],
                1,
                DBReader<DBKeyType>::USE_INDEX
        );
        reader.open(DBReader<DBKeyType>::HARDNOSORT);
        DBReader<DBKeyType>::Index* index = reader.getIndex();
        for(size_t j = 0; j < reader.getSize(); j++){
            joint.emplace_back((unsigned int)i, index[j].id, index[j].length);
            maxLen = std::max(maxLen, static_cast<size_t>(index[j].length));
        }
        reader.close();
    }

    SORT_PARALLEL(joint.begin(), joint.end());

    // 4) Open each data file once (no fseek later)
    std::vector<FILE*> inFileSeq(shuffleSplits);
    std::vector<FILE*> inFileHeader(shuffleSplits);

    for (size_t i = 0; i < shuffleSplits; i++) {
        inFileSeq[i] = FileUtil::openFileOrDie(
            dataFiles[i], "rb", true
        );
        inFileHeader[i] = FileUtil::openFileOrDie(
            dataFilesHeader[i], "rb", true
        );
    }

    FILE *fout = FileUtil::openAndDelete(outDataFile, "wb");
    setvbuf(fout, NULL, _IOFBF, 1024*1024*50);
    FILE *idxOut = FileUtil::openAndDelete(outIndexFile, "wb");
    setvbuf(idxOut, NULL, _IOFBF, 1024*1024*50);
    FILE *foutHeader  = FileUtil::openAndDelete(outHeaderDataFile, "wb");
    setvbuf(foutHeader, NULL, _IOFBF, 1024*1024*50);
    FILE *foutLookup  = FileUtil::openAndDelete(outLookupFile, "wb");
    setvbuf(foutLookup, NULL, _IOFBF, 1024*1024*50);
    FILE *idxOutHeader = FileUtil::openAndDelete(outHeaderIndexFile, "wb");
    setvbuf(idxOutHeader, NULL, _IOFBF, 1024*1024*50);

    struct FileBuffer {
        std::vector<char> buffer;
        size_t pos, end;
        FILE *file;
        FileBuffer(FILE* f) : buffer(1024 * 1024), pos(0), end(0), file(f) {}

        bool refill() {
            pos = 0;
            // read 1 MB
            end = fread(buffer.data(), 1, 1024 * 1024, file);
            return end != 0;
        }

        bool getChar(char &ch) {
            if (pos >= end && !refill()) { return false; }
            ch = buffer[pos++];
            return true;
        }
    };

    // Create buffers for each header file
    std::vector<FileBuffer> headerBuffers;
    std::vector<char> writeHeaderBuf;
    headerBuffers.reserve(shuffleSplits);
    for (size_t i = 0; i < shuffleSplits; i++) {
        headerBuffers.emplace_back(inFileHeader[i]);
    }
    size_t mergedOffset = 0;
    size_t mergedOffsetHeader = 0;
    std::vector<char> scratch(maxLen);
    DBReader<DBKeyType>::Index entry;
    DBReader<DBKeyType>::LookupEntry lookupEntry;

    char indexBuffer[1024];
    std::string lookupBuffer;
    const int ALIGN = 4;
    const char pad_buffer[4] = {20, 20, 20, 20}; // pre-filled buffer
    for(size_t i = 0; i < joint.size(); i++){
        JointEntry qe = joint[i];
        size_t read = fread(scratch.data(), 1, qe.length, inFileSeq[qe.fileIdx]);
        if (UNLIKELY(read != static_cast<size_t>(qe.length))) {
            Debug(Debug::ERROR) << "Can not read to data file " << dataFiles[qe.fileIdx] << "\n";
            EXIT(EXIT_FAILURE);
        }
        size_t written = fwrite(scratch.data(), 1, qe.length, fout);
        const size_t sequencepadding = (qe.length % ALIGN == 0) ? 0 : ALIGN - qe.length % ALIGN;
        written +=  fwrite(pad_buffer, 1, sequencepadding, fout);
        if (UNLIKELY(written != qe.length + sequencepadding)) {
            Debug(Debug::ERROR) << "Can not write to data file " << outDataFile << "\n";
            EXIT(EXIT_FAILURE);
        }

        writeHeaderBuf.clear();
        char ch;
        do {
            if (!headerBuffers[qe.fileIdx].getChar(ch)) {
                Debug(Debug::ERROR) << "Unexpected EOF in header file " <<  qe.fileIdx << "\n";
                EXIT(EXIT_FAILURE);
            }
            writeHeaderBuf.push_back(ch);
        } while (ch != '\0');

        lookupEntry.id = i;
        lookupEntry.entryName = Util::parseFastaHeader(writeHeaderBuf.data());
        if (lookupEntry.entryName.empty()) {
            Debug(Debug::WARNING) << "Cannot extract identifier from entry " << lookupEntry.id  << "\n";
        }
        lookupEntry.fileNumber = sourceLookup[qe.fileIdx][(qe.id - qe.fileIdx) / 32];
        lookupBuffer.clear();
        DBReader<DBKeyType>::lookupEntryToBuffer(lookupBuffer, lookupEntry);
        written = fwrite(lookupBuffer.data(), 1, lookupBuffer.size(), foutLookup);
        if (UNLIKELY(written != lookupBuffer.size())) {
            Debug(Debug::ERROR) << "Can not write to lookup file " << outLookupFile << "\n";
            EXIT(EXIT_FAILURE);
        }
        written = fwrite(writeHeaderBuf.data(), 1, writeHeaderBuf.size(), foutHeader);
        if (UNLIKELY(written != writeHeaderBuf.size())) {
            Debug(Debug::ERROR) << "Can not write to header file " << outHeaderDataFile << "\n";
            EXIT(EXIT_FAILURE);
        }

        entry.offset = mergedOffset;
        // + 2 is needed for newline and null character
        entry.length = qe.length + 2;
        entry.id = i;
        DBWriter::writeIndexEntryToFile(idxOut, indexBuffer, entry);
        entry.length = writeHeaderBuf.size();
        entry.offset = mergedOffsetHeader;
        DBWriter::writeIndexEntryToFile(idxOutHeader, indexBuffer, entry);
        mergedOffset += qe.length + sequencepadding;
        mergedOffsetHeader += writeHeaderBuf.size();
    }

    fclose(fout);
    fclose(idxOut);
    fclose(foutHeader);
    fclose(foutLookup);
    fclose(idxOutHeader);
    for (size_t i = 0; i < inFileSeq.size(); i++) {
        fclose(inFileSeq[i]);
        fclose(inFileHeader[i]);
        FileUtil::remove(dataFiles[i]);
        FileUtil::remove(indexFiles[i]);
        FileUtil::remove(dataFilesHeader[i]);
        FileUtil::remove(indexFilesHeader[i]);
    }
    return 0;
}

// overwrites the index of reader
static void writeInLengthOrder(DBReader<DBKeyType> &reader, const std::string &dataFile, const std::vector<std::pair<size_t, size_t>> &lengthOrder,
                               size_t identifierOffset, size_t threads, size_t memoryLimit) {
    DBReader<DBKeyType>::Index *index = reader.getIndex();
    const size_t entries = reader.getSize();
    std::vector<size_t> outOffsets(entries);
    std::vector<size_t> blockOffsets(threads + 1, 0);

    size_t arrayMemory = entries * (sizeof(std::pair<size_t, size_t>) + sizeof(size_t));
    size_t chunkSize = (memoryLimit > arrayMemory) ? (memoryLimit - arrayMemory) / (2 * threads) : 0;
    chunkSize = std::min(chunkSize, std::min((reader.getDataSize() + threads - 1) / threads, static_cast<size_t>(64 * 1024 * 1024)));
    std::vector<size_t> chunkStarts = reader.getSplitKeyOffsets(0, entries, chunkSize, 0);
    size_t maxChunkSize = 0;
    for (size_t chunk = 0; chunk + 1 < chunkStarts.size(); chunk++) {
        size_t last = chunkStarts[chunk + 1] - 1;
        maxChunkSize = std::max(maxChunkSize, index[last].offset + index[last].length - index[chunkStarts[chunk]].offset);
    }

    std::string dataFileTmp = dataFile + ".tmp";
    FILE *dataIn = FileUtil::openFileOrDie(dataFile.c_str(), "r", true);
    FILE *dataOut = FileUtil::openAndDelete(dataFileTmp.c_str(), "w");
#pragma omp parallel num_threads(threads)
    {
#pragma omp for schedule(static)
        for (size_t block = 0; block < threads; block++) {
            for (size_t i = entries * block / threads; i < entries * (block + 1) / threads; i++) {
                blockOffsets[block + 1] += index[lengthOrder[i].first].length;
            }
        }
#pragma omp single
        std::partial_sum(blockOffsets.begin(), blockOffsets.end(), blockOffsets.begin());
#pragma omp for schedule(static)
        for (size_t block = 0; block < threads; block++) {
            size_t offset = blockOffsets[block];
            for (size_t i = entries * block / threads; i < entries * (block + 1) / threads; i++) {
                size_t id = lengthOrder[i].first;
                index[id].id = identifierOffset + i;
                outOffsets[id] = offset;
                offset += index[id].length;
            }
        }

        std::vector<char> readBuffer(maxChunkSize);
        std::vector<char> writeBuffer(maxChunkSize);
        std::vector<std::pair<size_t, size_t>> chunkOrder;
#pragma omp for schedule(dynamic, 1)
        for (size_t chunk = 0; chunk < chunkStarts.size() - 1; chunk++) {
            size_t first = chunkStarts[chunk];
            size_t last = chunkStarts[chunk + 1];
            size_t readOffset = index[first].offset;
            FileUtil::preadAll(fileno(dataIn), dataFile.c_str(), readBuffer.data(), index[last - 1].offset + index[last - 1].length - readOffset, readOffset);
            chunkOrder.resize(last - first);
            for (size_t i = first; i < last; i++) {
                chunkOrder[i - first] = std::make_pair(outOffsets[i], i);
            }
            SORT_SERIAL(chunkOrder.begin(), chunkOrder.end());
            size_t writePos = 0;
            for (size_t i = 0; i < chunkOrder.size(); i++) {
                DBReader<DBKeyType>::Index &entry = index[chunkOrder[i].second];
                memcpy(writeBuffer.data() + writePos, readBuffer.data() + (entry.offset - readOffset), entry.length);
                writePos += entry.length;
                entry.offset = chunkOrder[i].first;
                // entries of one length follow each other
                size_t writeEnd = entry.offset + entry.length;
                if (i + 1 == chunkOrder.size() || chunkOrder[i + 1].first != writeEnd) {
                    FileUtil::pwriteAll(fileno(dataOut), dataFileTmp.c_str(), writeBuffer.data(), writePos, writeEnd - writePos);
                    writePos = 0;
                }
            }
        }
    }

    SORT_PARALLEL(index, index + entries, DBReader<DBKeyType>::Index::compareByOffset);
    std::string indexFile = dataFile + ".index";
    std::string indexFileTmp = indexFile + ".tmp";
    FILE *indexOut = FileUtil::openAndDelete(indexFileTmp.c_str(), "w");
    DBWriter::writeIndex(indexOut, entries, index);
    if (fclose(dataIn) != 0 || fclose(dataOut) != 0 || fclose(indexOut) != 0) {
        Debug(Debug::ERROR) << "Cannot close database " << dataFile << "\n";
        EXIT(EXIT_FAILURE);
    }
    FileUtil::move(dataFileTmp.c_str(), dataFile.c_str());
    FileUtil::move(indexFileTmp.c_str(), indexFile.c_str());
}

void processSeqBatch(Parameters & par, DBWriter &seqWriter, DBWriter &hdrWriter, BaseMatrix *subMat, int querySeqType,
                     Masker ** masker, Sequence ** seqs, size_t currId,
                     std::vector<std::pair<std::vector<char>, std::string>> &entries, const size_t entriesSize,
                     unsigned int shuffleSplits){
    if(masker[0] == NULL){
        for(int i = 0; i < par.threads; i++){
            masker[i] = new Masker(*subMat);
            seqs[i] = new Sequence(par.maxSeqLen, querySeqType, subMat, 0, false, false);
        }
    }

#pragma omp parallel num_threads(par.threads)
    {
        unsigned int thread_idx = 0;
#ifdef OPENMP
        thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
#pragma omp for schedule(dynamic, 10)
        for (size_t i = 0; i < entriesSize; i++) {
            seqs[thread_idx]->mapSequence(currId + i, currId + i, entries[i].first.data(), entries[i].first.size());
            const unsigned char *numSequence = seqs[thread_idx]->numSequence;
            std::copy_n(numSequence, seqs[thread_idx]->L, entries[i].first.begin());
            masker[thread_idx]->maskSequence(*seqs[thread_idx], par.maskMode, par.maskProb, par.maskLowerCaseMode,
                                             par.maskNrepeats);

            for (int j = 0; j < seqs[thread_idx]->L; j++) {
                entries[i].first[j] = (numSequence[j] == masker[thread_idx]->maskLetterNum) ? entries[i].first[j] + 32
                                                                                            : entries[i].first[j];
            }
        }
    }

    for (size_t i = 0; i < entriesSize; i++) {
        size_t id = currId + i;
        size_t splitIdx = id % shuffleSplits;
        seqWriter.writeData(entries[i].first.data(), entries[i].first.size(), currId + i, splitIdx, false);
        hdrWriter.writeData(entries[i].second.c_str(), entries[i].second.length(), currId + i, splitIdx);
    }
}

static bool isNucleotideSequence(const char *seq, size_t len) {
    size_t cnt = 0;
    for (size_t i = 0; i < len; i++) {
        switch (toupper(seq[i])) {
            case 'T':
            case 'A':
            case 'G':
            case 'C':
            case 'U':
            case 'N':
                cnt++;
                break;
        }
    }
    const float nuclDNAFraction = static_cast<float>(cnt) / static_cast<float>(len);
    return nuclDNAFraction > 0.9;
}

enum DataFileType { SEQUENCE_DATA, HEADER_DATA, HEADER_OFFSETS, DATA_FILE_TYPE_COUNT };
static const char *const DATA_FILE_SUFFIXES[DATA_FILE_TYPE_COUNT] = {".", "_h.", "_h.index."};

struct LengthRangeLayout {
    size_t length;
    size_t sequenceCount;
    size_t headerSize;
    size_t offsets[DATA_FILE_TYPE_COUNT];
    size_t fileIdx;

    static bool compareByLength(const LengthRangeLayout &first, const LengthRangeLayout &second) {
        return first.length > second.length;
    }
};

struct InputSplit {
    size_t fileIdx;
    size_t start;
    size_t end;
};

// length, offset in length, size, stored size
static const size_t COMPRESSED_BLOCK_HEADER_SIZE = 4 * sizeof(uint64_t);
static const size_t MAX_COMPRESSED_BLOCK_SIZE = 64 * 1024;

static size_t getCompressedBlockHeaderSize(size_t entryCount, size_t maxSeqLen, size_t dataSize) {
    return (DATA_FILE_TYPE_COUNT * (std::min(entryCount, maxSeqLen) + 1) + dataSize / MAX_COMPRESSED_BLOCK_SIZE) * COMPRESSED_BLOCK_HEADER_SIZE;
}

struct SentLengthRow {
    // input split in the upper 32 bits
    uint64_t flush;
    uint64_t fileIdx;
    uint64_t length;
    uint64_t sequenceCount;
    uint64_t headerSize;
    uint64_t starts[DATA_FILE_TYPE_COUNT];
    uint64_t ends[DATA_FILE_TYPE_COUNT];

    static bool compareByLength(const SentLengthRow &first, const SentLengthRow &second) {
        if (first.length != second.length) {
            return first.length > second.length;
        }
        return first.flush < second.flush;
    }

    static bool compareByFlush(const SentLengthRow &first, const SentLengthRow &second) {
        if (first.flush != second.flush) {
            return first.flush < second.flush;
        }
        return first.length > second.length;
    }
};

static bool compareRangeToLength(const LengthRangeLayout &range, size_t length) {
    return range.length > length;
}

struct SequenceRange {
    size_t node;
    size_t fileIdx;
    size_t start;
    size_t end;
    size_t directStart;
    size_t directEnd;
    size_t edgeOffset;
    size_t sentOffset;
};

struct DeviceLocalTmp {
    std::string name;
    size_t neededSize;
    size_t freeSize;
};

static bool compareOffsetToSequenceRange(size_t sentOffset, const SequenceRange &seqRange) {
    return sentOffset < seqRange.sentOffset;
}

static void flushBufferToExchange(char *buffer, size_t bufferPos, char *sortedBuffer, ZSTD_CCtx *cctx, uint64_t flush,
                                  FILE *exchangeFile, const std::string &exchangeFileName, int sequenceFd, const std::string &sequenceFileName,
                                  std::vector<SentLengthRow> &sentRows, size_t &exchangeSize, size_t &writtenSequenceSize, size_t sentSequenceFileIdx) {
    std::vector<SentLengthRow> rows;
    // row + 1 of each length, after sorting its row
    std::vector<size_t> lengthRows;
    for (size_t pos = 0; pos < bufferPos; ) {
        size_t seqSize = strlen(buffer + pos) + 1;
        size_t hdrSize = strlen(buffer + pos + seqSize) + 1;
        lengthRows.resize(std::max(lengthRows.size(), seqSize - 1), 0);
        size_t &lengthRow = lengthRows[seqSize - 2];
        if (lengthRow == 0) {
            SentLengthRow row = {flush, sentSequenceFileIdx, seqSize - 2, 0, 0, {}, {}};
            rows.push_back(row);
            lengthRow = rows.size();
        }
        rows[lengthRow - 1].sequenceCount++;
        rows[lengthRow - 1].headerSize += hdrSize;
        pos += seqSize + hdrSize;
    }
    SORT_SERIAL(rows.begin(), rows.end(), SentLengthRow::compareByLength);

    size_t rowCount = rows.size();
    std::vector<size_t> sortedOffsets(DATA_FILE_TYPE_COUNT * rowCount + 1, 0);
    for (size_t i = 0; i < rowCount; i++) {
        lengthRows[rows[i].length] = i;
        sortedOffsets[SEQUENCE_DATA * rowCount + i + 1] = rows[i].sequenceCount * (rows[i].length + 2);
        sortedOffsets[HEADER_DATA * rowCount + i + 1] = rows[i].headerSize;
        sortedOffsets[HEADER_OFFSETS * rowCount + i + 1] = rows[i].sequenceCount * sizeof(uint64_t);
    }
    std::partial_sum(sortedOffsets.begin(), sortedOffsets.end(), sortedOffsets.begin());

    std::vector<size_t> writtenSizes(DATA_FILE_TYPE_COUNT * rowCount, 0);
    for (size_t pos = 0; pos < bufferPos; ) {
        size_t seqSize = strlen(buffer + pos) + 1;
        size_t hdrSize = strlen(buffer + pos + seqSize) + 1;
        size_t row = lengthRows[seqSize - 2];
        size_t seqIdx = SEQUENCE_DATA * rowCount + row;
        size_t hdrIdx = HEADER_DATA * rowCount + row;
        size_t offsetIdx = HEADER_OFFSETS * rowCount + row;
        uint64_t headerOffset = writtenSizes[hdrIdx];
        memcpy(sortedBuffer + sortedOffsets[seqIdx] + writtenSizes[seqIdx], buffer + pos, seqSize);
        memcpy(sortedBuffer + sortedOffsets[hdrIdx] + writtenSizes[hdrIdx], buffer + pos + seqSize, hdrSize);
        memcpy(sortedBuffer + sortedOffsets[offsetIdx] + writtenSizes[offsetIdx], &headerOffset, sizeof(uint64_t));
        writtenSizes[seqIdx] += seqSize;
        writtenSizes[hdrIdx] += hdrSize;
        writtenSizes[offsetIdx] += sizeof(uint64_t);
        pos += seqSize + hdrSize;
    }

    size_t compressedPos = 0;
    for (size_t fileType = 0; fileType < DATA_FILE_TYPE_COUNT; fileType++) {
        for (size_t i = 0; i < rowCount; i++) {
            rows[i].starts[fileType] = compressedPos;
            const char *lengthData = sortedBuffer + sortedOffsets[fileType * rowCount + i];
            size_t lengthSize = sortedOffsets[fileType * rowCount + i + 1] - sortedOffsets[fileType * rowCount + i];
            for (size_t blockOffset = 0; blockOffset < lengthSize; blockOffset += MAX_COMPRESSED_BLOCK_SIZE) {
                size_t blockSize = std::min(MAX_COMPRESSED_BLOCK_SIZE, lengthSize - blockOffset);
                char *compressed = buffer + compressedPos + COMPRESSED_BLOCK_HEADER_SIZE;
                size_t storedSize = ZSTD_compressCCtx(cctx, compressed, blockSize - 1, lengthData + blockOffset, blockSize, 1);
                if (ZSTD_isError(storedSize)) {
                    memcpy(compressed, lengthData + blockOffset, blockSize);
                    storedSize = blockSize;
                }
                uint64_t blockHeader[] = { rows[i].length, blockOffset, blockSize, storedSize };
                memcpy(buffer + compressedPos, blockHeader, COMPRESSED_BLOCK_HEADER_SIZE);
                compressedPos += COMPRESSED_BLOCK_HEADER_SIZE + storedSize;
            }
            rows[i].ends[fileType] = compressedPos;
        }
    }

    size_t sequenceSize = rows.back().ends[SEQUENCE_DATA];
    size_t sequenceOffset = __sync_fetch_and_add(&writtenSequenceSize, sequenceSize);
    size_t offset = __sync_fetch_and_add(&exchangeSize, compressedPos - sequenceSize);
    for (size_t i = 0; i < rowCount; i++) {
        rows[i].starts[SEQUENCE_DATA] += sequenceOffset;
        rows[i].ends[SEQUENCE_DATA] += sequenceOffset;
        for (size_t fileType = HEADER_DATA; fileType < DATA_FILE_TYPE_COUNT; fileType++) {
            rows[i].starts[fileType] = rows[i].starts[fileType] - sequenceSize + offset;
            rows[i].ends[fileType] = rows[i].ends[fileType] - sequenceSize + offset;
        }
    }
#pragma omp critical
    sentRows.insert(sentRows.end(), rows.begin(), rows.end());
    S3Client::write(sequenceFd, sequenceFileName.c_str(), buffer, sequenceSize, sequenceOffset);
    S3Client::write(fileno(exchangeFile), exchangeFileName.c_str(), buffer + sequenceSize, compressedPos - sequenceSize, offset);
}

static int createdbLinfinity(Parameters &par, const std::vector<std::string> &filenames, const std::string &dataFile) {
    if (sizeof(DBKeyType) < sizeof(uint64_t)) {
        Debug(Debug::ERROR) << "--createdb-mode " << par.createdbMode << " needs 64-bit IDs. Compile MMseqs2 with -DMMSEQS_INT64_IDS=1\n";
        EXIT(EXIT_FAILURE);
    }
    if (FileUtil::fileExists(par.db1dbtype.c_str()) == true) {
        Debug(Debug::ERROR) << "Database input cannot be combined with --createdb-mode " << par.createdbMode << "\n";
        EXIT(EXIT_FAILURE);
    }
    if (par.filenames[0] == "stdin") {
        Debug(Debug::ERROR) << "Stdin input cannot be combined with --createdb-mode " << par.createdbMode << "\n";
        EXIT(EXIT_FAILURE);
    }
    if (MMseqsNode::isMaster()) {
        if (par.maskNrepeats > 0) {
            Debug(Debug::WARNING) << "Masking can only be used with --createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_GPU << "\n";
            Debug(Debug::WARNING) << "We recompute with --mask 0 or --mask-n-repeat 0\n";
        }
        if (par.compressed) {
            Debug(Debug::WARNING) << "Compressed database cannot be combined with --createdb-mode " << par.createdbMode << "\n";
            Debug(Debug::WARNING) << "We recompute with --compressed 0\n";
        }
        if (par.identifierOffset != 0) {
            Debug(Debug::WARNING) << "Identifier offset cannot be combined with --createdb-mode " << par.createdbMode << "\n";
            Debug(Debug::WARNING) << "We recompute with --id-offset 0\n";
        }
    }
    if (par.s3Tmp.empty() == false) {
        S3Client::init(par);
        S3Client::stopRemoving();
        Debug(Debug::INFO) << "lin8clust removes the S3 objects of " << dataFile << "_sent_entries, otherwise remove them with rmdb\n";
    }

    std::string planPrefix = dataFile + ".splitplan.";
    if (MMseqsNode::isMaster()) {
        std::vector<size_t> fileSizes(filenames.size());
        size_t totalSize = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(par.threads) reduction(+:totalSize)
        for (size_t i = 0; i < filenames.size(); i++) {
            struct stat sb;
            if (FileUtil::statSharedFile(filenames[i], &sb) == false) {
                Debug(Debug::ERROR) << "File " << filenames[i] << " does not exist\n";
                EXIT(EXIT_FAILURE);
            }
            if (S_ISREG(sb.st_mode) == false) {
                Debug(Debug::ERROR) << "Cannot split " << filenames[i] << ": linfinity createdb needs a regular file\n";
                EXIT(EXIT_FAILURE);
            }
            fileSizes[i] = sb.st_size;
            totalSize += fileSizes[i];
        }

        int dbType = (par.dbType == 1) ? Parameters::DBTYPE_AMINO_ACIDS : Parameters::DBTYPE_NUCLEOTIDES;
        if (par.dbType == 0) {
            // check for the first 10 sequences if they are nucleotide sequences
            size_t sampleCount = 0;
            for (size_t i = 0; i < filenames.size() && sampleCount < 10; i++) {
                KSeqWrapper *kseq = KSeqFactory(filenames[i].c_str());
                for (; sampleCount < 10 && kseq->ReadEntry(); sampleCount++) {
                    if (isNucleotideSequence(kseq->entry.sequence.s, kseq->entry.sequence.l) == false) {
                        dbType = Parameters::DBTYPE_AMINO_ACIDS;
                    }
                }
                delete kseq;
            }
        }

        size_t splitSize = std::max((size_t) 1, totalSize / (MMseqsNode::nodeCount * par.threads));
        std::vector<size_t> fileSplitSizes(filenames.size(), splitSize);
        size_t unsplitFileCount = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(par.threads) reduction(+:unsplitFileCount)
        for (size_t i = 0; i < filenames.size(); i++) {
            if (fileSizes[i] <= splitSize) {
                continue;
            }
            bool isSplittable = Util::endsWith(".gz", filenames[i]) == false && Util::endsWith(".bz2", filenames[i]) == false;
            if (isSplittable) {
                KSeqWrapper *kseq = KSeqFactory(filenames[i].c_str());
                bool hasEntry = kseq->ReadEntry();
                while (hasEntry && kseq->entry.sequence.l == 0) {
                    hasEntry = kseq->ReadEntry();
                }
                isSplittable = hasEntry && kseq->entry.qual.l == 0;
                delete kseq;
            }
            // pzstd files start with a skippable frame
            if (isSplittable && (Util::endsWith(".zst", filenames[i]) || Util::endsWith(".zstd", filenames[i]))) {
                FILE *handle = FileUtil::openFileOrDie(filenames[i].c_str(), "r", true);
                uint32_t header[3];
                isSplittable = fread(header, sizeof(uint32_t), 3, handle) == 3 && header[0] == ZSTD_MAGIC_SKIPPABLE_START && header[1] == 4;
                if (fclose(handle) != 0) {
                    Debug(Debug::ERROR) << "Cannot close file " << filenames[i] << "\n";
                    EXIT(EXIT_FAILURE);
                }
            }
            if (isSplittable == false) {
                fileSplitSizes[i] = fileSizes[i];
                unsplitFileCount++;
            }
        }

        if (unsplitFileCount > 0) {
            Debug(Debug::WARNING) << unsplitFileCount << " input files larger than " << ByteParser::formatBytes(splitSize) << " cannot be split and are read by one thread each\n";
            Debug(Debug::WARNING) << "Please use uncompressed FASTA or compress it with pzstd\n";
        }

        std::vector<InputSplit> inputSplits;
        std::vector<size_t> inputSplitOffsets(1, 0);
        for (size_t i = 0; i < filenames.size(); i++) {
            for (size_t start = 0; start < fileSizes[i]; start += fileSplitSizes[i]) {
                InputSplit inputSplit = {i, start, std::min(start + fileSplitSizes[i], fileSizes[i])};
                inputSplits.push_back(inputSplit);
                inputSplitOffsets.push_back(inputSplitOffsets.back() + (inputSplit.end - inputSplit.start));
            }
        }

        size_t inputSplitCount = inputSplits.size();
        std::vector<size_t> nodeInputSplitOffsets(MMseqsNode::nodeCount + 1, inputSplitCount);
        nodeInputSplitOffsets[0] = 0;
        for (unsigned int node = 0; node + 1 < MMseqsNode::nodeCount; node++) {
            size_t targetSize = totalSize / MMseqsNode::nodeCount * (node + 1);
            size_t maxEnd = (inputSplitCount >= MMseqsNode::nodeCount) ? inputSplitCount - (MMseqsNode::nodeCount - node - 1) : inputSplitCount;
            size_t nearestEnd = std::lower_bound(inputSplitOffsets.begin(), inputSplitOffsets.end(), targetSize) - inputSplitOffsets.begin();
            if (nearestEnd > 0 && targetSize - inputSplitOffsets[nearestEnd - 1] <= inputSplitOffsets[nearestEnd] - targetSize) {
                nearestEnd--;
            }
            nodeInputSplitOffsets[node + 1] = std::min(std::max(nearestEnd, nodeInputSplitOffsets[node] + 1), maxEnd);
        }

        for (unsigned int node = 0; node < MMseqsNode::nodeCount; node++) {
            std::string planData = SSTR(dbType) + "\n";
            for (size_t i = nodeInputSplitOffsets[node]; i < nodeInputSplitOffsets[node + 1]; i++) {
                planData += SSTR(inputSplits[i].fileIdx) + "\t" + SSTR(inputSplits[i].start) + "\t" + SSTR(inputSplits[i].end) + "\n";
            }
            MMseqsNode::publishRunFile(planPrefix + SSTR(node), planData);
        }
        Debug(Debug::INFO) << "Converting sequences from " << filenames.size() << " input files (size: " << ByteParser::formatBytes(totalSize) << ") on " << MMseqsNode::nodeCount << " nodes\n";
    }

    std::string planFile = planPrefix + SSTR(MMseqsNode::rank);
    std::string planData = MMseqsNode::waitForRunFile(planFile);
    char *planPos = (char *) planData.c_str();
    int dbType = Util::fast_atoi<int>(planPos);
    planPos = Util::skipLine(planPos);
    std::vector<InputSplit> nodeInputSplits;
    size_t inputSize = 0;
    size_t localTmpSize = 0;
    const char *cols[3];
    while (*planPos != '\0') {
        Util::getWordsOfLine(planPos, cols, 3);
        InputSplit inputSplit = {Util::fast_atoi<size_t>(cols[0]), Util::fast_atoi<size_t>(cols[1]), Util::fast_atoi<size_t>(cols[2])};
        nodeInputSplits.push_back(inputSplit);
        size_t splitBytes = inputSplit.end - inputSplit.start;
        const std::string &name = filenames[inputSplit.fileIdx];
        bool isCompressed = Util::endsWith(".gz", name) || Util::endsWith(".bz2", name) || Util::endsWith(".zst", name) || Util::endsWith(".zstd", name);
        inputSize += splitBytes;
        localTmpSize += isCompressed ? splitBytes : splitBytes / 5 * 3;
        planPos = Util::skipLine(planPos);
    }
    FileUtil::remove(planFile.c_str());

    Timer timer;
    std::string exchange = dataFile + "_sent_entries";
    std::string exchangeFileName = exchange + "." + SSTR(MMseqsNode::rank);
    std::string edges = dataFile + "_sent_edges";
    FILE *exchangeFile = S3Client::createFile(exchangeFileName);
    std::vector<SentLengthRow> sentRows;
    size_t exchangeSize = 0;
    size_t emptySequenceCount = 0;
    size_t localThreads = std::max((size_t) 1, std::min((size_t) par.threads, nodeInputSplits.size()));

    std::string dataFileNames[DATA_FILE_TYPE_COUNT];
    FILE *dataFiles[DATA_FILE_TYPE_COUNT];
    for (size_t fileType = 0; fileType < DATA_FILE_TYPE_COUNT; fileType++) {
        dataFileNames[fileType] = dataFile + DATA_FILE_SUFFIXES[fileType] + SSTR(MMseqsNode::rank);
        dataFiles[fileType] = S3Client::createFile(dataFileNames[fileType]);
        FileUtil::writeFirstBlocks(dataFiles[fileType], dataFileNames[fileType], inputSize);
    }

    // other nodes cannot write into objects
    const bool hasLocalTmp = par.localTmp.empty() == false && S3Client::isEnabled() == false;
    std::string reason = hasLocalTmp ? LinfinityUtil::checkLocalTmp(par.localTmp, dataFileNames[SEQUENCE_DATA]) : "no --local-tmp";
    size_t localFreeSize = reason.empty() ? FileUtil::getAvailableSpace(par.localTmp.c_str()) : 0;
    std::string localDevice = reason.empty() ? MMseqsNode::getLocalDevice(par.localTmp) : "none";
    if (reason.empty() && (localFreeSize == SIZE_MAX || localDevice.empty())) {
        reason = "it cannot be read";
        localFreeSize = 0;
        localDevice = "none";
    }
    std::string nodeLocalTmpLines = MMseqsNode::barrier(dataFile + ".local_tmp", SSTR(localTmpSize) + "\t" + SSTR(localFreeSize) + "\t" + localDevice + "\t" + reason + "\n");
    std::string nodeReason;
    std::vector<DeviceLocalTmp> devices;
    char *line = (char *) nodeLocalTmpLines.c_str();
    for (unsigned int node = 0; node < MMseqsNode::nodeCount; node++, line = Util::skipLine(line)) {
        const char *columns[4] = { NULL, NULL, NULL, NULL };
        Util::getFieldsOfLine(line, columns, 4);
        std::string nodeLineReason(columns[3], Util::skipLine(line) - 1 - columns[3]);
        if (nodeReason.empty() && nodeLineReason.empty() == false) {
            nodeReason = "node " + SSTR(node) + ": " + nodeLineReason;
        }
        DeviceLocalTmp device = {std::string(columns[2], columns[3] - 1 - columns[2]), 0, 0};
        size_t i = 0;
        while (i < devices.size() && devices[i].name != device.name) {
            i++;
        }
        if (i == devices.size()) {
            devices.push_back(device);
        }
        devices[i].neededSize += Util::fast_atoi<size_t>(columns[0]);
        devices[i].freeSize = Util::fast_atoi<size_t>(columns[1]);
    }
    for (size_t i = 0; nodeReason.empty() && i < devices.size(); i++) {
        if (devices[i].neededSize > devices[i].freeSize) {
            nodeReason = devices[i].name + " has " + ByteParser::formatBytes(devices[i].freeSize) + " (" + SSTR(devices[i].freeSize) + " bytes) free, the read sequences may need "
                         + ByteParser::formatBytes(devices[i].neededSize) + " (" + SSTR(devices[i].neededSize) + " bytes)";
        }
    }
    std::string sentSequenceFileName = exchangeFileName;
    std::vector<int> sentSequenceFds(1, fileno(exchangeFile));
    bool useLocalTmp = nodeReason.empty();
    if (useLocalTmp) {
        Debug(Debug::INFO) << "Keeping the read sequences in --local-tmp " << par.localTmp << "\n";
        sentSequenceFileName = par.localTmp + "/" + FileUtil::baseName(dataFile) + "_sent_sequences." + SSTR(MMseqsNode::rank);
        sentSequenceFds.resize(localThreads);
        for (size_t i = 0; i < localThreads; i++) {
            sentSequenceFds[i] = FileUtil::createTmpFd(sentSequenceFileName);
        }
    } else if (hasLocalTmp && MMseqsNode::isMaster()) {
        LinfinityUtil::reportUnusableLocalTmp("Cannot write the read sequences to --local-tmp " + par.localTmp + ": " + nodeReason);
    }
    std::vector<size_t> sentSequenceSizes(localThreads, 0);
    size_t readSize = 0;
    size_t usableMemory = static_cast<size_t>(Util::computeMemory(par.splitMemoryLimit) * 0.95);
    size_t entryBufferSize = usableMemory / (2 * localThreads);
    MMseqsNode::PrintedProgress progress;
#pragma omp parallel num_threads(localThreads) reduction(+:emptySequenceCount)
    {
        char *buffer = new(std::nothrow) char[entryBufferSize];
        Util::checkAllocation(buffer, "Can not allocate buffer memory in createdb");
        char *sortedBuffer = new(std::nothrow) char[entryBufferSize];
        Util::checkAllocation(sortedBuffer, "Can not allocate sortedBuffer memory in createdb");
        ZSTD_CCtx *cctx = ZSTD_createCCtx();
        if (cctx == NULL) {
            Debug(Debug::ERROR) << "ZSTD_createCCtx() error\n";
            EXIT(EXIT_FAILURE);
        }
        size_t sentSequenceFileIdx = 0;
#ifdef OPENMP
        sentSequenceFileIdx = useLocalTmp ? omp_get_thread_num() : 0;
#endif
        size_t &writtenSequenceSize = useLocalTmp ? sentSequenceSizes[sentSequenceFileIdx] : exchangeSize;
#pragma omp for schedule(dynamic, 1)
        for (size_t i = 0; i < nodeInputSplits.size(); i++) {
            size_t bufferPos = 0;
            size_t entryCount = 0;
            size_t maxSeqLen = 0;
            uint64_t flush = static_cast<uint64_t>(i) << 32;
            KSeqWrapper *kseq = KSeqFactory(filenames[nodeInputSplits[i].fileIdx].c_str(), nodeInputSplits[i].start, nodeInputSplits[i].end);
            while (kseq->ReadEntry()) {
                const KSeqWrapper::KSeqEntry &e = kseq->entry;
                size_t nameLength = strlen(e.name.s);
                if (nameLength == 0) {
                    Debug(Debug::ERROR) << "Fasta entry in " << filenames[nodeInputSplits[i].fileIdx] << " has an empty name\n";
                    EXIT(EXIT_FAILURE);
                }
                if (e.sequence.l == 0) {
                    emptySequenceCount++;
                    continue;
                }
                size_t entrySize = e.sequence.l + nameLength + 4;
                size_t dataSize = bufferPos + entrySize + (entryCount + 1) * sizeof(uint64_t);
                if (dataSize + getCompressedBlockHeaderSize(entryCount + 1, std::max(maxSeqLen, e.sequence.l), dataSize) > entryBufferSize) {
                    if (entrySize + sizeof(uint64_t) + getCompressedBlockHeaderSize(1, e.sequence.l, entrySize + sizeof(uint64_t)) > entryBufferSize) {
                        Debug(Debug::ERROR) << "Not enough memory for entry " << e.name.s << ". Use fewer --threads or raise --split-memory-limit\n";
                        EXIT(EXIT_FAILURE);
                    }
                    flushBufferToExchange(buffer, bufferPos, sortedBuffer, cctx, flush++, exchangeFile, exchangeFileName,
                                          sentSequenceFds[sentSequenceFileIdx], sentSequenceFileName, sentRows, exchangeSize, writtenSequenceSize, sentSequenceFileIdx);
                    bufferPos = 0;
                    entryCount = 0;
                    maxSeqLen = 0;
                }
                memcpy(buffer + bufferPos, e.sequence.s, e.sequence.l);
                std::replace(buffer + bufferPos, buffer + bufferPos + e.sequence.l, '\0', 'X');
                bufferPos += e.sequence.l;
                buffer[bufferPos++] = '\n';
                buffer[bufferPos++] = '\0';
                memcpy(buffer + bufferPos, e.name.s, nameLength);
                bufferPos += nameLength;
                buffer[bufferPos++] = '\n';
                buffer[bufferPos++] = '\0';
                maxSeqLen = std::max(maxSeqLen, e.sequence.l);
                entryCount++;
            }
            if (bufferPos > 0) {
                flushBufferToExchange(buffer, bufferPos, sortedBuffer, cctx, flush, exchangeFile, exchangeFileName,
                                      sentSequenceFds[sentSequenceFileIdx], sentSequenceFileName, sentRows, exchangeSize, writtenSequenceSize, sentSequenceFileIdx);
            }
            delete kseq;
            size_t splitBytes = nodeInputSplits[i].end - nodeInputSplits[i].start;
            size_t readEnd = __sync_add_and_fetch(&readSize, splitBytes);
            MMseqsNode::printProgress(progress, readEnd - splitBytes, readEnd, inputSize);
        }
        Util::releasePages(buffer, entryBufferSize);
        Util::releasePages(sortedBuffer, entryBufferSize);
        delete[] buffer;
        delete[] sortedBuffer;
        ZSTD_freeCCtx(cctx);
    }

    SORT_SERIAL(sentRows.begin(), sentRows.end(), SentLengthRow::compareByLength);

    std::string nodeLine = SSTR(exchangeSize) + "\t" + SSTR(emptySequenceCount);
    for (size_t i = 0, binEnd; i < sentRows.size(); i = binEnd) {
        size_t sequenceCount = 0;
        size_t headerSize = 0;
        for (binEnd = i; binEnd < sentRows.size() && sentRows[binEnd].length == sentRows[i].length; binEnd++) {
            sequenceCount += sentRows[binEnd].sequenceCount;
            headerSize += sentRows[binEnd].headerSize;
        }
        nodeLine += "\t" + SSTR(sentRows[i].length) + "\t" + SSTR(sequenceCount) + "\t" + SSTR(headerSize) + "\t" + SSTR(binEnd - i);
    }

    // append the row table
    S3Client::write(fileno(exchangeFile), exchangeFileName.c_str(), (const char *) sentRows.data(), sentRows.size() * sizeof(SentLengthRow), exchangeSize);
    S3Client::closeFile(exchangeFile, exchangeFileName);
    if (useLocalTmp == false) {
        std::vector<SentLengthRow>().swap(sentRows);
    }

    MMseqsNode::printPhaseTime("sending sequences", timer);
    std::string nodeLines = MMseqsNode::barrier(exchange + ".index", nodeLine + "\n");
    if (MMseqsNode::nodeCount > 1) {
        MMseqsNode::printPhaseTime("waiting for the other nodes to send sequences", timer);
    }

    // every node computes the same layout
    std::vector<size_t> tableOffsets(MMseqsNode::nodeCount);
    std::vector<std::vector<LengthRangeLayout>> nodeHistograms(MMseqsNode::nodeCount);
    std::vector<LengthRangeLayout> globalHistogram;
    std::vector<std::vector<size_t>> nodeTableOffsets(MMseqsNode::nodeCount, std::vector<size_t>(1, 0));
    size_t totalEmptyCount = 0;
    char *nodeLinesPos = (char *) nodeLines.c_str();
    for (unsigned int node = 0; node < MMseqsNode::nodeCount; node++) {
        tableOffsets[node] = strtoull(nodeLinesPos, &nodeLinesPos, 10);
        totalEmptyCount += strtoull(nodeLinesPos, &nodeLinesPos, 10);
        while (*nodeLinesPos != '\n') {
            LengthRangeLayout range = {0, 0, 0, {}, 0};
            range.length = strtoull(nodeLinesPos, &nodeLinesPos, 10);
            range.sequenceCount = strtoull(nodeLinesPos, &nodeLinesPos, 10);
            range.headerSize = strtoull(nodeLinesPos, &nodeLinesPos, 10);
            nodeHistograms[node].push_back(range);
            nodeTableOffsets[node].push_back(nodeTableOffsets[node].back() + strtoull(nodeLinesPos, &nodeLinesPos, 10));
        }
        nodeLinesPos++;
    }

    if (totalEmptyCount > 0 && MMseqsNode::isMaster()) {
        Debug(Debug::WARNING) << totalEmptyCount << " sequences without residues are skipped\n";
    }

    for (size_t node = 0; node < MMseqsNode::nodeCount; node++) {
        std::vector<LengthRangeLayout> merged(globalHistogram.size() + nodeHistograms[node].size());
        std::merge(globalHistogram.begin(), globalHistogram.end(), nodeHistograms[node].begin(), nodeHistograms[node].end(), merged.begin(), LengthRangeLayout::compareByLength);
        globalHistogram.clear();
        for (size_t i = 0; i < merged.size(); i++) {
            if (globalHistogram.empty() == false && globalHistogram.back().length == merged[i].length) {
                globalHistogram.back().sequenceCount += merged[i].sequenceCount;
                globalHistogram.back().headerSize += merged[i].headerSize;
            } else {
                globalHistogram.push_back(merged[i]);
            }
        }
    }

    if (globalHistogram.empty()) {
        if (MMseqsNode::isMaster()) {
            Debug(Debug::ERROR) << "The input files have no entry: ";
            for (size_t fileIdx = 0; fileIdx < filenames.size(); fileIdx++) {
                Debug(Debug::ERROR) << " - " << filenames[fileIdx] << "\n";
            }
            Debug(Debug::ERROR) << "Please check your input files. Only files in fasta/fastq[.gz|.bz2|.zst] are supported\n";
        }
        EXIT(EXIT_FAILURE);
    }

    size_t dataSize = 0;
    std::vector<size_t> rangeSizes(globalHistogram.size());
    size_t maxFileSize = 0;
    for (size_t i = 0; i < globalHistogram.size(); i++) {
        rangeSizes[i] = globalHistogram[i].sequenceCount * (globalHistogram[i].length + 2 + sizeof(uint64_t)) + globalHistogram[i].headerSize;
        dataSize += rangeSizes[i];
        maxFileSize = std::max(maxFileSize, rangeSizes[i]);
    }
    // keep equal lengths together
    maxFileSize = std::max(maxFileSize, (dataSize + MMseqsNode::nodeCount - 1) / MMseqsNode::nodeCount);
    for (size_t fittingFileSize = dataSize; maxFileSize < fittingFileSize; ) {
        size_t fileSize = maxFileSize + (fittingFileSize - maxFileSize) / 2;
        size_t files = 1;
        size_t fileFill = 0;
        for (size_t i = 0; i < rangeSizes.size(); i++) {
            if (fileFill + rangeSizes[i] > fileSize) {
                files++;
                fileFill = 0;
            }
            fileFill += rangeSizes[i];
        }
        if (files <= MMseqsNode::nodeCount) {
            fittingFileSize = fileSize;
        } else {
            maxFileSize = fileSize + 1;
        }
    }

    std::vector<size_t> dataFileSizes(DATA_FILE_TYPE_COUNT * MMseqsNode::nodeCount, 0);
    std::vector<LengthRangeLayout> nodeLengthRanges;
    std::vector<size_t> fileMaxLengths(MMseqsNode::nodeCount, SIZE_MAX);
    size_t fileIdx = 0;
    size_t fileFill = 0;
    size_t key = 0;
    size_t seqSize = 0;
    size_t headerSize = 0;
    std::string indexData;
    for (size_t i = 0; i < globalHistogram.size(); i++) {
        LengthRangeLayout &range = globalHistogram[i];
        seqSize += range.sequenceCount * (range.length + 2);
        headerSize += range.headerSize;
        if (fileFill + rangeSizes[i] > maxFileSize) {
            fileIdx++;
            fileFill = 0;
        }
        if (fileFill == 0) {
            fileMaxLengths[fileIdx] = range.length;
        }
        fileFill += rangeSizes[i];
        range.fileIdx = fileIdx;
        for (size_t fileType = 0; fileType < DATA_FILE_TYPE_COUNT; fileType++) {
            range.offsets[fileType] = dataFileSizes[fileType * MMseqsNode::nodeCount + fileIdx];
        }
        dataFileSizes[SEQUENCE_DATA * MMseqsNode::nodeCount + fileIdx] += range.sequenceCount * (range.length + 2);
        dataFileSizes[HEADER_DATA * MMseqsNode::nodeCount + fileIdx] += range.headerSize;
        dataFileSizes[HEADER_OFFSETS * MMseqsNode::nodeCount + fileIdx] += range.sequenceCount * sizeof(uint64_t);
        if (MMseqsNode::isMaster()) {
            indexData += SSTR(key) + "\t" + SSTR(range.offsets[SEQUENCE_DATA]) + "\t" + SSTR(range.length + 2) + "\t"
                         + SSTR(range.sequenceCount) + "\t" + SSTR(fileIdx) + "\n";
        }
        key += range.sequenceCount;
        if (fileIdx == MMseqsNode::rank) {
            nodeLengthRanges.push_back(range);
        }
    }

    if (MMseqsNode::isMaster()) {
        std::string fileKeysText;
        size_t fileFirstKey = 0;
        for (size_t i = HEADER_OFFSETS * MMseqsNode::nodeCount; i < dataFileSizes.size(); i++) {
            size_t fileKeyCount = dataFileSizes[i] / sizeof(uint64_t);
            fileKeysText += SSTR(fileFirstKey) + "\t" + SSTR(fileKeyCount) + "\n";
            fileFirstKey += fileKeyCount;
        }
        size_t freeSpace = FileUtil::getAvailableSpace(FileUtil::dirName(dataFile).c_str());
        if (S3Client::isEnabled() == false && freeSpace < dataSize) {
            Debug(Debug::ERROR) << "Not enough free space in " << FileUtil::dirName(dataFile) << " for the sequences of " << dataFile << ": need " << dataSize << " bytes, have " << freeSpace << " bytes\n";
            EXIT(EXIT_FAILURE);
        }
        FileUtil::publishFile(dataFile + ".index", indexData);
        FileUtil::publishFile(dataFile + ".file_keys", fileKeysText);
    }

    // resize early to fail on file size limits
    size_t headerDataSize = dataFileSizes[HEADER_DATA * MMseqsNode::nodeCount + MMseqsNode::rank];
    for (size_t fileType = 0; fileType < DATA_FILE_TYPE_COUNT; fileType++) {
        size_t dataBytes = dataFileSizes[fileType * MMseqsNode::nodeCount + MMseqsNode::rank];
        // compressed headers have no size yet
        size_t truncatedSize = (par.compressHeaders && fileType == HEADER_DATA) ? 0 : dataBytes + ((fileType == HEADER_OFFSETS) ? sizeof(uint64_t) : 0);
        if (S3Client::isUpload(fileno(dataFiles[fileType])) == false && ftruncate(fileno(dataFiles[fileType]), truncatedSize) != 0) {
            int error = errno;
            Debug(Debug::ERROR) << "Cannot resize " << dataFileNames[fileType] << " to " << truncatedSize << " bytes: " << strerror(error) << ". Run on more nodes if the file system limits the file size\n";
            EXIT(EXIT_FAILURE);
        }
        if (fileType == HEADER_OFFSETS) {
            S3Client::write(fileno(dataFiles[fileType]), dataFileNames[fileType].c_str(), (const char *) &headerDataSize, sizeof(uint64_t), dataBytes);
        }
    }

    // one writer per page
    size_t pageSize = Util::getPageSize();
    std::vector<SequenceRange> sentRanges;
    std::vector<SequenceRange> edgeRanges;
    const std::vector<LengthRangeLayout> &sentHistogram = nodeHistograms[MMseqsNode::rank];
    std::vector<size_t> binSentOffsets(useLocalTmp ? sentHistogram.size() : 0, 0);
    size_t sentSequenceSize = 0;
    if (useLocalTmp) {
        std::vector<SequenceRange> nodeRanges;
        for (unsigned int node = 0; node < MMseqsNode::nodeCount; node++) {
            nodeRanges.clear();
            const std::vector<LengthRangeLayout> &histogram = nodeHistograms[node];
            // start with the local split
            size_t firstBin = std::lower_bound(histogram.begin(), histogram.end(), fileMaxLengths[node], compareRangeToLength) - histogram.begin();
            for (size_t j = 0; j < histogram.size(); j++) {
                size_t i = (firstBin + j) % histogram.size();
                const LengthRangeLayout &bin = histogram[i];
                LengthRangeLayout &range = *std::lower_bound(globalHistogram.begin(), globalHistogram.end(), bin.length, compareRangeToLength);
                size_t start = range.offsets[SEQUENCE_DATA];
                range.offsets[SEQUENCE_DATA] += bin.sequenceCount * (bin.length + 2);
                if (node == MMseqsNode::rank) {
                    binSentOffsets[i] = sentSequenceSize;
                    sentSequenceSize += bin.sequenceCount * (bin.length + 2);
                }
                if (nodeRanges.empty() == false && nodeRanges.back().fileIdx == range.fileIdx && nodeRanges.back().end == start) {
                    nodeRanges.back().end = range.offsets[SEQUENCE_DATA];
                } else {
                    SequenceRange seqRange = {node, range.fileIdx, start, range.offsets[SEQUENCE_DATA], 0, 0, 0, (node == MMseqsNode::rank) ? binSentOffsets[i] : 0};
                    nodeRanges.push_back(seqRange);
                }
            }
            size_t nodeEdgeSize = 0;
            for (size_t i = 0; i < nodeRanges.size(); i++) {
                SequenceRange &seqRange = nodeRanges[i];
                seqRange.directStart = seqRange.start;
                seqRange.directEnd = seqRange.end;
                if (seqRange.node != seqRange.fileIdx) {
                    seqRange.directStart = std::min(MathUtil::roundUp(seqRange.start, pageSize), seqRange.end);
                    seqRange.directEnd = std::max(seqRange.end / pageSize * pageSize, seqRange.directStart);
                }
                seqRange.edgeOffset = nodeEdgeSize;
                nodeEdgeSize += (seqRange.directStart - seqRange.start) + (seqRange.end - seqRange.directEnd);
                if (node == MMseqsNode::rank) {
                    sentRanges.push_back(seqRange);
                } else if (seqRange.fileIdx == MMseqsNode::rank) {
                    edgeRanges.push_back(seqRange);
                }
            }
        }
    }

    Debug(Debug::INFO) << "Writing the database" << (par.compressHeaders ? " and compressing the headers" : "") << ": " << key << " sequences with " << globalHistogram.size()
                       << " different lengths to " << MMseqsNode::nodeCount << " files (size of sequences: " << ByteParser::formatBytes(seqSize) << ", headers: "
                       << ByteParser::formatBytes(headerSize) << ")\n";

    // receive the compressed blocks of this node
    {
        std::vector<int> exchangeFds(MMseqsNode::nodeCount, -1);
        std::vector<std::vector<SentLengthRow> > nodeSentRows(MMseqsNode::nodeCount);
        size_t senderCount = nodeLengthRanges.empty() ? 0 : MMseqsNode::nodeCount;
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t node = 0; node < senderCount; node++) {
            const std::vector<LengthRangeLayout> &histogram = nodeHistograms[node];
            size_t firstRow = nodeTableOffsets[node][std::lower_bound(histogram.begin(), histogram.end(), nodeLengthRanges.front().length, compareRangeToLength) - histogram.begin()];
            size_t lastRow = nodeTableOffsets[node][std::lower_bound(histogram.begin(), histogram.end(), nodeLengthRanges.back().length - 1, compareRangeToLength) - histogram.begin()];
            if (firstRow == lastRow) {
                continue;
            }
            std::string file = exchange + "." + SSTR(node);
            nodeSentRows[node].resize(lastRow - firstRow);
            // writable to punch read bytes
            exchangeFds[node] = S3Client::openFile(file, O_RDWR);
            FileUtil::preadAll(exchangeFds[node], file.c_str(), (char *) nodeSentRows[node].data(),
                               nodeSentRows[node].size() * sizeof(SentLengthRow), tableOffsets[node] + firstRow * sizeof(SentLengthRow));
            SORT_SERIAL(nodeSentRows[node].begin(), nodeSentRows[node].end(), SentLengthRow::compareByFlush);
        }

        // one reader per flush and data file type
        std::vector<std::vector<MMseqsNode::ExchangeReader> > readers(DATA_FILE_TYPE_COUNT);
        std::vector<std::vector<std::vector<std::pair<size_t, size_t> > > > readerLengthOffsets(DATA_FILE_TYPE_COUNT);
        std::vector<std::pair<size_t, size_t> > rowHeaderStarts;
        for (size_t node = 0; node < MMseqsNode::nodeCount; node++) {
            const std::vector<SentLengthRow> &rows = nodeSentRows[node];
            for (size_t i = 0; i < rows.size(); i++) {
                LengthRangeLayout &start = *std::lower_bound(nodeLengthRanges.begin(), nodeLengthRanges.end(), rows[i].length, compareRangeToLength);
                bool isFlushStart = i == 0 || rows[i - 1].flush != rows[i].flush;
                for (size_t fileType = useLocalTmp ? HEADER_DATA : SEQUENCE_DATA; fileType < DATA_FILE_TYPE_COUNT; fileType++) {
                    if (isFlushStart) {
                        readers[fileType].push_back(MMseqsNode::ExchangeReader(exchangeFds[node], exchange + "." + SSTR(node), rows[i].starts[fileType], rows[i].ends[fileType]));
                        readerLengthOffsets[fileType].push_back(std::vector<std::pair<size_t, size_t> >());
                    }
                    readers[fileType].back().end = rows[i].ends[fileType];
                    readerLengthOffsets[fileType].back().push_back(std::make_pair(rows[i].length, start.offsets[fileType]));
                }
                rowHeaderStarts.push_back(std::make_pair(start.offsets[HEADER_OFFSETS], start.offsets[HEADER_DATA]));
                start.offsets[SEQUENCE_DATA] += rows[i].sequenceCount * (rows[i].length + 2);
                start.offsets[HEADER_DATA] += rows[i].headerSize;
                start.offsets[HEADER_OFFSETS] += rows[i].sequenceCount * sizeof(uint64_t);
            }
            std::vector<SentLengthRow>().swap(nodeSentRows[node]);
        }

        // read local sequences in node order
        SORT_SERIAL(sentRows.begin(), sentRows.end(), SentLengthRow::compareByFlush);
        for (size_t i = 0; i < sentRows.size(); i++) {
            size_t &sentOffset = binSentOffsets[std::lower_bound(sentHistogram.begin(), sentHistogram.end(), sentRows[i].length, compareRangeToLength) - sentHistogram.begin()];
            // start another reader at wraparound
            if (i == 0 || sentRows[i - 1].flush != sentRows[i].flush || sentOffset < readerLengthOffsets[SEQUENCE_DATA].back().back().second) {
                readers[SEQUENCE_DATA].push_back(MMseqsNode::ExchangeReader(sentSequenceFds[sentRows[i].fileIdx], sentSequenceFileName,
                                                                            sentRows[i].starts[SEQUENCE_DATA], sentRows[i].ends[SEQUENCE_DATA]));
                readerLengthOffsets[SEQUENCE_DATA].push_back(std::vector<std::pair<size_t, size_t> >());
            }
            readers[SEQUENCE_DATA].back().end = sentRows[i].ends[SEQUENCE_DATA];
            readerLengthOffsets[SEQUENCE_DATA].back().push_back(std::make_pair(sentRows[i].length, sentOffset));
            sentOffset += sentRows[i].sequenceCount * (sentRows[i].length + 2);
        }
        size_t receivedRowCount = rowHeaderStarts.size() + sentRows.size();
        std::vector<SentLengthRow>().swap(sentRows);

        SORT_SERIAL(rowHeaderStarts.begin(), rowHeaderStarts.end());

        // half for reader buffers, an eighth for writes
        size_t rowSize = sizeof(SentLengthRow) + (DATA_FILE_TYPE_COUNT + 1) * sizeof(std::pair<size_t, size_t>);
        if (receivedRowCount * rowSize >= usableMemory) {
            Debug(Debug::ERROR) << "Not enough memory to write the database: need more than " << receivedRowCount * rowSize << " bytes, have " << usableMemory << " bytes. Raise --split-memory-limit or use more nodes\n";
            EXIT(EXIT_FAILURE);
        }
        size_t receiveMemory = usableMemory - receivedRowCount * rowSize;
        size_t readerBufferSize = receiveMemory / 2;
        size_t writeBufferSize = receiveMemory / 8;
        size_t frameSize = 1024 * 1024;
        if (par.compressHeaders && writeBufferSize < std::min(frameSize, headerDataSize)) {
            Debug(Debug::ERROR) << "Cannot fit a compressed header block of " << std::min(frameSize, headerDataSize) << " bytes into " << writeBufferSize << " bytes. Raise --split-memory-limit\n";
            EXIT(EXIT_FAILURE);
        }
        size_t threadWriteSize = std::max((size_t) 1, writeBufferSize / par.threads);
        BatchWriter batchWriter(writeBufferSize, par.threads, fileno(dataFiles[SEQUENCE_DATA]));

        char *writeBuffer = new(std::nothrow) char[writeBufferSize + MAX_COMPRESSED_BLOCK_SIZE];
        Util::checkAllocation(writeBuffer, "Can not allocate write buffer memory in createdb");

        size_t maxCompressedSize = ZSTD_compressBound(frameSize);
        char *compressedFrames = NULL;
        std::vector<uint32_t> seekTable;
        size_t compressedBytes = 0;
        if (par.compressHeaders) {
            compressedFrames = new(std::nothrow) char[((writeBufferSize + MAX_COMPRESSED_BLOCK_SIZE) / frameSize + 1) * maxCompressedSize];
            Util::checkAllocation(compressedFrames, "Can not allocate frame memory in createdb");
        }

        std::string edgeFileName = edges + "." + SSTR(MMseqsNode::rank);
        FILE *edgeFile = useLocalTmp ? FileUtil::openAndDelete(edgeFileName.c_str(), "w") : NULL;
        std::vector<int> sequenceFds(MMseqsNode::nodeCount, -1);
        std::vector<std::string> sequenceFileNames(MMseqsNode::nodeCount);
        for (size_t i = 0; i < sentRanges.size(); i++) {
            size_t fileIdx = sentRanges[i].fileIdx;
            if (sequenceFds[fileIdx] == -1) {
                sequenceFileNames[fileIdx] = dataFile + "." + SSTR(fileIdx);
                sequenceFds[fileIdx] = (fileIdx == MMseqsNode::rank) ? fileno(dataFiles[SEQUENCE_DATA]) : FileUtil::openSharedFd(sequenceFileNames[fileIdx], O_WRONLY);
            }
        }

        std::vector<std::pair<size_t, size_t> > compressedBlocks;
        std::vector<std::pair<size_t, size_t> > writes;
        size_t writeTotal = 0;
        for (size_t fileType = 0; fileType < DATA_FILE_TYPE_COUNT; fileType++) {
            writeTotal += (useLocalTmp && fileType == SEQUENCE_DATA) ? sentSequenceSize : dataFileSizes[fileType * MMseqsNode::nodeCount + MMseqsNode::rank];
        }
        MMseqsNode::PrintedProgress writeProgress;
        for (size_t fileType = 0; fileType < DATA_FILE_TYPE_COUNT; fileType++) {
            bool isCompressedHeader = par.compressHeaders && fileType == HEADER_DATA;
            for (size_t writeBufferBegin = 0; writeBufferBegin != SIZE_MAX; ) {
                compressedBlocks.clear();
                size_t nextOffset = MMseqsNode::readExchangeCompressedBlocks(readers[fileType], readerLengthOffsets[fileType], readerBufferSize, MAX_COMPRESSED_BLOCK_SIZE,
                                                                             writeBufferBegin, writeBufferBegin + writeBufferSize, writeBuffer, isCompressedHeader ? NULL : &compressedBlocks);
                if (fileType == HEADER_OFFSETS) {
#pragma omp parallel for schedule(dynamic, 1)
                    for (size_t i = 0; i < compressedBlocks.size(); i++) {
                        std::pair<size_t, size_t> blockStart = std::make_pair(compressedBlocks[i].first, SIZE_MAX);
                        uint64_t headerStart = (std::upper_bound(rowHeaderStarts.begin(), rowHeaderStarts.end(), blockStart) - 1)->second;
                        uint64_t *headerOffsets = (uint64_t *) (writeBuffer + (compressedBlocks[i].first - writeBufferBegin));
                        for (size_t j = 0; j < compressedBlocks[i].second / sizeof(uint64_t); j++) {
                            headerOffsets[j] += headerStart;
                        }
                    }
                }
                writes.clear();
                if (isCompressedHeader) {
                    size_t writeBufferEnd = std::min(nextOffset, headerDataSize);
                    // carry the last partial frame
                    size_t frameEnd = (writeBufferEnd == headerDataSize) ? writeBufferEnd : writeBufferEnd - writeBufferEnd % frameSize;
                    size_t frameCount = (frameEnd - writeBufferBegin + frameSize - 1) / frameSize;
                    size_t framesPerBatch = std::max((size_t) 1, (frameCount + par.threads - 1) / par.threads);
                    size_t batchCount = (frameCount + framesPerBatch - 1) / framesPerBatch;
                    size_t firstFrame = seekTable.size() / 2;
                    seekTable.resize(seekTable.size() + 2 * frameCount);
                    std::vector<size_t> frameBatchOffsets(batchCount + 1, 0);
#pragma omp parallel
                    {
                        ZSTD_CCtx *cctx = ZSTD_createCCtx();
                        if (cctx == NULL) {
                            Debug(Debug::ERROR) << "ZSTD_createCCtx() error\n";
                            EXIT(EXIT_FAILURE);
                        }
#pragma omp for schedule(dynamic, 1)
                        for (size_t task = 0; task < batchCount; task++) {
                            for (size_t frame = task * framesPerBatch; frame < std::min(frameCount, (task + 1) * framesPerBatch); frame++) {
                                size_t size = std::min(frameSize, frameEnd - writeBufferBegin - frame * frameSize);
                                char *compressedFrame = compressedFrames + task * framesPerBatch * maxCompressedSize + frameBatchOffsets[task + 1];
                                size_t compressedSize = ZSTD_compressCCtx(cctx, compressedFrame, maxCompressedSize, writeBuffer + frame * frameSize, size, 3);
                                if (ZSTD_isError(compressedSize)) {
                                    Debug(Debug::ERROR) << "Cannot compress headers: " << ZSTD_getErrorName(compressedSize) << "\n";
                                    EXIT(EXIT_FAILURE);
                                }
                                seekTable[2 * (firstFrame + frame)] = compressedSize;
                                seekTable[2 * (firstFrame + frame) + 1] = size;
                                frameBatchOffsets[task + 1] += compressedSize;
                            }
                        }
                        ZSTD_freeCCtx(cctx);
                    }
                    std::partial_sum(frameBatchOffsets.begin(), frameBatchOffsets.end(), frameBatchOffsets.begin());
#pragma omp parallel for schedule(dynamic, 1)
                    for (size_t task = 0; task < batchCount; task++) {
                        batchWriter.write(fileno(dataFiles[HEADER_DATA]), dataFileNames[HEADER_DATA].c_str(), compressedFrames + task * framesPerBatch * maxCompressedSize,
                                          frameBatchOffsets[task + 1] - frameBatchOffsets[task], compressedBytes + frameBatchOffsets[task]);
                    }
                    compressedBytes += frameBatchOffsets.back();
                    writeTotal += frameBatchOffsets.back();
                    writeTotal -= frameEnd - writeBufferBegin;
                    memmove(writeBuffer, writeBuffer + (frameEnd - writeBufferBegin), writeBufferEnd - frameEnd);
                    writeBufferBegin = (frameEnd == headerDataSize) ? SIZE_MAX : frameEnd;
                } else {
                    SORT_PARALLEL(compressedBlocks.begin(), compressedBlocks.end());
                    for (size_t i = 0; i < compressedBlocks.size(); i++) {
                        if (writes.empty() == false && writes.back().first + writes.back().second == compressedBlocks[i].first
                            && writes.back().second + compressedBlocks[i].second <= threadWriteSize) {
                            writes.back().second += compressedBlocks[i].second;
                        } else {
                            writes.push_back(compressedBlocks[i]);
                        }
                    }
#pragma omp parallel for schedule(dynamic, 1)
                    for (size_t i = 0; i < writes.size(); i++) {
                        const char *data = writeBuffer + (writes[i].first - writeBufferBegin);
                        if (useLocalTmp == false || fileType != SEQUENCE_DATA) {
                            batchWriter.write(fileno(dataFiles[fileType]), dataFileNames[fileType].c_str(), data, writes[i].second, writes[i].first);
                            continue;
                        }
                        // partial pages go to the edge file
                        for (size_t pos = writes[i].first, end = pos + writes[i].second; pos < end; ) {
                            const SequenceRange &seqRange = *(std::upper_bound(sentRanges.begin(), sentRanges.end(), pos, compareOffsetToSequenceRange) - 1);
                            size_t from = seqRange.start + (pos - seqRange.sentOffset);
                            size_t to = std::min(seqRange.end, seqRange.start + (end - seqRange.sentOffset));
                            const char *fromData = data + (pos - writes[i].first);
                            size_t headEnd = std::min(to, seqRange.directStart);
                            size_t directStart = std::max(from, seqRange.directStart);
                            size_t directEnd = std::min(to, seqRange.directEnd);
                            size_t tailStart = std::max(from, seqRange.directEnd);
                            if (from < headEnd) {
                                batchWriter.write(fileno(edgeFile), edgeFileName.c_str(), fromData, headEnd - from, seqRange.edgeOffset + (from - seqRange.start));
                            }
                            if (directStart < directEnd) {
                                batchWriter.write(sequenceFds[seqRange.fileIdx], sequenceFileNames[seqRange.fileIdx].c_str(), fromData + (directStart - from), directEnd - directStart, directStart);
                            }
                            if (tailStart < to) {
                                batchWriter.write(fileno(edgeFile), edgeFileName.c_str(), fromData + (tailStart - from), to - tailStart, seqRange.edgeOffset + (seqRange.directStart - seqRange.start) + (tailStart - seqRange.directEnd));
                            }
                            pos += to - from;
                        }
                    }
                    writeBufferBegin = nextOffset;
                }
                MMseqsNode::printProgress(writeProgress, 0, batchWriter.getWrittenSize(), writeTotal);
            }
        }

        batchWriter.waitForWrites();
        MMseqsNode::printProgress(writeProgress, 0, 1, 1);
        Util::releasePages(writeBuffer, writeBufferSize + MAX_COMPRESSED_BLOCK_SIZE);
        delete[] writeBuffer;
        MMseqsNode::closeExchangeFiles(exchangeFds, exchange);

        if (useLocalTmp) {
            FileUtil::closeSharedFile(edgeFile, edgeFileName);
            MMseqsNode::closeExchangeFiles(sentSequenceFds, sentSequenceFileName);
            MMseqsNode::barrier(edges + ".index");
            for (unsigned int fileIdx = 0; fileIdx < MMseqsNode::nodeCount; fileIdx++) {
                if (sequenceFds[fileIdx] != -1 && fileIdx != MMseqsNode::rank) {
                    FileUtil::closeSharedFd(sequenceFds[fileIdx], sequenceFileNames[fileIdx]);
                }
            }
            FileUtil::remove(exchangeFileName.c_str());

            // write the partial pages of other nodes
            size_t chunkSize = std::max(2 * pageSize, threadWriteSize);
            std::vector<size_t> chunkOffsets(1, 0);
            std::vector<int> edgeFds(MMseqsNode::nodeCount, -1);
            for (size_t i = 0; i < edgeRanges.size(); i++) {
                const SequenceRange &first = edgeRanges[chunkOffsets.back()];
                if (i + 1 == edgeRanges.size() || edgeRanges[i + 1].node != first.node || edgeRanges[i + 1].edgeOffset - first.edgeOffset >= chunkSize) {
                    chunkOffsets.push_back(i + 1);
                }
                if (edgeFds[edgeRanges[i].node] < 0) {
                    edgeFds[edgeRanges[i].node] = FileUtil::openSharedFd(edges + "." + SSTR(edgeRanges[i].node), O_RDONLY);
                }
            }
            size_t chunkCount = chunkOffsets.size() - 1;
#pragma omp parallel
            {
                std::vector<char> edgeBuffer;
#pragma omp for schedule(dynamic, 1)
                for (size_t chunk = 0; chunk < chunkCount; chunk++) {
                    const SequenceRange &first = edgeRanges[chunkOffsets[chunk]];
                    const SequenceRange &last = edgeRanges[chunkOffsets[chunk + 1] - 1];
                    size_t size = last.edgeOffset + (last.directStart - last.start) + (last.end - last.directEnd) - first.edgeOffset;
                    edgeBuffer.resize(size);
                    FileUtil::preadAll(edgeFds[first.node], (edges + "." + SSTR(first.node)).c_str(), edgeBuffer.data(), size, first.edgeOffset);
                    for (size_t i = chunkOffsets[chunk]; i < chunkOffsets[chunk + 1]; i++) {
                        const SequenceRange &seqRange = edgeRanges[i];
                        const char *data = edgeBuffer.data() + (seqRange.edgeOffset - first.edgeOffset);
                        FileUtil::pwriteAll(fileno(dataFiles[SEQUENCE_DATA]), dataFileNames[SEQUENCE_DATA].c_str(), data, seqRange.directStart - seqRange.start, seqRange.start);
                        FileUtil::pwriteAll(fileno(dataFiles[SEQUENCE_DATA]), dataFileNames[SEQUENCE_DATA].c_str(), data + (seqRange.directStart - seqRange.start), seqRange.end - seqRange.directEnd, seqRange.directEnd);
                    }
                }
            }
            MMseqsNode::closeExchangeFiles(edgeFds, edges);
        }

        if (par.compressHeaders) {
            delete[] compressedFrames;
            uint32_t skippableHeader[2] = {ZSTD_MAGIC_SKIPPABLE_START | 0xE, static_cast<uint32_t>(seekTable.size() * sizeof(uint32_t) + ZSTD_seekTableFooterSize)};
            uint32_t footerFrames = seekTable.size() / 2;
            uint32_t footerMagic = ZSTD_SEEKABLE_MAGICNUMBER;
            std::string table((const char *) skippableHeader, sizeof(skippableHeader));
            table.append((const char *) seekTable.data(), seekTable.size() * sizeof(uint32_t));
            table.append((const char *) &footerFrames, sizeof(uint32_t));
            table.push_back('\0');
            table.append((const char *) &footerMagic, sizeof(uint32_t));
            S3Client::write(fileno(dataFiles[HEADER_DATA]), dataFileNames[HEADER_DATA].c_str(), table.data(), table.size(), compressedBytes);
        }
    }

#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < DATA_FILE_TYPE_COUNT; i++) {
        S3Client::closeFile(dataFiles[i], dataFileNames[i]);
    }

    MMseqsNode::printPhaseTime("writing the database", timer);
    std::vector<std::string> exchanges = {exchange};
    if (useLocalTmp) {
        exchanges.push_back(edges);
    }
    MMseqsNode::removeExchanges(dataFile, exchanges);

    if (MMseqsNode::isMaster()) {
        FileUtil::remove((dataFile + ".local_tmp").c_str());
        std::string sourceData;
        for (size_t i = 0; i < filenames.size(); i++) {
            sourceData += SSTR(i) + "\t" + FileUtil::baseName(filenames[i]) + "\n";
        }
        FileUtil::publishFile(dataFile + ".source", sourceData);
        DBWriter::writeDbtypeFile((dataFile + "_h").c_str(), DBReader<DBKeyType>::setExtendedDbtype(Parameters::DBTYPE_GENERIC_DB, Parameters::DBTYPE_EXTENDED_LINFINITY), par.compressHeaders);
        dbType = DBReader<DBKeyType>::setExtendedDbtype(dbType, Parameters::DBTYPE_EXTENDED_LINFINITY);
        DBWriter::writeDbtypeFile(dataFile.c_str(), dbType, false);
        Debug(Debug::INFO) << "Database type: " << Parameters::getDbTypeName(dbType) << "\n";
    }

    return EXIT_SUCCESS;
}

int createdb(int argc, const char **argv, const Command& command) {
    MMseqsNode::init();
    Parameters &par = Parameters::getInstance();
    par.parseParameters(argc, argv, command, false, Parameters::PARSE_VARIADIC, 0);
    if(par.gpu){
        par.createdbMode = Parameters::SEQUENCE_SPLIT_MODE_GPU;
        par.maskMode = 1;
    }else{
        par.maskMode = 0;
    }
    par.printParameters(command.cmd, argc, argv, *command.params);

    std::vector<std::string> filenames(par.filenames);
    std::string dataFile = filenames.back();
    filenames.pop_back();

    if (Util::endsWith(".tsv", filenames[0])) {
	    if (filenames.size() > 1) {
		    Debug(Debug::ERROR) << "Only one tsv file can be given\n";
		    EXIT(EXIT_FAILURE);
	    }
	    std::string tsv = filenames.back();
	    filenames.pop_back();

	    FILE* file = FileUtil::openFileOrDie(tsv.c_str(), "r", true);
	    char* line = NULL;
	    size_t len = 0;
	    ssize_t read;
	    while ((read = getline(&line, &len, file)) != -1) {
		    if (line[read - 1] == '\n') {
			    line[read - 1] = '\0';
			    read--;
		    }
		    filenames.push_back(line);
	    }
	    free(line);
	    fclose(file);
    }

    // consistent order
    SORT_SERIAL(filenames.begin(), filenames.end(), [](const std::string &a, const std::string &b) {
        return FileUtil::baseName(a) < FileUtil::baseName(b);
    });
    
    if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH) {
        return createdbLinfinity(par, filenames, dataFile);
    }

    for (size_t i = 0; i < filenames.size(); i++) {
        if (FileUtil::directoryExists(filenames[i].c_str()) == true) {
            Debug(Debug::ERROR) << "File " << filenames[i] << " is a directory\n";
            EXIT(EXIT_FAILURE);
        }
    }

    bool dbInput = false;
    if (FileUtil::fileExists(par.db1dbtype.c_str()) == true) {
        if (filenames.size() > 1) {
            Debug(Debug::ERROR) << "Only one database can be used with database input\n";
            EXIT(EXIT_FAILURE);
        }
        dbInput = true;
        if (par.createdbMode != Parameters::SEQUENCE_SPLIT_MODE_LENGTH_DESCENDING) {
            par.createdbMode = Parameters::SEQUENCE_SPLIT_MODE_HARD;
        }
    }

    int dbType = -1;
    BaseMatrix * subMat = NULL;
    if (par.dbType == 2) {
        dbType = Parameters::DBTYPE_NUCLEOTIDES;
        if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_GPU) {
            subMat = new NucleotideMatrix(par.scoringMatrixFile.values.nucleotide().c_str(), 2.0, -0.0f);
        }
    } else if(par.dbType == 1) {
        dbType = Parameters::DBTYPE_AMINO_ACIDS;
        if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_GPU) {
            subMat = new SubstitutionMatrix(par.scoringMatrixFile.values.aminoacid().c_str(), 2.0, -0.0f);
        }
    }

    std::string indexFile = dataFile + ".index";
    if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_SOFT && par.shuffleDatabase) {
        Debug(Debug::WARNING) << "Shuffle database cannot be combined with --createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_SOFT << "\n";
        Debug(Debug::WARNING) << "We recompute with --shuffle 0\n";
        par.shuffleDatabase = false;
    }

    if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_LENGTH_DESCENDING && par.shuffleDatabase) {
        if (par.PARAM_SHUFFLE.wasSet) {
            Debug(Debug::WARNING) << "Shuffle database cannot be combined with --createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_LENGTH_DESCENDING << "\n";
            Debug(Debug::WARNING) << "We recompute with --shuffle 0\n";
        }
        par.shuffleDatabase = false;
    }

    if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_GPU && par.shuffleDatabase == false) {
        Debug(Debug::WARNING) << "Shuffle database cannot be turned off for --createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_GPU << "\n";
        Debug(Debug::WARNING) << "We recompute with --shuffle 1\n";
        par.shuffleDatabase = true;
    }

    if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_SOFT && par.filenames[0] == "stdin") {
        Debug(Debug::WARNING) << "Stdin input cannot be combined with --createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_SOFT << "\n";
        Debug(Debug::WARNING) << "We recompute with --createdb-mode 1\n";
        par.createdbMode = Parameters::SEQUENCE_SPLIT_MODE_HARD;
    }

    if ((par.maskMode == 1 || par.maskNrepeats > 0) && par.createdbMode != Parameters::SEQUENCE_SPLIT_MODE_GPU) {
        Debug(Debug::WARNING) << "Masking can only be used with --createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_GPU << "\n";
        Debug(Debug::WARNING) << "We recompute with --mask 0 or --mask-n-repeat 0\n";
        par.maskMode = false;
        par.maskNrepeats = 0;
    }

    const unsigned int shuffleSplits = par.shuffleDatabase ? 32 : 1;
    if ((par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_SOFT || par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_GPU
         || par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_LENGTH_DESCENDING) && par.compressed) {
        Debug(Debug::WARNING) << "Compressed database cannot be combined with --createdb-mode " << par.createdbMode << "\n";
        Debug(Debug::WARNING) << "We recompute with --compressed 0\n";
        par.compressed = 0;
    }

    if (par.PARAM_COMPRESS_HEADERS.wasSet && par.compressHeaders) {
        Debug(Debug::WARNING) << "Header compression can only be used with --createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH << "\n";
        Debug(Debug::WARNING) << "We recompute with --compress-headers 0\n";
    }

    std::string hdrDataFile = dataFile + "_h";
    std::string hdrIndexFile = dataFile + "_h.index";

    DBKeyType entries_num = 0;
    const char newline = '\n';

    size_t sampleCount = 0;
    const size_t testForNucSequence = 100;
    size_t isNuclCnt = 0;
    Debug::Progress progress;
    std::vector<unsigned int>* sourceLookup = new std::vector<unsigned int>[shuffleSplits]();
    for (size_t i = 0; i < shuffleSplits; ++i) {
        sourceLookup[i].reserve(16384);
    }
    Debug(Debug::INFO) << "Converting sequences\n";

    std::string sourceFile = dataFile + ".source";

    redoComputation:
    FILE *source = fopen(sourceFile.c_str(), "w");
    if (source == NULL) {
        Debug(Debug::ERROR) << "Cannot open " << sourceFile << " for writing\n";
        EXIT(EXIT_FAILURE);
    }
    DBWriter hdrWriter(hdrDataFile.c_str(), hdrIndexFile.c_str(), shuffleSplits, par.compressed, Parameters::DBTYPE_GENERIC_DB);
    hdrWriter.open();
    DBWriter seqWriter(dataFile.c_str(), indexFile.c_str(), shuffleSplits, par.compressed, (dbType == -1) ? Parameters::DBTYPE_OMIT_FILE : dbType );
    seqWriter.open();
    size_t headerFileOffset = 0;
    size_t seqFileOffset = 0;

    size_t fileCount = filenames.size();
    DBReader<DBKeyType>* reader = NULL;
    if (dbInput == true) {
        reader = new DBReader<DBKeyType>(par.db1.c_str(), par.db1Index.c_str(), 1, DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_LOOKUP);
        reader->open(DBReader<DBKeyType>::LINEAR_ACCCESS);
        fileCount = reader->getSize();
    }

    // setup Sequence object pointer
    Sequence ** seqs = new Sequence * [par.threads];
    Masker ** masker = new Masker * [par.threads];
    masker[0] = NULL;
    const size_t BATCH_SIZE = par.threads * 10000;
    std::vector<std::pair<std::vector<char>, std::string>> batchEntries;
    if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_GPU) {
        batchEntries.resize(BATCH_SIZE);
    }
    size_t batchPos = 0;
    for (size_t fileIdx = 0; fileIdx < fileCount; fileIdx++) {
        size_t numEntriesInCurrFile = 0;
        std::string header;
        header.reserve(1024);

        std::string sourceName;
        if (dbInput == true) {
            DBKeyType dbKey = reader->getDbKey(fileIdx);
            size_t lookupId = reader->getLookupIdByKey(dbKey);
            sourceName = reader->getLookupEntryName(lookupId);
        } else {
            sourceName = FileUtil::baseName(filenames[fileIdx]);
        }
        char buffer[4096];
        size_t len = snprintf(buffer, sizeof(buffer), "%zu\t%s\n", fileIdx, sourceName.c_str());
        size_t written = fwrite(buffer, sizeof(char), len, source);
        if (written != len) {
            Debug(Debug::ERROR) << "Cannot write to source file " << sourceFile << "\n";
            EXIT(EXIT_FAILURE);
        }

        KSeqWrapper* kseq = NULL;
        if (dbInput == true) {
            kseq = new KSeqBuffer(reader->getData(fileIdx, 0), reader->getEntryLen(fileIdx) - 1);
        } else {
            kseq = KSeqFactory(filenames[fileIdx].c_str());
        }

        bool resetNotFile = par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_SOFT && kseq->type != KSeqWrapper::KSEQ_FILE;
        if (resetNotFile) {
            Debug(Debug::WARNING) << "Only uncompressed fasta files can be used with --createdb-mode 0\n";
            Debug(Debug::WARNING) << "We recompute with --createdb-mode 1\n";
        }

        bool resetIncorrectNewline = false;
        if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_SOFT && kseq->type == KSeqWrapper::KSEQ_FILE) {
            // get last byte from filenames[fileIdx].c_str()
            FILE* fp = fopen(filenames[fileIdx].c_str(), "rb");
            if (fp == NULL) {
                Debug(Debug::ERROR) << "Cannot open file " << filenames[fileIdx] << "\n";
                EXIT(EXIT_FAILURE);
            }
            int res = fseek(fp, -1, SEEK_END);
            if (res != 0) {
                Debug(Debug::ERROR) << "Cannot seek at the end of file " << filenames[fileIdx] << "\n";
                EXIT(EXIT_FAILURE);
            }
            int lastChar = fgetc(fp);
            if (lastChar == EOF) {
                Debug(Debug::ERROR) << "Error reading from " << filenames[fileIdx] << "\n";
                EXIT(EXIT_FAILURE);
            }
            if (fclose(fp) != 0) {
                Debug(Debug::ERROR) << "Error closing " << filenames[fileIdx] << "\n";
                EXIT(EXIT_FAILURE);
            }
            if (lastChar != '\n') {
                Debug(Debug::WARNING) << "Last byte is not a newline. We recompute with --createdb-mode 1\n";
                resetIncorrectNewline = true;
            }
        }
        if (resetNotFile || resetIncorrectNewline) {
            par.createdbMode = Parameters::SEQUENCE_SPLIT_MODE_HARD;
            progress.reset(SIZE_MAX);
            hdrWriter.close();
            seqWriter.close();
            delete kseq;
            if (fclose(source) != 0) {
                Debug(Debug::ERROR) << "Cannot close file " << sourceFile << "\n";
                EXIT(EXIT_FAILURE);
            }
            for (size_t i = 0; i < shuffleSplits; ++i) {
                sourceLookup[i].clear();
            }
            goto redoComputation;
        }
        while (kseq->ReadEntry()) {
            progress.updateProgress();
            const KSeqWrapper::KSeqEntry &e = kseq->entry;
            if (e.name.l == 0) {
                Debug(Debug::ERROR) << "Fasta entry " << numEntriesInCurrFile << " is invalid\n";
                EXIT(EXIT_FAILURE);
            }

            DBKeyType id = static_cast<DBKeyType>(par.identifierOffset) + entries_num;
            if (dbType == -1) {
                // check for the first 10 sequences if they are nucleotide sequences
                if (sampleCount < 10 || (sampleCount % 100) == 0) {
                    if (sampleCount < testForNucSequence) {
                        isNuclCnt += isNucleotideSequence(e.sequence.s, e.sequence.l);
                    }
                    sampleCount++;
                }
            }

            if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_SOFT) {
                if (e.newlineCount != 1) {
                    if (e.newlineCount == 0) {
                        Debug(Debug::WARNING) << "Fasta entry " << numEntriesInCurrFile << " has no newline character\n";
                    } else if (e.newlineCount > 1) {
                        Debug(Debug::WARNING) << "Multiline fasta can not be combined with --createdb-mode 1\n";
                    }
                    Debug(Debug::WARNING) << "We recompute with --createdb-mode 0\n";
                    par.createdbMode = Parameters::SEQUENCE_SPLIT_MODE_HARD;
                    progress.reset(SIZE_MAX);
                    hdrWriter.close();
                    seqWriter.close();
                    delete kseq;
                    if (fclose(source) != 0) {
                        Debug(Debug::ERROR) << "Cannot close file " << sourceFile << "\n";
                        EXIT(EXIT_FAILURE);
                    }
                    for (size_t i = 0; i < shuffleSplits; ++i) {
                        sourceLookup[i].clear();
                    }
                    goto redoComputation;
                }
            }

            header.append(e.name.s, e.name.l);
            if (e.comment.l > 0) {
                header.append(" ", 1);
                header.append(e.comment.s, e.comment.l);
            }

            std::string headerId = Util::parseFastaHeader(header.c_str());
            if (headerId.empty()) {
                // An identifier is necessary for these two cases, so we should just give up
                Debug(Debug::WARNING) << "Cannot extract identifier from entry " << numEntriesInCurrFile << "\n";
            }
            header.push_back('\n');

            // Finally write down the entry
            unsigned int splitIdx = id % shuffleSplits;
            sourceLookup[splitIdx].emplace_back(fileIdx);
            if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_SOFT) {
                // +2 to emulate the \n\0
                hdrWriter.writeIndexEntry(id, headerFileOffset + e.headerOffset, (e.sequenceOffset-e.headerOffset)+1, 0);
                seqWriter.writeIndexEntry(id, seqFileOffset + e.sequenceOffset, e.sequence.l+2, 0);
            } else if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_HARD || par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_LENGTH_DESCENDING) {
                hdrWriter.writeData(header.c_str(), header.length(), id, splitIdx);
                seqWriter.writeStart(splitIdx);
                seqWriter.writeAdd(e.sequence.s, e.sequence.l, splitIdx);
                seqWriter.writeAdd(&newline, 1, splitIdx);
                seqWriter.writeEnd(id, splitIdx, true);
            } else {
                // Add to batch, allocated sequence and masker and genrate submat on the fly
                batchEntries[batchPos].first.clear();
                //batchEntries[batchPos].first.reserve(e.sequence.l);
                for(size_t j = 0; j < e.sequence.l; j++){
                    batchEntries[batchPos].first.push_back(e.sequence.s[j]);
                }
//                batchEntries[batchPos].first.push_back('\n');
                //std::copy_n(e.sequence.s, e.sequence.l, batchEntries[batchPos].first.begin());
                batchEntries[batchPos].second.clear();
                batchEntries[batchPos].second.append(header.begin(), header.end());
                batchPos++;
                if(batchPos == BATCH_SIZE){
                    if(subMat == NULL){
                        if (isNuclCnt == sampleCount) {
                            subMat = new NucleotideMatrix(par.scoringMatrixFile.values.nucleotide().c_str(), 2.0, -0.0f);
                            dbType = Parameters::DBTYPE_NUCLEOTIDES;
                        } else{
                            subMat = new SubstitutionMatrix(par.scoringMatrixFile.values.aminoacid().c_str(), 2.0, -0.0f);
                            dbType = Parameters::DBTYPE_AMINO_ACIDS;
                        }
                    }
                    processSeqBatch(par, seqWriter, hdrWriter, subMat, dbType, masker, seqs,
                                    id - (batchPos - 1), batchEntries, batchPos, shuffleSplits);
                    batchPos = 0;
                }
            }

            entries_num++;
            numEntriesInCurrFile++;
            header.clear();
        }

        if(par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_GPU && batchPos > 0){
            if(subMat == NULL){
                if (isNuclCnt == sampleCount) {
                    subMat = new NucleotideMatrix(par.scoringMatrixFile.values.nucleotide().c_str(), 2.0, -0.0f);
                    dbType = Parameters::DBTYPE_NUCLEOTIDES;
                } else {
                    subMat = new SubstitutionMatrix(par.scoringMatrixFile.values.aminoacid().c_str(), 2.0, -0.0f);
                    dbType = Parameters::DBTYPE_AMINO_ACIDS;
                }
            }
            processSeqBatch(par, seqWriter, hdrWriter, subMat, dbType, masker, seqs,
                            (par.identifierOffset + entries_num) - (batchPos - 1), batchEntries, batchPos, shuffleSplits);
        }

        if (numEntriesInCurrFile == 0) {
            Debug(Debug::WARNING) << "File " << sourceName << " is empty or invalid and was ignored\n";
        }

        delete kseq;
        if (filenames.size() > 1 && par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_SOFT) {
            size_t fileSize = FileUtil::getFileSize(filenames[fileIdx].c_str());
            headerFileOffset += fileSize;
            seqFileOffset += fileSize;
        }
    }
    Debug(Debug::INFO) << "\n";
    if (fclose(source) != 0) {
        Debug(Debug::ERROR) << "Cannot close file " << sourceFile << "\n";
        EXIT(EXIT_FAILURE);
    }

    // sort
    bool gpuCompatibleDB = false;
    Timer timer;
    if(par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_GPU){
        gpuCompatibleDB = true;
        hdrWriter.closeFiles();
        seqWriter.closeFiles();
        for(unsigned int i = 0; i < shuffleSplits; i++){
            sortWithIndex(seqWriter.getDataFileNames()[i], seqWriter.getIndexFileNames()[i],
                          hdrWriter.getDataFileNames()[i], hdrWriter.getIndexFileNames()[i]);
        }
        Debug(Debug::INFO) << "Sort single files in " << timer.lap() << "\n";
        std::string lookupFile = dataFile + ".lookup";

        timer.reset();
        mergeSequentialByJointIndex(seqWriter.getDataFileNames(), seqWriter.getIndexFileNames(),
                                    hdrWriter.getDataFileNames(), hdrWriter.getIndexFileNames(),
                                    seqWriter.getDataFileName(), seqWriter.getIndexFileName(),
                                    hdrWriter.getDataFileName(), hdrWriter.getIndexFileName(),
                                    lookupFile.c_str(), sourceLookup, entries_num, shuffleSplits);
        Debug(Debug::INFO) << "Merge all files " << timer.lap() << "\n";
        hdrWriter.clearMemory();
        seqWriter.clearMemory();
        //TODO we cannot have compressed seq. dbs anymore if wanted ot have GPU compatible dbs
    } else {
        hdrWriter.close(true, false);
        seqWriter.close(true, false);
        if (par.shuffleDatabase == true) {
            DBWriter::createRenumberedDB(dataFile, indexFile, "", "", DBReader<DBKeyType>::LINEAR_ACCCESS);
            DBWriter::createRenumberedDB(hdrDataFile, hdrIndexFile, "", "", DBReader<DBKeyType>::LINEAR_ACCCESS);
        }
        if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_LENGTH_DESCENDING) {
            DBReader<DBKeyType> seqReader(dataFile.c_str(), indexFile.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX);
            seqReader.open(DBReader<DBKeyType>::NOSORT);
            std::vector<std::pair<size_t, size_t>> lengthOrder(seqReader.getSize());
#pragma omp parallel for schedule(static) num_threads(par.threads)
            for (size_t i = 0; i < lengthOrder.size(); i++) {
                lengthOrder[i] = std::make_pair(i, seqReader.getEntryLen(i));
            }
            SORT_PARALLEL(lengthOrder.begin(), lengthOrder.end(), DBReader<DBKeyType>::comparePairBySeqLength());
            std::vector<unsigned int> sortedLookup(lengthOrder.size());
#pragma omp parallel for schedule(static) num_threads(par.threads)
            for (size_t i = 0; i < lengthOrder.size(); i++) {
                sortedLookup[i] = sourceLookup[0][lengthOrder[i].first];
            }
            sourceLookup[0].swap(sortedLookup);
            std::vector<unsigned int>().swap(sortedLookup);
            size_t memoryLimit = Util::computeMemory(par.splitMemoryLimit);
            writeInLengthOrder(seqReader, dataFile, lengthOrder, par.identifierOffset, par.threads, memoryLimit);
            seqReader.close();
            DBReader<DBKeyType> hdrReader(hdrDataFile.c_str(), hdrIndexFile.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX);
            hdrReader.open(DBReader<DBKeyType>::NOSORT);
            writeInLengthOrder(hdrReader, hdrDataFile, lengthOrder, par.identifierOffset, par.threads, memoryLimit);
            hdrReader.close();
            Debug(Debug::INFO) << "Sort by length in " << timer.lap() << "\n";
        }
        if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_SOFT) {
            if (filenames.size() == 1) {
                FileUtil::symlinkAbs(filenames[0], dataFile);
                FileUtil::symlinkAbs(filenames[0], hdrDataFile);
            } else {
                for (size_t fileIdx = 0; fileIdx < filenames.size(); fileIdx++) {
                    FileUtil::symlinkAbs(filenames[fileIdx], dataFile + "." + SSTR(fileIdx));
                    FileUtil::symlinkAbs(filenames[fileIdx], hdrDataFile + "." + SSTR(fileIdx));
                }
            }
        }
        if (par.writeLookup == true) {
            DBReader<DBKeyType> readerHeader(hdrDataFile.c_str(), hdrIndexFile.c_str(), 1, DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_INDEX);
            readerHeader.open(DBReader<DBKeyType>::NOSORT);
            // create lookup file
            std::string lookupFile = dataFile + ".lookup";
            FILE* file = FileUtil::openAndDelete(lookupFile.c_str(), "w");
            std::string buffer;
            buffer.reserve(2048);
            size_t splitIdx = 0;
            size_t splitCounter = 0;
            DBReader<DBKeyType>::LookupEntry entry;
            for (size_t id = 0; id < readerHeader.getSize(); id++) {
                size_t splitSize = sourceLookup[splitIdx].size();
                if (splitSize == 0 || splitCounter > sourceLookup[splitIdx].size() - 1) {
                    splitIdx++;
                    splitCounter = 0;
                }
                char *header = readerHeader.getData(id, 0);
                entry.id = id;
                entry.entryName = Util::parseFastaHeader(header);
                if (entry.entryName.empty()) {
                    Debug(Debug::WARNING) << "Cannot extract identifier from entry " << entries_num << "\n";
                }
                entry.fileNumber = sourceLookup[splitIdx][splitCounter];
                readerHeader.lookupEntryToBuffer(buffer, entry);
                int written = fwrite(buffer.c_str(), sizeof(char), buffer.size(), file);
                if (written != (int)buffer.size()) {
                    Debug(Debug::ERROR) << "Cannot write to lookup file " << lookupFile << "\n";
                    EXIT(EXIT_FAILURE);
                }
                buffer.clear();
                splitCounter++;
            }
            if (fclose(file) != 0) {
                Debug(Debug::ERROR) << "Cannot close file " << lookupFile << "\n";
                EXIT(EXIT_FAILURE);
            }
            readerHeader.close();
        }
    }

    if (dbType == -1) {
        if (isNuclCnt == sampleCount) {
            dbType = Parameters::DBTYPE_NUCLEOTIDES;
        } else {
            dbType = Parameters::DBTYPE_AMINO_ACIDS;
        }
    }
    if(gpuCompatibleDB){
        dbType = DBReader<DBKeyType>::setExtendedDbtype(dbType, Parameters::DBTYPE_EXTENDED_GPU);
    }
    DBWriter::writeDbtypeFile(seqWriter.getDataFileName(), dbType ,par.compressed);
    DBWriter::writeDbtypeFile(hdrWriter.getDataFileName(), Parameters::DBTYPE_GENERIC_DB, par.compressed);

    Debug(Debug::INFO) << "Database type: " << Parameters::getDbTypeName(dbType) << "\n";
    if (dbInput == true) {
        reader->close();
        delete reader;
    }

    if (entries_num == 0) {
        Debug(Debug::ERROR) << "The input files have no entry: ";
        for (size_t fileIdx = 0; fileIdx < filenames.size(); fileIdx++) {
            Debug(Debug::ERROR) << " - " << filenames[fileIdx] << "\n";
        }
        Debug(Debug::ERROR) << "Please check your input files. Only files in fasta/fastq[.gz|.bz2|.zst] are supported\n";
        EXIT(EXIT_FAILURE);
    }

    if(masker[0] != NULL){
        for(int i = 0; i < par.threads; i++){
            delete masker[i];
            delete seqs[i];
        }
    }
    delete [] masker;
    delete [] seqs;

    if (subMat != NULL) {
        delete subMat;
    }

    delete[] sourceLookup;

    return EXIT_SUCCESS;
}
