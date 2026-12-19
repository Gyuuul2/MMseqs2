/*
 * createdb
 * written by Martin Steinegger <martin.steinegger@snu.ac.kr>.
 * modified by Maria Hauser <mhauser@genzentrum.lmu.de> (splitting into sequences/headers databases)
 * modified by Milot Mirdita <milot@mirdita.de>
 */
#include "FileUtil.h"
#include "DBWriter.h"
#include "Debug.h"
#include "Util.h"
#include "KSeqWrapper.h"
#include "itoa.h"
#include "FastSort.h"
#include "Masker.h"
#include "MMseqsNode.h"
#include "BatchReader.h"

#include "zstd/contrib/seekable_format/zstd_seekable.h"
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <map>
#include <unordered_map>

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

static bool compareByLengthDescending(const std::pair<size_t, size_t> &x, const std::pair<size_t, size_t> &y) {
    return (x.first != y.first) ? x.first > y.first : x.second < y.second;
}

// rewrite the database in length order
static void writeInLengthOrder(DBReader<DBKeyType> &reader, const std::string &dataFile, const std::vector<std::pair<size_t, size_t>> &lengthOrder,
                               size_t identifierOffset, size_t threads, size_t memoryLimit) {
    const DBReader<DBKeyType>::Index *index = reader.getIndex();
    const size_t entries = reader.getSize();
    std::vector<size_t> outOffsets(entries);
    std::vector<size_t> dataOffsets(threads + 1, 0);
    std::vector<size_t> indexOffsets(threads + 1, 0);

    size_t arrayMemory = entries * (sizeof(std::pair<size_t, size_t>) + sizeof(size_t));
    size_t chunkSize = (memoryLimit > arrayMemory) ? (memoryLimit - arrayMemory) / (2 * threads) : 0;
    chunkSize = std::min(chunkSize, std::min((reader.getDataSize() + threads - 1) / threads, static_cast<size_t>(64 * 1024 * 1024)));
    std::vector<size_t> chunkStarts;
    size_t maxChunkSize = 0;
    for (size_t i = 0, currentSize = 0; i < entries; i++) {
        if (i == 0 || currentSize + index[i].length > chunkSize) {
            chunkStarts.push_back(i);
            currentSize = 0;
        }
        currentSize += index[i].length;
        maxChunkSize = std::max(maxChunkSize, currentSize);
    }
    chunkStarts.push_back(entries);

    std::string dataFileTmp = dataFile + ".tmp";
    std::string indexFile = dataFile + ".index";
    std::string indexFileTmp = indexFile + ".tmp";
    FILE *dataIn = FileUtil::openFileOrDie(dataFile.c_str(), "r", true);
    FILE *dataOut = FileUtil::openAndDelete(dataFileTmp.c_str(), "w");
    FILE *indexOut = FileUtil::openAndDelete(indexFileTmp.c_str(), "w");
#pragma omp parallel num_threads(threads)
    {
        std::vector<char> indexBuffer(1024 * 1024);
#pragma omp for schedule(static)
        for (size_t block = 0; block < threads; block++) {
            for (size_t i = entries * block / threads; i < entries * (block + 1) / threads; i++) {
                dataOffsets[block + 1] += index[lengthOrder[i].second].length;
            }
        }
#pragma omp single
        for (size_t block = 0; block < threads; block++) {
            dataOffsets[block + 1] += dataOffsets[block];
        }
#pragma omp for schedule(static)
        for (size_t block = 0; block < threads; block++) {
            size_t offset = dataOffsets[block];
            for (size_t i = entries * block / threads; i < entries * (block + 1) / threads; i++) {
                size_t id = lengthOrder[i].second;
                outOffsets[id] = offset;
                indexOffsets[block + 1] += DBWriter::indexToBuffer(indexBuffer.data(), identifierOffset + i, offset, index[id].length);
                offset += index[id].length;
            }
        }
#pragma omp single
        for (size_t block = 0; block < threads; block++) {
            indexOffsets[block + 1] += indexOffsets[block];
        }
#pragma omp for schedule(static)
        for (size_t block = 0; block < threads; block++) {
            size_t writeOffset = indexOffsets[block];
            size_t bufferPos = 0;
            for (size_t i = entries * block / threads; i < entries * (block + 1) / threads; i++) {
                if (bufferPos + 1024 > indexBuffer.size()) {
                    FileUtil::pwriteAll(fileno(indexOut), indexFileTmp.c_str(), indexBuffer.data(), bufferPos, writeOffset);
                    writeOffset += bufferPos;
                    bufferPos = 0;
                }
                size_t id = lengthOrder[i].second;
                bufferPos += DBWriter::indexToBuffer(indexBuffer.data() + bufferPos, identifierOffset + i, outOffsets[id], index[id].length);
            }
            FileUtil::pwriteAll(fileno(indexOut), indexFileTmp.c_str(), indexBuffer.data(), bufferPos, writeOffset);
        }

        std::vector<char> readBuffer(maxChunkSize);
        std::vector<char> writeBuffer(maxChunkSize);
        std::vector<size_t> chunkOrder;
#pragma omp for schedule(dynamic, 1)
        for (size_t chunk = 0; chunk < chunkStarts.size() - 1; chunk++) {
            size_t first = chunkStarts[chunk];
            size_t last = chunkStarts[chunk + 1];
            size_t readOffset = index[first].offset;
            FileUtil::preadAll(fileno(dataIn), dataFile.c_str(), readBuffer.data(), index[last - 1].offset + index[last - 1].length - readOffset, readOffset);
            chunkOrder.resize(last - first);
            for (size_t i = first; i < last; i++) {
                chunkOrder[i - first] = i;
            }
            SORT_SERIAL(chunkOrder.begin(), chunkOrder.end(), [&outOffsets](size_t x, size_t y) {
                return outOffsets[x] < outOffsets[y];
            });
            size_t runStart = 0;
            size_t runOffset = outOffsets[chunkOrder[0]];
            size_t writePos = 0;
            for (size_t i = 0; i < chunkOrder.size(); i++) {
                size_t id = chunkOrder[i];
                if (outOffsets[id] != runOffset + writePos - runStart) {
                    FileUtil::pwriteAll(fileno(dataOut), dataFileTmp.c_str(), writeBuffer.data() + runStart, writePos - runStart, runOffset);
                    runStart = writePos;
                    runOffset = outOffsets[id];
                }
                memcpy(writeBuffer.data() + writePos, readBuffer.data() + index[id].offset - readOffset, index[id].length);
                writePos += index[id].length;
            }
            FileUtil::pwriteAll(fileno(dataOut), dataFileTmp.c_str(), writeBuffer.data() + runStart, writePos - runStart, runOffset);
        }
    }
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

// two passes over the input files in parallel: count bytes per split, then write db and db_h at their merged offsets
static DBKeyType writeFilesInParallel(const std::vector<std::string> &filenames, FILE *source, const std::string &dataFile, const std::string &indexFile,
                                      std::vector<unsigned int> *sourceLookup, size_t shuffleSplits, size_t identifierOffset, int dbType,
                                      size_t &isNuclCnt, size_t &sampleCount, int threads, size_t memoryLimit) {
    const size_t fileCount = filenames.size();
    threads = std::min(threads, static_cast<int>(fileCount));
    const std::string dataFiles[2] = {dataFile, dataFile + "_h"};
    const std::string indexFiles[2] = {indexFile, dataFile + "_h.index"};
    for (size_t fileIdx = 0; fileIdx < fileCount; fileIdx++) {
        std::string line = SSTR(fileIdx) + "\t" + FileUtil::baseName(filenames[fileIdx]) + "\n";
        if (fwrite(line.c_str(), sizeof(char), line.size(), source) != line.size()) {
            Debug(Debug::ERROR) << "Cannot write to source file " << dataFile << ".source\n";
            EXIT(EXIT_FAILURE);
        }
    }
    std::vector<size_t> entryCount(fileCount, 0);
    std::vector<size_t> invalidEntry(fileCount, SIZE_MAX);
    std::vector<std::vector<size_t>> noIdentifier(fileCount);
    std::vector<char> isNucleotide(fileCount * 10, 0);
    // bytes of (file, sequence or header, local id % shuffleSplits), then the write offsets of these entries
    std::vector<size_t> splitOffsets(fileCount * 2 * shuffleSplits, 0);
    std::vector<size_t> fileStart(fileCount + 1, 0);
    size_t *entryLength[2] = {NULL, NULL};
    FILE *dataOut[2] = {NULL, NULL};
    char *buffers = NULL;
    size_t bufferSize = std::min(static_cast<size_t>(1024 * 1024), memoryLimit / (threads * 2 * shuffleSplits));
    Debug::Progress progress(2 * fileCount);
    for (size_t pass = 0; pass < 2; pass++) {
        if (pass == 1) {
            for (size_t fileIdx = 0; fileIdx < fileCount; fileIdx++) {
                for (size_t i = 0; i < noIdentifier[fileIdx].size(); i++) {
                    Debug(Debug::WARNING) << "Cannot extract identifier from entry " << noIdentifier[fileIdx][i] << "\n";
                }
                if (invalidEntry[fileIdx] != SIZE_MAX) {
                    Debug(Debug::ERROR) << "Fasta entry " << invalidEntry[fileIdx] << " is invalid\n";
                    EXIT(EXIT_FAILURE);
                }
                if (entryCount[fileIdx] == 0) {
                    Debug(Debug::WARNING) << "File " << FileUtil::baseName(filenames[fileIdx]) << " is empty or invalid and was ignored\n";
                }
                if (dbType == -1) {
                    for (size_t i = 0; sampleCount < 10 && i < std::min(entryCount[fileIdx], static_cast<size_t>(10)); i++) {
                        isNuclCnt += isNucleotide[fileIdx * 10 + i];
                        sampleCount++;
                    }
                }
                fileStart[fileIdx + 1] = fileStart[fileIdx] + entryCount[fileIdx];
            }
            for (size_t kind = 0; kind < 2; kind++) {
                size_t offset = 0;
                for (size_t split = 0; split < shuffleSplits; split++) {
                    for (size_t fileIdx = 0; fileIdx < fileCount; fileIdx++) {
                        size_t bucket = (split + shuffleSplits - (identifierOffset + fileStart[fileIdx]) % shuffleSplits) % shuffleSplits;
                        size_t bytes = splitOffsets[(fileIdx * 2 + kind) * shuffleSplits + bucket];
                        splitOffsets[(fileIdx * 2 + kind) * shuffleSplits + bucket] = offset;
                        offset += bytes;
                        if (kind == 0) {
                            sourceLookup[split].insert(sourceLookup[split].end(), (entryCount[fileIdx] + shuffleSplits - 1 - bucket) / shuffleSplits, fileIdx);
                        }
                    }
                }
                entryLength[kind] = new(std::nothrow) size_t[fileStart[fileCount]];
                Util::checkAllocation(entryLength[kind], "Can not allocate entryLength memory in writeFilesInParallel");
                for (size_t i = 0; i < shuffleSplits; i++) {
                    std::string splitFile = dataFiles[kind] + "." + SSTR(i);
                    if (FileUtil::fileExists(splitFile.c_str())) {
                        FileUtil::remove(splitFile.c_str());
                    }
                }
                dataOut[kind] = FileUtil::openAndDelete(dataFiles[kind].c_str(), "w");
            }
            buffers = new(std::nothrow) char[threads * 2 * shuffleSplits * bufferSize];
            Util::checkAllocation(buffers, "Can not allocate buffers memory in writeFilesInParallel");
        }
#pragma omp parallel num_threads(threads)
        {
            unsigned int thread_idx = 0;
#ifdef OPENMP
            thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
            std::string header;
            header.reserve(1024);
            std::vector<size_t> bufferPos(2 * shuffleSplits, 0);
            std::vector<size_t> writeOffset(2 * shuffleSplits, 0);
#pragma omp for schedule(dynamic, 1)
            for (size_t fileIdx = 0; fileIdx < fileCount; fileIdx++) {
                progress.updateProgress();
                if (pass == 1) {
                    std::copy_n(splitOffsets.begin() + fileIdx * 2 * shuffleSplits, 2 * shuffleSplits, writeOffset.begin());
                }
                KSeqWrapper *kseq = KSeqFactory(filenames[fileIdx].c_str());
                size_t entry = 0;
                while (kseq->ReadEntry()) {
                    const KSeqWrapper::KSeqEntry &e = kseq->entry;
                    if (e.name.l == 0) {
                        invalidEntry[fileIdx] = entry;
                        break;
                    }
                    header.append(e.name.s, e.name.l);
                    if (e.comment.l > 0) {
                        header.append(" ", 1);
                        header.append(e.comment.s, e.comment.l);
                    }
                    if (pass == 0 && entry < 10) {
                        isNucleotide[fileIdx * 10 + entry] = isNucleotideSequence(e.sequence.s, e.sequence.l);
                    }
                    if (pass == 0 && Util::parseFastaHeader(header.c_str()).empty()) {
                        noIdentifier[fileIdx].push_back(entry);
                    }
                    const char *data[2] = {e.sequence.s, header.c_str()};
                    const size_t length[2] = {e.sequence.l, header.length()};
                    for (size_t kind = 0; kind < 2; kind++) {
                        size_t size = length[kind] + 2;
                        size_t slot = kind * shuffleSplits + entry % shuffleSplits;
                        if (pass == 0) {
                            splitOffsets[fileIdx * 2 * shuffleSplits + slot] += size;
                            continue;
                        }
                        entryLength[kind][fileStart[fileIdx] + entry] = size;
                        char *buffer = buffers + (thread_idx * 2 * shuffleSplits + slot) * bufferSize;
                        if (bufferPos[slot] + size > bufferSize) {
                            FileUtil::pwriteAll(fileno(dataOut[kind]), dataFiles[kind].c_str(), buffer, bufferPos[slot], writeOffset[slot]);
                            writeOffset[slot] += bufferPos[slot];
                            bufferPos[slot] = 0;
                        }
                        if (size > bufferSize) {
                            FileUtil::pwriteAll(fileno(dataOut[kind]), dataFiles[kind].c_str(), data[kind], length[kind], writeOffset[slot]);
                            FileUtil::pwriteAll(fileno(dataOut[kind]), dataFiles[kind].c_str(), "\n", 2, writeOffset[slot] + length[kind]);
                            writeOffset[slot] += size;
                        } else {
                            memcpy(buffer + bufferPos[slot], data[kind], length[kind]);
                            buffer[bufferPos[slot] + length[kind]] = '\n';
                            buffer[bufferPos[slot] + length[kind] + 1] = '\0';
                            bufferPos[slot] += size;
                        }
                    }
                    header.clear();
                    entry++;
                }
                entryCount[fileIdx] = entry;
                if (pass == 1) {
                    for (size_t slot = 0; slot < 2 * shuffleSplits; slot++) {
                        FileUtil::pwriteAll(fileno(dataOut[slot / shuffleSplits]), dataFiles[slot / shuffleSplits].c_str(),
                                            buffers + (thread_idx * 2 * shuffleSplits + slot) * bufferSize, bufferPos[slot], writeOffset[slot]);
                        bufferPos[slot] = 0;
                    }
                }
                delete kseq;
            }
        }
    }
    delete[] buffers;

    const size_t entries = fileStart[fileCount];
    char buffer[1024];
    for (size_t kind = 0; kind < 2; kind++) {
        FILE *indexOut = FileUtil::openAndDelete(indexFiles[kind].c_str(), "w");
        size_t offset = 0;
        for (size_t split = 0; split < shuffleSplits; split++) {
            for (size_t id = (split + shuffleSplits - identifierOffset % shuffleSplits) % shuffleSplits; id < entries; id += shuffleSplits) {
                size_t len = DBWriter::indexToBuffer(buffer, identifierOffset + id, offset, entryLength[kind][id]);
                if (fwrite(buffer, sizeof(char), len, indexOut) != len) {
                    Debug(Debug::ERROR) << "Cannot write to index file " << indexFiles[kind] << "\n";
                    EXIT(EXIT_FAILURE);
                }
                offset += entryLength[kind][id];
            }
        }
        if (fclose(indexOut) != 0 || fclose(dataOut[kind]) != 0) {
            Debug(Debug::ERROR) << "Cannot close database " << dataFiles[kind] << "\n";
            EXIT(EXIT_FAILURE);
        }
        delete[] entryLength[kind];
    }
    DBWriter::writeDbtypeFile(dataFiles[0].c_str(), (dbType == -1) ? Parameters::DBTYPE_OMIT_FILE : dbType, false);
    DBWriter::writeDbtypeFile(dataFiles[1].c_str(), Parameters::DBTYPE_GENERIC_DB, false);
    return entries;
}

enum DataFileType { SEQUENCE_DATA, HEADER_DATA, HEADER_OFFSETS, DATA_FILE_TYPE_COUNT };
static const char *const dataFileSuffixes[DATA_FILE_TYPE_COUNT] = {".", "_h.", "_h.index."};
static const char *const dataFileWritePhases[DATA_FILE_TYPE_COUNT] = {"writing the sequence file", "writing the header file", "writing the header offset file"};

struct LengthRangeLayout {
    size_t length;
    size_t sequenceCount;
    size_t headerBytes;
    size_t startKey;
    size_t offsets[DATA_FILE_TYPE_COUNT];
    size_t file;

    static bool compareByLength(const LengthRangeLayout &first, const LengthRangeLayout &second) {
        return first.length > second.length;
    }
};

struct InputSplit {
    size_t file;
    size_t start;
    size_t end;
};

// unit header { length, offset in length, size, stored size }
static const size_t UNIT_HEADER_SIZE = 4 * sizeof(uint64_t);
static const size_t MAX_UNIT_SIZE = 64 * 1024;

static size_t getCompressionUnitHeaderBytes(size_t entryCount, size_t lengthCount, size_t dataSize) {
    return (DATA_FILE_TYPE_COUNT * (std::min(entryCount, lengthCount) + 1) + dataSize / MAX_UNIT_SIZE) * UNIT_HEADER_SIZE;
}

static void copyToCompressionUnits(char *buffer, size_t &written, const char *data, size_t size) {
    while (size > 0) {
        size_t bytes = std::min(size, MAX_UNIT_SIZE - written % MAX_UNIT_SIZE);
        memcpy(buffer + (written / MAX_UNIT_SIZE + 1) * UNIT_HEADER_SIZE + written, data, bytes);
        written += bytes;
        data += bytes;
        size -= bytes;
    }
}

struct SentLengthRow {
    uint64_t flush;
    uint64_t spool;
    uint64_t length;
    uint64_t sequenceCount;
    uint64_t headerBytes;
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

struct SentFlush {
    size_t inputSplit;
    size_t inputSplitFlush;
    std::vector<SentLengthRow> rows;

    static bool compareByInputSplit(const SentFlush &first, const SentFlush &second) {
        if (first.inputSplit != second.inputSplit) {
            return first.inputSplit < second.inputSplit;
        }
        return first.inputSplitFlush < second.inputSplitFlush;
    }
};

static bool isLongerRange(const LengthRangeLayout &range, size_t length) {
    return range.length > length;
}

static bool isBeforeFile(const LengthRangeLayout &range, size_t file) {
    return range.file < file;
}

static bool isLongerRow(const SentLengthRow &row, size_t length) {
    return row.length > length;
}

// adjacent sequences of one node in db.<file>
struct SequenceRun {
    size_t node;
    size_t file;
    size_t start;
    size_t end;
    size_t directStart;
    size_t directEnd;
    size_t edgeOffset;
    size_t sentOffset;
};

static bool isBeforeRun(size_t sentOffset, const SequenceRun &run) {
    return sentOffset < run.sentOffset;
}

static void flushBufferToExchange(char *buffer, size_t bufferPos, char *sortedBuffer, ZSTD_CCtx *cctx, size_t inputSplit, size_t inputSplitFlush,
                                  FILE *exchangeFile, const std::string &exchangeFileName, FILE *sequenceFile, const std::string &sequenceFileName,
                                  std::vector<SentFlush> &sentFlushes, size_t &exchangeBytes, size_t &sequenceBytes, size_t spool) {
    SentFlush flush;
    flush.inputSplit = inputSplit;
    flush.inputSplitFlush = inputSplitFlush;
    std::unordered_map<size_t, size_t> lengthRows;
    for (size_t pos = 0; pos < bufferPos; ) {
        size_t seqSize = strlen(buffer + pos) + 1;
        size_t hdrSize = strlen(buffer + pos + seqSize) + 1;
        std::unordered_map<size_t, size_t>::iterator it = lengthRows.find(seqSize - 2);
        if (it == lengthRows.end()) {
            SentLengthRow row = {0, spool, seqSize - 2, 0, 0, {}, {}};
            it = lengthRows.insert(std::make_pair(seqSize - 2, flush.rows.size())).first;
            flush.rows.push_back(row);
        }
        flush.rows[it->second].sequenceCount++;
        flush.rows[it->second].headerBytes += hdrSize;
        pos += seqSize + hdrSize;
    }
    SORT_SERIAL(flush.rows.begin(), flush.rows.end(), SentLengthRow::compareByLength);

    size_t rowCount = flush.rows.size();
    std::vector<size_t> lengthSizes(DATA_FILE_TYPE_COUNT * rowCount);
    for (size_t i = 0; i < rowCount; i++) {
        lengthSizes[SEQUENCE_DATA * rowCount + i] = flush.rows[i].sequenceCount * (flush.rows[i].length + 2);
        lengthSizes[HEADER_DATA * rowCount + i] = flush.rows[i].headerBytes;
        lengthSizes[HEADER_OFFSETS * rowCount + i] = flush.rows[i].sequenceCount * sizeof(uint64_t);
    }

    std::vector<size_t> lengthSortedOffsets(DATA_FILE_TYPE_COUNT * rowCount, 0);
    size_t sortedPos = 0;
    for (size_t fileType = 0; fileType < DATA_FILE_TYPE_COUNT; fileType++) {
        for (size_t i = 0; i < flush.rows.size(); i++) {
            size_t lengthIndex = fileType * rowCount + i;
            lengthSortedOffsets[lengthIndex] = sortedPos;
            for (size_t compressionUnit = 0; compressionUnit * MAX_UNIT_SIZE < lengthSizes[lengthIndex]; compressionUnit++) {
                size_t unitOffset = compressionUnit * MAX_UNIT_SIZE;
                uint64_t compressionUnitHeader[UNIT_HEADER_SIZE / sizeof(uint64_t)] = { flush.rows[i].length, unitOffset, std::min(MAX_UNIT_SIZE, lengthSizes[lengthIndex] - unitOffset) };
                memcpy(sortedBuffer + sortedPos, compressionUnitHeader, UNIT_HEADER_SIZE);
                sortedPos += UNIT_HEADER_SIZE + compressionUnitHeader[2];
            }
        }
    }

    std::vector<size_t> writtenSizes(DATA_FILE_TYPE_COUNT * rowCount, 0);
    for (size_t pos = 0; pos < bufferPos; ) {
        size_t seqSize = strlen(buffer + pos) + 1;
        size_t hdrSize = strlen(buffer + pos + seqSize) + 1;
        size_t row = std::lower_bound(flush.rows.begin(), flush.rows.end(), seqSize - 2, isLongerRow) - flush.rows.begin();
        size_t seqIdx = SEQUENCE_DATA * rowCount + row;
        size_t hdrIdx = HEADER_DATA * rowCount + row;
        size_t offsetIdx = HEADER_OFFSETS * rowCount + row;
        uint64_t headerOffset = writtenSizes[hdrIdx];
        copyToCompressionUnits(sortedBuffer + lengthSortedOffsets[seqIdx], writtenSizes[seqIdx], buffer + pos, seqSize);
        copyToCompressionUnits(sortedBuffer + lengthSortedOffsets[hdrIdx], writtenSizes[hdrIdx], buffer + pos + seqSize, hdrSize);
        copyToCompressionUnits(sortedBuffer + lengthSortedOffsets[offsetIdx], writtenSizes[offsetIdx], (const char *) &headerOffset, sizeof(uint64_t));
        pos += seqSize + hdrSize;
    }

    // compress back into buffer
    size_t compressedPos = 0;
    size_t pos = 0;
    for (size_t fileType = 0; fileType < DATA_FILE_TYPE_COUNT; fileType++) {
        for (size_t i = 0; i < flush.rows.size(); i++) {
            flush.rows[i].starts[fileType] = compressedPos;
            size_t lengthIndex = fileType * rowCount + i;
            for (size_t compressionUnit = 0; compressionUnit * MAX_UNIT_SIZE < lengthSizes[lengthIndex]; compressionUnit++) {
                uint64_t compressionUnitHeader[UNIT_HEADER_SIZE / sizeof(uint64_t)];
                memcpy(compressionUnitHeader, sortedBuffer + pos, UNIT_HEADER_SIZE);
                const char *data = sortedBuffer + pos + UNIT_HEADER_SIZE;
                char *compressed = buffer + compressedPos + UNIT_HEADER_SIZE;
                size_t storedSize = ZSTD_compressCCtx(cctx, compressed, compressionUnitHeader[2] - 1, data, compressionUnitHeader[2], 1);
                if (ZSTD_isError(storedSize)) {
                    memcpy(compressed, data, compressionUnitHeader[2]);
                    storedSize = compressionUnitHeader[2];
                }
                compressionUnitHeader[3] = storedSize;
                memcpy(buffer + compressedPos, compressionUnitHeader, UNIT_HEADER_SIZE);
                compressedPos += UNIT_HEADER_SIZE + storedSize;
                pos += UNIT_HEADER_SIZE + compressionUnitHeader[2];
            }
            flush.rows[i].ends[fileType] = compressedPos;
        }
    }

    size_t sequenceSize = flush.rows.back().ends[SEQUENCE_DATA];
    size_t sequenceOffset;
    size_t offset;
#pragma omp critical
    {
        // same counter as exchangeBytes without spooling
        sequenceOffset = sequenceBytes;
        sequenceBytes += sequenceSize;
        offset = exchangeBytes;
        exchangeBytes += compressedPos - sequenceSize;
        for (size_t i = 0; i < flush.rows.size(); i++) {
            flush.rows[i].starts[SEQUENCE_DATA] += sequenceOffset;
            flush.rows[i].ends[SEQUENCE_DATA] += sequenceOffset;
            for (size_t fileType = HEADER_DATA; fileType < DATA_FILE_TYPE_COUNT; fileType++) {
                flush.rows[i].starts[fileType] = flush.rows[i].starts[fileType] - sequenceSize + offset;
                flush.rows[i].ends[fileType] = flush.rows[i].ends[fileType] - sequenceSize + offset;
            }
        }
        sentFlushes.push_back(std::move(flush));
    }
    FileUtil::pwriteAll(fileno(sequenceFile), sequenceFileName.c_str(), buffer, sequenceSize, sequenceOffset);
    FileUtil::pwriteAll(fileno(exchangeFile), exchangeFileName.c_str(), buffer + sequenceSize, compressedPos - sequenceSize, offset);
}

static int createdbLinfinity(Parameters &par, const std::vector<std::string> &filenames, const std::string &dataFile, int dbType) {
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

        if (dbType == -1) {
            // check for the first 10 sequences if they are nucleotide sequences
            size_t sampleCount = 0;
            size_t isNuclCnt = 0;
            for (size_t i = 0; i < filenames.size() && sampleCount < 10; i++) {
                KSeqWrapper *kseq = KSeqFactory(filenames[i].c_str());
                for (; sampleCount < 10 && kseq->ReadEntry(); sampleCount++) {
                    isNuclCnt += isNucleotideSequence(kseq->entry.sequence.s, kseq->entry.sequence.l);
                }
                delete kseq;
            }
            if (isNuclCnt == sampleCount) {
                dbType = Parameters::DBTYPE_NUCLEOTIDES;
            } else {
                dbType = Parameters::DBTYPE_AMINO_ACIDS;
            }
        }

        size_t splitSize = std::max((size_t) 1, totalSize / (MMseqsNode::count * par.threads));
        std::vector<std::vector<size_t>> fileSplitOffsets(filenames.size(), std::vector<size_t>(1, 0));
        size_t unsplitFileCount = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(par.threads) reduction(+:unsplitFileCount)
        for (size_t i = 0; i < filenames.size(); i++) {
            std::vector<size_t> &splitOffsets = fileSplitOffsets[i];
            if (fileSizes[i] > splitSize) {
                bool isSplittable = Util::endsWith(".gz", filenames[i]) == false && Util::endsWith(".bz2", filenames[i]) == false;
                if (isSplittable) {
                    KSeqWrapper *kseq = KSeqFactory(filenames[i].c_str());
                    isSplittable = kseq->ReadEntry() && kseq->entry.qual.l == 0;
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
                for (size_t cut = splitSize; isSplittable && cut < fileSizes[i]; cut += splitSize) {
                    splitOffsets.push_back(cut);
                }
                unsplitFileCount += isSplittable ? 0 : 1;
            }
            splitOffsets.push_back(fileSizes[i]);
        }

        if (unsplitFileCount > 0) {
            Debug(Debug::WARNING) << unsplitFileCount << " input files larger than " << MMseqsNode::formatBytes(splitSize) << " cannot be split and are read by one thread each\n";
            Debug(Debug::WARNING) << "Please use uncompressed FASTA or compress it with pzstd\n";
        }

        std::vector<InputSplit> inputSplits;
        std::vector<size_t> inputSplitOffsets(1, 0);
        for (size_t i = 0; i < filenames.size(); i++) {
            for (size_t j = 0; j + 1 < fileSplitOffsets[i].size(); j++) {
                InputSplit inputSplit = {i, fileSplitOffsets[i][j], fileSplitOffsets[i][j + 1]};
                inputSplits.push_back(inputSplit);
                inputSplitOffsets.push_back(inputSplitOffsets.back() + (inputSplit.end - inputSplit.start));
            }
        }

        size_t inputSplitCount = inputSplits.size();
        std::vector<size_t> nodeInputSplitOffsets(MMseqsNode::count + 1, inputSplitCount);
        nodeInputSplitOffsets[0] = 0;
        for (unsigned int node = 0; node + 1 < MMseqsNode::count; node++) {
            size_t targetSize = totalSize / MMseqsNode::count * (node + 1);
            size_t maxEnd = (inputSplitCount >= MMseqsNode::count) ? inputSplitCount - (MMseqsNode::count - node - 1) : inputSplitCount;
            size_t nearestEnd = std::lower_bound(inputSplitOffsets.begin(), inputSplitOffsets.end(), targetSize) - inputSplitOffsets.begin();
            if (nearestEnd > 0 && targetSize - inputSplitOffsets[nearestEnd - 1] <= inputSplitOffsets[nearestEnd] - targetSize) {
                nearestEnd--;
            }
            nodeInputSplitOffsets[node + 1] = std::min(std::max(nearestEnd, nodeInputSplitOffsets[node] + 1), maxEnd);
        }

        for (unsigned int node = 0; node < MMseqsNode::count; node++) {
            std::string planData = SSTR(dbType) + "\n";
            for (size_t i = nodeInputSplitOffsets[node]; i < nodeInputSplitOffsets[node + 1]; i++) {
                planData += SSTR(inputSplits[i].file) + "\t" + SSTR(inputSplits[i].start) + "\t" + SSTR(inputSplits[i].end) + "\n";
            }
            MMseqsNode::publishRunFile(planPrefix + SSTR(node), planData);
        }
        Debug(Debug::INFO) << "Converting sequences from " << filenames.size() << " files (" << MMseqsNode::formatBytes(totalSize) << " in " << inputSplitCount
                           << " input splits) on " << MMseqsNode::count << " nodes\n";
    }

    std::string planFile = planPrefix + SSTR(MMseqsNode::rank);
    std::string planText = MMseqsNode::waitForRunFile(planFile);
    char *planTextChar = (char *) planText.c_str();
    dbType = Util::fast_atoi<int>(planTextChar);
    planTextChar = Util::skipLine(planTextChar);
    std::vector<InputSplit> nodeInputSplits;
    size_t currPos = planTextChar - planText.c_str();
    const char *cols[3];
    while (currPos < planText.size()) {
        Util::getWordsOfLine(planTextChar, cols, 3);
        InputSplit inputSplit = {Util::fast_atoi<size_t>(cols[0]), Util::fast_atoi<size_t>(cols[1]), Util::fast_atoi<size_t>(cols[2])};
        nodeInputSplits.push_back(inputSplit);
        planTextChar = Util::skipLine(planTextChar);
        currPos = planTextChar - planText.c_str();
    }
    FileUtil::removeSharedFile(planFile);

    std::string phaseValues;
    Timer timer;
    std::string exchange = dataFile + "_sent_entries";
    std::string exchangeFile = exchange + "." + SSTR(MMseqsNode::rank);
    std::string edges = dataFile + "_sent_edges";
    FILE *exchangeHandle = FileUtil::openAndDelete(exchangeFile.c_str(), "w");
    std::vector<SentFlush> sentFlushes;
    size_t exchangeBytes = 0;
    size_t emptySequenceCount = 0;
    size_t localThreads = std::max((size_t) 1, std::min((size_t) par.threads, nodeInputSplits.size()));
    size_t inputSize = 0;
    size_t spoolSize = 0;
    for (size_t i = 0; i < nodeInputSplits.size(); i++) {
        size_t splitBytes = nodeInputSplits[i].end - nodeInputSplits[i].start;
        const std::string &name = filenames[nodeInputSplits[i].file];
        bool isCompressed = Util::endsWith(".gz", name) || Util::endsWith(".bz2", name) || Util::endsWith(".zst", name) || Util::endsWith(".zstd", name);
        inputSize += splitBytes;
        spoolSize += isCompressed ? splitBytes : splitBytes / 5 * 3;
    }

    // other nodes only open these files after the first barrier
    std::string dataFileNames[DATA_FILE_TYPE_COUNT];
    FILE *dataFiles[DATA_FILE_TYPE_COUNT];
    for (size_t fileType = 0; fileType < DATA_FILE_TYPE_COUNT; fileType++) {
        dataFileNames[fileType] = dataFile + dataFileSuffixes[fileType] + SSTR(MMseqsNode::rank);
        dataFiles[fileType] = FileUtil::openAndDelete(dataFileNames[fileType].c_str(), "w");
    }

    // spool to local flash if every node has room
    struct stat dbStat;
    if (fstat(fileno(dataFiles[SEQUENCE_DATA]), &dbStat) != 0) {
        Debug(Debug::ERROR) << "Cannot stat " << dataFileNames[SEQUENCE_DATA] << "\n";
        EXIT(EXIT_FAILURE);
    }
    std::string reason = par.localTmp.empty() ? "no --local-tmp" : "";
    std::string localDevice = "none";
    size_t localFreeSize = 0;
    if (par.localTmp.empty() == false) {
        if (FileUtil::makeDir(par.localTmp.c_str()) == false && FileUtil::directoryExists(par.localTmp.c_str()) == false) {
            Debug(Debug::ERROR) << "Cannot create --local-tmp directory " << par.localTmp << "\n";
            EXIT(EXIT_FAILURE);
        }
        int fd = open(par.localTmp.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        StorageKind storage = getStorageKind(fd);
        struct stat localStat;
        struct statvfs fs;
        if (fd < 0 || fstat(fd, &localStat) != 0 || fstatvfs(fd, &fs) != 0) {
            reason = "it cannot be read";
        } else if (storage != STORAGE_LOCAL_FLASH) {
            reason = std::string("it is on ") + getStorageName(storage) + ", not local flash";
        } else if (localStat.st_dev == dbStat.st_dev) {
            reason = "it is on the device of the database";
        } else {
            char host[256] = "";
            gethostname(host, sizeof(host) - 1);
            localDevice = std::string(host) + ":" + SSTR((size_t) localStat.st_dev);
            localFreeSize = (size_t) fs.f_bavail * fs.f_frsize;
        }
        if (fd >= 0 && close(fd) != 0) {
            Debug(Debug::ERROR) << "Cannot close " << par.localTmp << "\n";
            EXIT(EXIT_FAILURE);
        }
    }
    std::string nodeSpools = MMseqsNode::barrier(dataFile + ".local_tmp", SSTR(spoolSize) + "\t" + SSTR(localFreeSize) + "\t" + localDevice + "\t" + reason + "\n");
    bool hasLocalTmp = false;
    std::string nodeReason;
    std::map<std::string, std::pair<size_t, size_t> > deviceSpools;
    char *line = (char *) nodeSpools.c_str();
    for (unsigned int node = 0; node < MMseqsNode::count; node++, line = Util::skipLine(line)) {
        const char *columns[4];
        Util::getFieldsOfLine(line, columns, 4);
        std::string nodeLineReason(columns[3], Util::skipLine(line) - 1 - columns[3]);
        hasLocalTmp |= nodeLineReason != "no --local-tmp";
        if (nodeReason.empty() && nodeLineReason.empty() == false) {
            nodeReason = "node " + SSTR(node) + ": " + nodeLineReason;
        }
        std::pair<size_t, size_t> &deviceSpool = deviceSpools[std::string(columns[2], columns[3] - 1 - columns[2])];
        deviceSpool.first += Util::fast_atoi<size_t>(columns[0]);
        deviceSpool.second = Util::fast_atoi<size_t>(columns[1]);
    }
    for (std::map<std::string, std::pair<size_t, size_t> >::const_iterator it = deviceSpools.begin(); nodeReason.empty() && it != deviceSpools.end(); ++it) {
        if (it->second.first > it->second.second) {
            nodeReason = it->first + " has " + MMseqsNode::formatBytes(it->second.second) + " (" + SSTR(it->second.second) + " bytes) free, the read sequences may need "
                         + MMseqsNode::formatBytes(it->second.first) + " (" + SSTR(it->second.first) + " bytes)";
        }
    }
    std::vector<std::string> spoolFiles(1, exchangeFile);
    std::vector<FILE *> spoolHandles(1, exchangeHandle);
    if (nodeReason.empty()) {
        Debug(Debug::INFO) << "Keeping the read sequences in --local-tmp " << par.localTmp << " instead of the shared temporary folder\n";
        // one spool per thread, ext4 serializes writes to one file
        FileUtil::checkRlimitNoFile(FileUtil::UNCOUNTED_OPEN_FILES + 2 * localThreads);
        spoolFiles.assign(localThreads, par.localTmp + "/" + FileUtil::baseName(dataFile) + "_sent_sequences." + SSTR(MMseqsNode::rank) + ".XXXXXX");
        spoolHandles.assign(localThreads, NULL);
        for (size_t i = 0; i < spoolFiles.size(); i++) {
            int fd = mkstemp(&spoolFiles[i][0]);
            if (fd < 0 || unlink(spoolFiles[i].c_str()) != 0 || (spoolHandles[i] = fdopen(fd, "r+")) == NULL) {
                Debug(Debug::ERROR) << "Cannot create " << spoolFiles[i] << "\n";
                EXIT(EXIT_FAILURE);
            }
        }
    } else if (hasLocalTmp && MMseqsNode::isMaster()) {
        MMseqsNode::reportUnusableLocalTmp("Cannot write the read sequences to --local-tmp " + par.localTmp + ": " + nodeReason);
    }
    if (hasLocalTmp) {
        MMseqsNode::addPhaseValue(phaseValues, "Local tmp", nodeReason.empty() ? "holds the read sequences" : "not used, " + nodeReason);
    }
    bool isSpooled = spoolHandles[0] != exchangeHandle;
    std::vector<size_t> spoolSizes(spoolHandles.size(), 0);
    size_t readSize = 0;
    size_t memoryLimit = Util::computeMemory(par.splitMemoryLimit);
    size_t entryBufferSize = static_cast<size_t>(memoryLimit * 0.95) / (2 * localThreads);
    MMseqsNode::Progress progress;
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
        size_t spool = 0;
#ifdef OPENMP
        spool = isSpooled ? omp_get_thread_num() : 0;
#endif
        size_t &sequenceBytes = isSpooled ? spoolSizes[spool] : exchangeBytes;
#pragma omp for schedule(dynamic, 1)
        for (size_t i = 0; i < nodeInputSplits.size(); i++) {
            size_t bufferPos = 0;
            size_t entryCount = 0;
            size_t lengthCount = 0;
            size_t inputSplitFlush = 0;
            KSeqWrapper *kseq = KSeqFactory(filenames[nodeInputSplits[i].file].c_str(), nodeInputSplits[i].start, nodeInputSplits[i].end);
            while (kseq->ReadEntry()) {
                const KSeqWrapper::KSeqEntry &e = kseq->entry;
                size_t nameLength = strlen(e.name.s);
                if (nameLength == 0) {
                    Debug(Debug::ERROR) << "Fasta entry in " << filenames[nodeInputSplits[i].file] << " has an empty name\n";
                    EXIT(EXIT_FAILURE);
                }
                if (e.sequence.l == 0) {
                    emptySequenceCount++;
                    continue;
                }
                size_t entrySize = e.sequence.l + nameLength + 4;
                size_t dataSize = bufferPos + entrySize + (entryCount + 1) * sizeof(uint64_t);
                if (dataSize + getCompressionUnitHeaderBytes(entryCount + 1, std::max(lengthCount, e.sequence.l + 1), dataSize) > entryBufferSize) {
                    if (entrySize + sizeof(uint64_t) + getCompressionUnitHeaderBytes(1, e.sequence.l + 1, entrySize + sizeof(uint64_t)) > entryBufferSize) {
                        Debug(Debug::ERROR) << "Not enough memory for entry " << e.name.s << ". Use fewer --threads or increase --split-memory-limit\n";
                        EXIT(EXIT_FAILURE);
                    }
                    flushBufferToExchange(buffer, bufferPos, sortedBuffer, cctx, i, inputSplitFlush++, exchangeHandle, exchangeFile,
                                          spoolHandles[spool], spoolFiles[spool], sentFlushes, exchangeBytes, sequenceBytes, spool);
                    bufferPos = 0;
                    entryCount = 0;
                    lengthCount = 0;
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
                lengthCount = std::max(lengthCount, e.sequence.l + 1);
                entryCount++;
            }
            if (bufferPos > 0) {
                flushBufferToExchange(buffer, bufferPos, sortedBuffer, cctx, i, inputSplitFlush, exchangeHandle, exchangeFile,
                                      spoolHandles[spool], spoolFiles[spool], sentFlushes, exchangeBytes, sequenceBytes, spool);
            }
            delete kseq;
            size_t splitBytes = nodeInputSplits[i].end - nodeInputSplits[i].start;
            size_t readEnd;
#pragma omp atomic capture
            readEnd = readSize += splitBytes;
            MMseqsNode::printProgress(progress, readEnd - splitBytes, readEnd, inputSize);
        }
        Util::releasePages(buffer, entryBufferSize);
        Util::releasePages(sortedBuffer, entryBufferSize);
        delete[] buffer;
        delete[] sortedBuffer;
        ZSTD_freeCCtx(cctx);
    }

    // append the row table in input split order
    SORT_SERIAL(sentFlushes.begin(), sentFlushes.end(), SentFlush::compareByInputSplit);
    std::vector<SentLengthRow> sentRows;
    for (size_t i = 0; i < sentFlushes.size(); i++) {
        for (size_t j = 0; j < sentFlushes[i].rows.size(); j++) {
            SentLengthRow row = sentFlushes[i].rows[j];
            row.flush = i;
            sentRows.push_back(row);
        }
    }
    std::vector<SentFlush>().swap(sentFlushes);
    SORT_SERIAL(sentRows.begin(), sentRows.end(), SentLengthRow::compareByLength);

    // table offset, empty sequences, then count, header size and rows per length
    std::string nodeLine = SSTR(exchangeBytes) + "\t" + SSTR(emptySequenceCount);
    for (size_t i = 0, binEnd; i < sentRows.size(); i = binEnd) {
        size_t sequenceCount = 0;
        size_t headerBytes = 0;
        for (binEnd = i; binEnd < sentRows.size() && sentRows[binEnd].length == sentRows[i].length; binEnd++) {
            sequenceCount += sentRows[binEnd].sequenceCount;
            headerBytes += sentRows[binEnd].headerBytes;
        }
        nodeLine += "\t" + SSTR(sentRows[i].length) + "\t" + SSTR(sequenceCount) + "\t" + SSTR(headerBytes) + "\t" + SSTR(binEnd - i);
    }

    if (fseeko(exchangeHandle, exchangeBytes, SEEK_SET) != 0
        || fwrite(sentRows.data(), sizeof(SentLengthRow), sentRows.size(), exchangeHandle) != sentRows.size()) {
        Debug(Debug::ERROR) << "Cannot write " << exchangeFile << ". Please check the free disk space\n";
        EXIT(EXIT_FAILURE);
    }
    FileUtil::closeSharedFile(exchangeHandle, exchangeFile);
    if (isSpooled == false) {
        std::vector<SentLengthRow>().swap(sentRows);
    }

    MMseqsNode::addPhaseTime(phaseValues, "sending sequences", timer);
    std::string nodeLines = MMseqsNode::barrier(exchange + ".index", nodeLine + "\n");
    MMseqsNode::addPhaseTime(phaseValues, "waiting for the other nodes to send sequences", timer);
    Timer partTimer;

    // every node computes the same layout
    std::vector<size_t> tableOffsets(MMseqsNode::count);
    std::vector<std::vector<LengthRangeLayout>> nodeHistograms(MMseqsNode::count);
    std::vector<LengthRangeLayout> globalHistogram;
    std::vector<std::vector<size_t>> nodeTableOffsets(MMseqsNode::count, std::vector<size_t>(1, 0));
    size_t totalEmptyCount = 0;
    char *nodeLinesChar = (char *) nodeLines.c_str();
    for (unsigned int node = 0; node < MMseqsNode::count; node++) {
        tableOffsets[node] = strtoull(nodeLinesChar, &nodeLinesChar, 10);
        totalEmptyCount += strtoull(nodeLinesChar, &nodeLinesChar, 10);
        while (*nodeLinesChar != '\n') {
            LengthRangeLayout range = {0, 0, 0, 0, {}, 0};
            range.length = strtoull(nodeLinesChar, &nodeLinesChar, 10);
            range.sequenceCount = strtoull(nodeLinesChar, &nodeLinesChar, 10);
            range.headerBytes = strtoull(nodeLinesChar, &nodeLinesChar, 10);
            nodeHistograms[node].push_back(range);
            nodeTableOffsets[node].push_back(nodeTableOffsets[node].back() + strtoull(nodeLinesChar, &nodeLinesChar, 10));
        }
        nodeLinesChar++;
    }

    if (totalEmptyCount > 0 && MMseqsNode::isMaster()) {
        Debug(Debug::WARNING) << totalEmptyCount << " sequences without residues are skipped\n";
    }

    for (size_t node = 0; node < MMseqsNode::count; node++) {
        std::vector<LengthRangeLayout> merged(globalHistogram.size() + nodeHistograms[node].size());
        std::merge(globalHistogram.begin(), globalHistogram.end(), nodeHistograms[node].begin(), nodeHistograms[node].end(), merged.begin(), LengthRangeLayout::compareByLength);
        globalHistogram.clear();
        for (size_t i = 0; i < merged.size(); i++) {
            if (globalHistogram.empty() == false && globalHistogram.back().length == merged[i].length) {
                globalHistogram.back().sequenceCount += merged[i].sequenceCount;
                globalHistogram.back().headerBytes += merged[i].headerBytes;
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

    size_t key = 0;
    size_t dataSize = 0;
    std::vector<size_t> rangeSizes(globalHistogram.size());
    size_t maxFileSize = 0;
    for (size_t i = 0; i < globalHistogram.size(); i++) {
        globalHistogram[i].startKey = key;
        key += globalHistogram[i].sequenceCount;
        rangeSizes[i] = globalHistogram[i].sequenceCount * (globalHistogram[i].length + 2 + sizeof(uint64_t)) + globalHistogram[i].headerBytes;
        dataSize += rangeSizes[i];
        maxFileSize = std::max(maxFileSize, rangeSizes[i]);
    }
    // binary search the smallest largest file, lengths are never split
    maxFileSize = std::max(maxFileSize, (dataSize + MMseqsNode::count - 1) / MMseqsNode::count);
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
        if (files <= MMseqsNode::count) {
            fittingFileSize = fileSize;
        } else {
            maxFileSize = fileSize + 1;
        }
    }

    std::vector<size_t> dataFileSizes(DATA_FILE_TYPE_COUNT * MMseqsNode::count, 0);
    std::vector<LengthRangeLayout> nodeLengthRanges;
    size_t file = 0;
    size_t fileFill = 0;
    std::string indexData;
    for (size_t i = 0; i < globalHistogram.size(); i++) {
        LengthRangeLayout &range = globalHistogram[i];
        if (fileFill + rangeSizes[i] > maxFileSize) {
            file++;
            fileFill = 0;
        }
        fileFill += rangeSizes[i];
        range.file = file;
        for (size_t fileType = 0; fileType < DATA_FILE_TYPE_COUNT; fileType++) {
            range.offsets[fileType] = dataFileSizes[fileType * MMseqsNode::count + file];
        }
        dataFileSizes[SEQUENCE_DATA * MMseqsNode::count + file] += range.sequenceCount * (range.length + 2);
        dataFileSizes[HEADER_DATA * MMseqsNode::count + file] += range.headerBytes;
        dataFileSizes[HEADER_OFFSETS * MMseqsNode::count + file] += range.sequenceCount * sizeof(uint64_t);
        if (MMseqsNode::isMaster()) {
            indexData += SSTR(range.startKey) + "\t" + SSTR(range.offsets[SEQUENCE_DATA]) + "\t" + SSTR(range.length + 2) + "\t"
                         + SSTR(range.sequenceCount) + "\t" + SSTR(range.file) + "\n";
        }
        if (range.file == MMseqsNode::rank) {
            nodeLengthRanges.push_back(range);
        }
    }

    if (MMseqsNode::isMaster()) {
        std::string fileKeysText;
        size_t fileFirstKey = 0;
        for (size_t i = HEADER_OFFSETS * MMseqsNode::count; i < dataFileSizes.size(); i++) {
            size_t fileKeyCount = dataFileSizes[i] / sizeof(uint64_t);
            fileKeysText += SSTR(fileFirstKey) + "\t" + SSTR(fileKeyCount) + "\n";
            fileFirstKey += fileKeyCount;
        }
        size_t freeSpace = FileUtil::getAvailableSpace(FileUtil::dirName(dataFile).c_str());
        if (freeSpace < dataSize) {
            Debug(Debug::ERROR) << "Not enough free space in " << FileUtil::dirName(dataFile) << " for the sequences of " << dataFile << ": need " << dataSize << " bytes, have " << freeSpace << " bytes\n";
            EXIT(EXIT_FAILURE);
        }
        FileUtil::publishFile(dataFile + ".index", indexData);
        FileUtil::publishFile(dataFile + ".file_keys", fileKeysText);
    }

    // resize early to fail on file size limits
    size_t headerDataSize = dataFileSizes[HEADER_DATA * MMseqsNode::count + MMseqsNode::rank];
    for (size_t fileType = 0; fileType < DATA_FILE_TYPE_COUNT; fileType++) {
        size_t dataBytes = dataFileSizes[fileType * MMseqsNode::count + MMseqsNode::rank];
        size_t truncatedSize = dataBytes + ((fileType == HEADER_OFFSETS) ? sizeof(uint64_t) : 0);
        if (ftruncate(fileno(dataFiles[fileType]), truncatedSize) != 0) {
            int error = errno;
            Debug(Debug::ERROR) << "Cannot resize " << dataFileNames[fileType] << " to " << truncatedSize << " bytes: " << strerror(error) << ". Run on more nodes if the file system limits the file size\n";
            EXIT(EXIT_FAILURE);
        }
        if (fileType == HEADER_OFFSETS) {
            FileUtil::pwriteAll(fileno(dataFiles[fileType]), dataFileNames[fileType].c_str(), (const char *) &headerDataSize, sizeof(uint64_t), dataBytes);
        }
    }

    // one writer per page
    size_t pageSize = Util::getPageSize();
    std::vector<SequenceRun> sentRuns;
    std::vector<SequenceRun> edgeRuns;
    const std::vector<LengthRangeLayout> &sentHistogram = nodeHistograms[MMseqsNode::rank];
    std::vector<size_t> binSentOffsets(isSpooled ? sentHistogram.size() : 0, 0);
    size_t sentSequenceSize = 0;
    size_t edgeSize = 0;
    if (isSpooled) {
        std::vector<size_t> rangeOffsets(globalHistogram.size());
        for (size_t i = 0; i < globalHistogram.size(); i++) {
            rangeOffsets[i] = globalHistogram[i].offsets[SEQUENCE_DATA];
        }
        std::vector<SequenceRun> nodeRuns;
        for (unsigned int node = 0; node < MMseqsNode::count; node++) {
            nodeRuns.clear();
            const std::vector<LengthRangeLayout> &histogram = nodeHistograms[node];
            // node n starts with db.<n> to spread the writes
            std::vector<LengthRangeLayout>::const_iterator firstFileRange = std::lower_bound(globalHistogram.begin(), globalHistogram.end(), node, isBeforeFile);
            size_t firstBin = (firstFileRange == globalHistogram.end()) ? 0 : std::lower_bound(histogram.begin(), histogram.end(), firstFileRange->length, isLongerRange) - histogram.begin();
            for (size_t j = 0; j < histogram.size(); j++) {
                size_t i = (firstBin + j) % histogram.size();
                const LengthRangeLayout &bin = histogram[i];
                size_t range = std::lower_bound(globalHistogram.begin(), globalHistogram.end(), bin.length, isLongerRange) - globalHistogram.begin();
                size_t start = rangeOffsets[range];
                rangeOffsets[range] += bin.sequenceCount * (bin.length + 2);
                if (node == MMseqsNode::rank) {
                    binSentOffsets[i] = sentSequenceSize;
                    sentSequenceSize += bin.sequenceCount * (bin.length + 2);
                }
                if (nodeRuns.empty() == false && nodeRuns.back().file == globalHistogram[range].file && nodeRuns.back().end == start) {
                    nodeRuns.back().end = rangeOffsets[range];
                } else {
                    SequenceRun run = {node, globalHistogram[range].file, start, rangeOffsets[range], 0, 0, 0, (node == MMseqsNode::rank) ? binSentOffsets[i] : 0};
                    nodeRuns.push_back(run);
                }
            }
            size_t nodeEdgeSize = 0;
            for (size_t i = 0; i < nodeRuns.size(); i++) {
                SequenceRun &run = nodeRuns[i];
                run.directStart = run.start;
                run.directEnd = run.end;
                if (run.node != run.file) {
                    run.directStart = std::min((run.start + pageSize - 1) / pageSize * pageSize, run.end);
                    run.directEnd = std::max(run.end / pageSize * pageSize, run.directStart);
                }
                run.edgeOffset = nodeEdgeSize;
                nodeEdgeSize += (run.directStart - run.start) + (run.end - run.directEnd);
                if (node == MMseqsNode::rank) {
                    sentRuns.push_back(run);
                } else if (run.file == MMseqsNode::rank) {
                    edgeRuns.push_back(run);
                }
            }
            if (node == MMseqsNode::rank) {
                edgeSize = nodeEdgeSize;
            }
        }
    }

    size_t seqSize = 0;
    size_t headerSize = 0;
    for (unsigned int file = 0; file < MMseqsNode::count; file++) {
        seqSize += dataFileSizes[SEQUENCE_DATA * MMseqsNode::count + file];
        headerSize += dataFileSizes[HEADER_DATA * MMseqsNode::count + file];
    }
    Debug(Debug::INFO) << "Writing the database" << (par.compressHeaders ? " and compressing the headers" : "") << ": " << key << " sequences of " << globalHistogram.size()
                       << " lengths, " << MMseqsNode::formatBytes(seqSize) << " of sequences and " << MMseqsNode::formatBytes(headerSize) << " of headers in "
                       << MMseqsNode::count << " files\n";

    // receive the compression units of this node
    double compressSeconds = 0;
    double waitSeconds = 0;
    std::string tmpHeaderName = dataFileNames[HEADER_DATA] + ".tmp";
    {
        std::vector<FILE *> exchangeFiles(MMseqsNode::count, NULL);
        std::vector<std::vector<SentLengthRow> > nodeSentRows(MMseqsNode::count);
        std::vector<std::pair<size_t, size_t> > nodeRowRanges(MMseqsNode::count, std::make_pair(0, 0));
        for (size_t node = 0; node < MMseqsNode::count && nodeLengthRanges.empty() == false; node++) {
            const std::vector<LengthRangeLayout> &histogram = nodeHistograms[node];
            size_t firstLength = std::lower_bound(histogram.begin(), histogram.end(), nodeLengthRanges.front().length, isLongerRange) - histogram.begin();
            size_t lastLength = std::lower_bound(histogram.begin(), histogram.end(), nodeLengthRanges.back().length - 1, isLongerRange) - histogram.begin();
            nodeRowRanges[node] = std::make_pair(nodeTableOffsets[node][firstLength], nodeTableOffsets[node][lastLength]);
        }
        std::vector<std::string> sequenceFileNames(MMseqsNode::count);
        for (size_t i = 0; i < sentRuns.size(); i++) {
            sequenceFileNames[sentRuns[i].file] = dataFile + "." + SSTR(sentRuns[i].file);
        }
        // exchange and sequence files are open together, edge files later
        size_t openFiles = 0;
        for (size_t node = 0; node < MMseqsNode::count; node++) {
            openFiles += (nodeRowRanges[node].first != nodeRowRanges[node].second) + (node != MMseqsNode::rank && sequenceFileNames[node].empty() == false);
        }
        size_t edgeFileCount = 0;
        for (size_t i = 0; i < edgeRuns.size(); i++) {
            edgeFileCount += (i == 0 || edgeRuns[i].node != edgeRuns[i - 1].node);
        }
        FileUtil::checkRlimitNoFile(FileUtil::UNCOUNTED_OPEN_FILES + std::max(openFiles + (isSpooled ? spoolHandles.size() : 0), edgeFileCount));
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t node = 0; node < MMseqsNode::count; node++) {
            size_t firstRow = nodeRowRanges[node].first;
            size_t lastRow = nodeRowRanges[node].second;
            if (firstRow == lastRow) {
                continue;
            }
            std::string file = exchange + "." + SSTR(node);
            nodeSentRows[node].resize(lastRow - firstRow);
            // r+ to punch read bytes
            exchangeFiles[node] = FileUtil::openSharedFile(file, "r+");
            FileUtil::preadAll(fileno(exchangeFiles[node]), file.c_str(), (char *) nodeSentRows[node].data(),
                               nodeSentRows[node].size() * sizeof(SentLengthRow), tableOffsets[node] + firstRow * sizeof(SentLengthRow));
            SORT_SERIAL(nodeSentRows[node].begin(), nodeSentRows[node].end(), SentLengthRow::compareByFlush);
        }

        // one reader per flush and data file type
        std::vector<std::vector<MMseqsNode::ExchangeReader> > readers(DATA_FILE_TYPE_COUNT);
        std::vector<std::vector<std::vector<std::pair<size_t, size_t> > > > readerLengthOffsets(DATA_FILE_TYPE_COUNT);
        std::vector<std::pair<size_t, size_t> > rowHeaderStarts;
        size_t receivedRowCount = 0;
        size_t ownSize = 0;
        for (size_t node = 0; node < MMseqsNode::count; node++) {
            const std::vector<SentLengthRow> &rows = nodeSentRows[node];
            for (size_t i = 0; i < rows.size(); i++) {
                LengthRangeLayout &start = *std::lower_bound(nodeLengthRanges.begin(), nodeLengthRanges.end(), rows[i].length, isLongerRange);
                bool isFlushStart = i == 0 || rows[i - 1].flush != rows[i].flush;
                for (size_t fileType = isSpooled ? HEADER_DATA : SEQUENCE_DATA; fileType < DATA_FILE_TYPE_COUNT; fileType++) {
                    if (isFlushStart) {
                        MMseqsNode::ExchangeReader reader = { exchangeFiles[node], exchange + "." + SSTR(node), rows[i].starts[fileType], rows[i].ends[fileType],
                                                               std::vector<char>(), 0, 0, 0, 0, NULL, rows[i].starts[fileType], std::vector<char>(), 0, 0, { 0, 0 } };
                        readers[fileType].push_back(reader);
                        readerLengthOffsets[fileType].push_back(std::vector<std::pair<size_t, size_t> >());
                    }
                    readers[fileType].back().end = rows[i].ends[fileType];
                    readerLengthOffsets[fileType].back().push_back(std::make_pair(rows[i].length, start.offsets[fileType]));
                    ownSize += (node == MMseqsNode::rank) ? rows[i].ends[fileType] - rows[i].starts[fileType] : 0;
                }
                rowHeaderStarts.push_back(std::make_pair(start.offsets[HEADER_OFFSETS], start.offsets[HEADER_DATA]));
                start.offsets[SEQUENCE_DATA] += rows[i].sequenceCount * (rows[i].length + 2);
                start.offsets[HEADER_DATA] += rows[i].headerBytes;
                start.offsets[HEADER_OFFSETS] += rows[i].sequenceCount * sizeof(uint64_t);
            }
            receivedRowCount += rows.size();
            std::vector<SentLengthRow>().swap(nodeSentRows[node]);
        }

        // read the spool in the order of the receiving nodes
        SORT_SERIAL(sentRows.begin(), sentRows.end(), SentLengthRow::compareByFlush);
        for (size_t i = 0; i < sentRows.size(); i++) {
            size_t &sentOffset = binSentOffsets[std::lower_bound(sentHistogram.begin(), sentHistogram.end(), sentRows[i].length, isLongerRange) - sentHistogram.begin()];
            // a reader only goes forward, sent sequences wrap around in a flush
            if (i == 0 || sentRows[i - 1].flush != sentRows[i].flush || sentOffset < readerLengthOffsets[SEQUENCE_DATA].back().back().second) {
                MMseqsNode::ExchangeReader reader = { spoolHandles[sentRows[i].spool], spoolFiles[sentRows[i].spool], sentRows[i].starts[SEQUENCE_DATA], sentRows[i].ends[SEQUENCE_DATA],
                                                       std::vector<char>(), 0, 0, 0, 0, NULL, sentRows[i].starts[SEQUENCE_DATA], std::vector<char>(), 0, 0, { 0, 0 } };
                readers[SEQUENCE_DATA].push_back(reader);
                readerLengthOffsets[SEQUENCE_DATA].push_back(std::vector<std::pair<size_t, size_t> >());
            }
            readers[SEQUENCE_DATA].back().end = sentRows[i].ends[SEQUENCE_DATA];
            readerLengthOffsets[SEQUENCE_DATA].back().push_back(std::make_pair(sentRows[i].length, sentOffset));
            sentOffset += sentRows[i].sequenceCount * (sentRows[i].length + 2);
        }
        receivedRowCount += sentRows.size();
        std::vector<SentLengthRow>().swap(sentRows);

        MMseqsNode::addSentExchangeBytes(exchangeBytes, exchangeBytes - ownSize);
        SORT_SERIAL(rowHeaderStarts.begin(), rowHeaderStarts.end());

        // half for reader buffers, an eighth for writes
        size_t rowSize = sizeof(SentLengthRow) + (DATA_FILE_TYPE_COUNT + 1) * sizeof(std::pair<size_t, size_t>);
        size_t usableMemory = static_cast<size_t>(memoryLimit * 0.95);
        if (receivedRowCount * rowSize >= usableMemory) {
            Debug(Debug::ERROR) << "Not enough memory for the length table of " << receivedRowCount << " rows: need more than " << receivedRowCount * rowSize << " bytes, have " << usableMemory << " bytes. Run on more nodes or with more memory\n";
            EXIT(EXIT_FAILURE);
        }
        size_t receiveMemory = usableMemory - receivedRowCount * rowSize;
        size_t readerBufferSize = receiveMemory / 2;
        size_t writeBufferSize = receiveMemory / 8;
        size_t frameSize = 1024 * 1024;
        if (par.compressHeaders && writeBufferSize < std::min(frameSize, headerDataSize)) {
            Debug(Debug::ERROR) << "Not enough memory to compress the headers. The write buffer needs " << std::min(frameSize, headerDataSize)
                                << " bytes, it has " << writeBufferSize << " bytes. Increase --split-memory-limit\n";
            EXIT(EXIT_FAILURE);
        }
        size_t threadWriteSize = std::max((size_t) 1, writeBufferSize / par.threads);
        BatchWriter batchWriter(writeBufferSize, par.threads, fileno(dataFiles[SEQUENCE_DATA]));

        char *writeBuffer = NULL;
        if (readers[SEQUENCE_DATA].empty() == false || readers[HEADER_DATA].empty() == false || par.compressHeaders) {
            writeBuffer = new(std::nothrow) char[writeBufferSize + MAX_UNIT_SIZE];
            Util::checkAllocation(writeBuffer, "Can not allocate write buffer memory in createdb");
        }

        size_t maxCompressedSize = ZSTD_compressBound(frameSize);
        FILE *tmpHeaderFile = NULL;
        char *compressedFrames = NULL;
        std::vector<uint32_t> seekTable;
        size_t compressedBytes = 0;
        if (par.compressHeaders) {
            tmpHeaderFile = FileUtil::openAndDelete(tmpHeaderName.c_str(), "w");
            compressedFrames = new(std::nothrow) char[((writeBufferSize + MAX_UNIT_SIZE) / frameSize + 1) * maxCompressedSize];
            Util::checkAllocation(compressedFrames, "Can not allocate frame memory in createdb");
        }

        std::vector<int> sequenceFds(MMseqsNode::count, -1);
        std::string edgeFile = edges + "." + SSTR(MMseqsNode::rank);
        FILE *edgeHandle = isSpooled ? FileUtil::openAndDelete(edgeFile.c_str(), "w") : NULL;
        for (size_t file = 0; file < MMseqsNode::count; file++) {
            if (sequenceFileNames[file].empty()) {
                continue;
            }
            // write only, NFS may read partial pages of files open for reading
            sequenceFds[file] = (file == MMseqsNode::rank) ? fileno(dataFiles[SEQUENCE_DATA]) : FileUtil::openSharedFd(sequenceFileNames[file], O_WRONLY);
        }

        std::vector<std::pair<size_t, size_t> > compressionUnits;
        std::vector<std::pair<size_t, size_t> > writes;
        size_t outputSize = 0;
        for (size_t fileType = 0; fileType < DATA_FILE_TYPE_COUNT; fileType++) {
            outputSize += (isSpooled && fileType == SEQUENCE_DATA) ? sentSequenceSize : dataFileSizes[fileType * MMseqsNode::count + MMseqsNode::rank];
        }
        MMseqsNode::Progress writeProgress;
        size_t writtenPercent = 0;
        std::atomic<size_t> writeTotal(outputSize);
        batchWriter.setReport([&](size_t writtenBytes) {
            size_t percent = std::min(writtenBytes, writeTotal.load()) * 100 / std::max(writeTotal.load(), (size_t) 1);
            MMseqsNode::printProgress(writeProgress, writtenPercent, percent, 100);
            writtenPercent = std::max(writtenPercent, percent);
        }, 15);
        MMseqsNode::addPhaseTime(phaseValues, "preparing the writes", partTimer);
        for (size_t fileType = 0; fileType < DATA_FILE_TYPE_COUNT; fileType++) {
            bool isCompressedHeader = par.compressHeaders && fileType == HEADER_DATA;
            for (size_t writeBufferBegin = 0; writeBufferBegin != SIZE_MAX; ) {
                compressionUnits.clear();
                size_t nextOffset = MMseqsNode::readExchangeCompressionUnits(readers[fileType], readerLengthOffsets[fileType], readerBufferSize, MAX_UNIT_SIZE,
                                                                             writeBufferBegin, writeBufferBegin + writeBufferSize, writeBuffer, isCompressedHeader ? NULL : &compressionUnits, exchange);
                if (fileType == HEADER_OFFSETS) {
#pragma omp parallel for schedule(dynamic, 1)
                    for (size_t i = 0; i < compressionUnits.size(); i++) {
                        std::pair<size_t, size_t> unitStart = std::make_pair(compressionUnits[i].first, SIZE_MAX);
                        uint64_t headerStart = (std::upper_bound(rowHeaderStarts.begin(), rowHeaderStarts.end(), unitStart) - 1)->second;
                        uint64_t *headerOffsets = (uint64_t *) (writeBuffer + (compressionUnits[i].first - writeBufferBegin));
                        for (size_t j = 0; j < compressionUnits[i].second / sizeof(uint64_t); j++) {
                            headerOffsets[j] += headerStart;
                        }
                    }
                }
                writes.clear();
                if (isCompressedHeader) {
                    Timer compressTimer;
                    size_t writeBufferEnd = std::min(nextOffset, headerDataSize);
                    // carry the last partial frame to the next write buffer
                    size_t frameEnd = (writeBufferEnd == headerDataSize) ? writeBufferEnd : writeBufferEnd - writeBufferEnd % frameSize;
                    size_t frameCount = (frameEnd - writeBufferBegin + frameSize - 1) / frameSize;
                    size_t framesPerTask = std::max((size_t) 1, (frameCount + par.threads - 1) / par.threads);
                    size_t taskCount = (frameCount + framesPerTask - 1) / framesPerTask;
                    size_t firstFrame = seekTable.size() / 2;
                    seekTable.resize(seekTable.size() + 2 * frameCount);
                    std::vector<size_t> frameTaskOffsets(taskCount + 1, 0);
#pragma omp parallel
                    {
                        ZSTD_CCtx *cctx = ZSTD_createCCtx();
                        if (cctx == NULL) {
                            Debug(Debug::ERROR) << "ZSTD_createCCtx() error\n";
                            EXIT(EXIT_FAILURE);
                        }
#pragma omp for schedule(dynamic, 1)
                        for (size_t task = 0; task < taskCount; task++) {
                            for (size_t frame = task * framesPerTask; frame < std::min(frameCount, (task + 1) * framesPerTask); frame++) {
                                size_t size = std::min(frameSize, frameEnd - writeBufferBegin - frame * frameSize);
                                char *compressedFrame = compressedFrames + task * framesPerTask * maxCompressedSize + frameTaskOffsets[task + 1];
                                size_t compressedSize = ZSTD_compressCCtx(cctx, compressedFrame, maxCompressedSize, writeBuffer + frame * frameSize, size, 3);
                                if (ZSTD_isError(compressedSize)) {
                                    Debug(Debug::ERROR) << "Cannot compress headers: " << ZSTD_getErrorName(compressedSize) << "\n";
                                    EXIT(EXIT_FAILURE);
                                }
                                seekTable[2 * (firstFrame + frame)] = compressedSize;
                                seekTable[2 * (firstFrame + frame) + 1] = size;
                                frameTaskOffsets[task + 1] += compressedSize;
                            }
                        }
                        ZSTD_freeCCtx(cctx);
                    }
                    for (size_t task = 0; task < taskCount; task++) {
                        frameTaskOffsets[task + 1] += frameTaskOffsets[task];
                    }
#pragma omp parallel for schedule(dynamic, 1)
                    for (size_t task = 0; task < taskCount; task++) {
                        batchWriter.write(fileno(tmpHeaderFile), tmpHeaderName.c_str(), compressedFrames + task * framesPerTask * maxCompressedSize,
                                          frameTaskOffsets[task + 1] - frameTaskOffsets[task], compressedBytes + frameTaskOffsets[task]);
                    }
                    compressedBytes += frameTaskOffsets.back();
                    writeTotal += frameTaskOffsets.back();
                    writeTotal -= frameEnd - writeBufferBegin;
                    memmove(writeBuffer, writeBuffer + (frameEnd - writeBufferBegin), writeBufferEnd - frameEnd);
                    writeBufferBegin = (frameEnd == headerDataSize) ? SIZE_MAX : frameEnd;
                    compressSeconds += compressTimer.getTimediff();
                } else {
                    SORT_SERIAL(compressionUnits.begin(), compressionUnits.end());
                    for (size_t i = 0; i < compressionUnits.size(); i++) {
                        if (writes.empty() == false && writes.back().first + writes.back().second == compressionUnits[i].first
                            && writes.back().second + compressionUnits[i].second <= threadWriteSize) {
                            writes.back().second += compressionUnits[i].second;
                        } else {
                            writes.push_back(compressionUnits[i]);
                        }
                    }
#pragma omp parallel for schedule(dynamic, 1)
                    for (size_t i = 0; i < writes.size(); i++) {
                        const char *data = writeBuffer + (writes[i].first - writeBufferBegin);
                        if (isSpooled == false || fileType != SEQUENCE_DATA) {
                            batchWriter.write(fileno(dataFiles[fileType]), dataFileNames[fileType].c_str(), data, writes[i].second, writes[i].first);
                            continue;
                        }
                        // whole pages to db.<file>, partial pages to the edge file
                        for (size_t pos = writes[i].first, end = pos + writes[i].second; pos < end; ) {
                            const SequenceRun &run = *(std::upper_bound(sentRuns.begin(), sentRuns.end(), pos, isBeforeRun) - 1);
                            size_t from = run.start + (pos - run.sentOffset);
                            size_t to = std::min(run.end, run.start + (end - run.sentOffset));
                            const char *fromData = data + (pos - writes[i].first);
                            size_t headEnd = std::min(to, run.directStart);
                            size_t directStart = std::max(from, run.directStart);
                            size_t directEnd = std::min(to, run.directEnd);
                            size_t tailStart = std::max(from, run.directEnd);
                            if (from < headEnd) {
                                batchWriter.write(fileno(edgeHandle), edgeFile.c_str(), fromData, headEnd - from, run.edgeOffset + (from - run.start));
                            }
                            if (directStart < directEnd) {
                                batchWriter.write(sequenceFds[run.file], sequenceFileNames[run.file].c_str(), fromData + (directStart - from), directEnd - directStart, directStart);
                            }
                            if (tailStart < to) {
                                batchWriter.write(fileno(edgeHandle), edgeFile.c_str(), fromData + (tailStart - from), to - tailStart, run.edgeOffset + (run.directStart - run.start) + (tailStart - run.directEnd));
                            }
                            pos += to - from;
                        }
                    }
                    writeBufferBegin = nextOffset;
                }
            }
            MMseqsNode::addPhaseTime(phaseValues, dataFileWritePhases[fileType], partTimer);
        }

        batchWriter.waitWrites();
        MMseqsNode::addPhaseTime(phaseValues, "waiting for the writes", partTimer);
        batchWriter.setReport(NULL, 0);
        MMseqsNode::printProgress(writeProgress, writtenPercent, 100, 100);
        Util::releasePages(writeBuffer, writeBufferSize + MAX_UNIT_SIZE);
        delete[] writeBuffer;
        MMseqsNode::closeExchangeFiles(exchangeFiles, exchange);

        if (isSpooled) {
            FileUtil::closeSharedFile(edgeHandle, edgeFile);
            for (size_t i = 0; i < spoolHandles.size(); i++) {
                if (fclose(spoolHandles[i]) != 0) {
                    Debug(Debug::ERROR) << "Cannot close " << spoolFiles[i] << "\n";
                    EXIT(EXIT_FAILURE);
                }
            }
            MMseqsNode::addSentExchangeBytes(edgeSize, edgeSize);
            Timer waitTimer;
            MMseqsNode::barrier(edges + ".index");
            waitSeconds = waitTimer.getTimediff();
            MMseqsNode::addPhaseSeconds(phaseValues, "waiting for the other nodes to write the shared pages", waitSeconds);
            // close after all nodes wrote, fsync stalls their writes
            for (unsigned int file = 0; file < MMseqsNode::count; file++) {
                if (sequenceFds[file] != -1 && file != MMseqsNode::rank) {
                    FileUtil::closeSharedFd(sequenceFds[file], sequenceFileNames[file]);
                }
            }
            MMseqsNode::addPhaseSeconds(phaseValues, "closing the files shared with other nodes", partTimer.getTimediff() - waitSeconds);
            partTimer.reset();
            FileUtil::removeSharedFile(exchangeFile);

            // write the partial pages of other nodes
            size_t chunkSize = std::max(2 * pageSize, writeBufferSize / par.threads);
            std::vector<size_t> chunkOffsets(1, 0);
            std::vector<FILE *> edgeFiles(MMseqsNode::count, NULL);
            for (size_t i = 0; i < edgeRuns.size(); i++) {
                const SequenceRun &first = edgeRuns[chunkOffsets.back()];
                if (i + 1 == edgeRuns.size() || edgeRuns[i + 1].node != first.node || edgeRuns[i + 1].edgeOffset - first.edgeOffset >= chunkSize) {
                    chunkOffsets.push_back(i + 1);
                }
                if (edgeFiles[edgeRuns[i].node] == NULL) {
                    edgeFiles[edgeRuns[i].node] = FileUtil::openSharedFile(edges + "." + SSTR(edgeRuns[i].node), "r");
                }
            }
            size_t chunkCount = chunkOffsets.size() - 1;
#pragma omp parallel
            {
                std::vector<char> edgeBuffer;
#pragma omp for schedule(dynamic, 1)
                for (size_t chunk = 0; chunk < chunkCount; chunk++) {
                    const SequenceRun &first = edgeRuns[chunkOffsets[chunk]];
                    const SequenceRun &last = edgeRuns[chunkOffsets[chunk + 1] - 1];
                    size_t size = last.edgeOffset + (last.directStart - last.start) + (last.end - last.directEnd) - first.edgeOffset;
                    edgeBuffer.resize(size);
                    FileUtil::preadAll(fileno(edgeFiles[first.node]), (edges + "." + SSTR(first.node)).c_str(), edgeBuffer.data(), size, first.edgeOffset);
                    for (size_t i = chunkOffsets[chunk]; i < chunkOffsets[chunk + 1]; i++) {
                        const SequenceRun &run = edgeRuns[i];
                        const char *data = edgeBuffer.data() + (run.edgeOffset - first.edgeOffset);
                        FileUtil::pwriteAll(fileno(dataFiles[SEQUENCE_DATA]), dataFileNames[SEQUENCE_DATA].c_str(), data, run.directStart - run.start, run.start);
                        FileUtil::pwriteAll(fileno(dataFiles[SEQUENCE_DATA]), dataFileNames[SEQUENCE_DATA].c_str(), data + (run.directStart - run.start), run.end - run.directEnd, run.directEnd);
                    }
                }
            }
            MMseqsNode::closeExchangeFiles(edgeFiles, edges);
            MMseqsNode::addPhaseTime(phaseValues, "writing the partial pages", partTimer);
        }

        if (par.compressHeaders) {
            delete[] compressedFrames;
            uint32_t skippableHeader[2] = {ZSTD_MAGIC_SKIPPABLE_START | 0xE, static_cast<uint32_t>(seekTable.size() * sizeof(uint32_t) + ZSTD_seekTableFooterSize)};
            uint32_t footerFrames = seekTable.size() / 2;
            char footerDescriptor = 0;
            uint32_t footerMagic = ZSTD_SEEKABLE_MAGICNUMBER;
            if (fseeko(tmpHeaderFile, compressedBytes, SEEK_SET) != 0
                || fwrite(skippableHeader, sizeof(uint32_t), 2, tmpHeaderFile) != 2
                || fwrite(seekTable.data(), sizeof(uint32_t), seekTable.size(), tmpHeaderFile) != seekTable.size()
                || fwrite(&footerFrames, sizeof(uint32_t), 1, tmpHeaderFile) != 1
                || fwrite(&footerDescriptor, sizeof(char), 1, tmpHeaderFile) != 1
                || fwrite(&footerMagic, sizeof(uint32_t), 1, tmpHeaderFile) != 1) {
                Debug(Debug::ERROR) << "Can not write to data file " << tmpHeaderName << "\n";
                EXIT(EXIT_FAILURE);
            }
            FileUtil::closeSharedFile(tmpHeaderFile, tmpHeaderName);
        }
    }

#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < DATA_FILE_TYPE_COUNT; i++) {
        FileUtil::closeSharedFile(dataFiles[i], dataFileNames[i]);
    }
    MMseqsNode::addPhaseTime(phaseValues, "closing the sequence files", partTimer);

    if (par.compressHeaders) {
        FileUtil::move(tmpHeaderName.c_str(), dataFileNames[HEADER_DATA].c_str());
        MMseqsNode::addPhaseSeconds(phaseValues, "compressing headers", compressSeconds);
    }
    MMseqsNode::addPhaseSeconds(phaseValues, "writing sequences", timer.getTimediff() - compressSeconds - waitSeconds);
    std::vector<std::string> exchanges;
    exchanges.push_back(exchange);
    if (isSpooled) {
        exchanges.push_back(edges);
    }
    MMseqsNode::removeExchanges(dataFile, exchanges.back(), exchanges, phaseValues);
    MMseqsNode::writeNodeLog(dataFile);

    if (MMseqsNode::isMaster()) {
        FileUtil::removeSharedFile(dataFile + ".local_tmp");
        std::string sourceData;
        for (size_t i = 0; i < filenames.size(); i++) {
            sourceData += SSTR(i) + "\t" + FileUtil::baseName(filenames[i]) + "\n";
        }
        FileUtil::publishFile(dataFile + ".source", sourceData);
        int headerDbType = DBReader<DBKeyType>::setExtendedDbtype(Parameters::DBTYPE_GENERIC_DB, Parameters::DBTYPE_EXTENDED_LINFINITY);
        DBWriter::writeDbtypeFile((dataFile + "_h").c_str(), headerDbType, par.compressHeaders);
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
    
    // one rank checks the input files
    if (par.createdbMode != Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH || MMseqsNode::isMaster()) {
        for (size_t i = 0; i < filenames.size(); i++) {
            if (FileUtil::directoryExists(filenames[i].c_str()) == true) {
                Debug(Debug::ERROR) << "File " << filenames[i] << " is a directory\n";
                EXIT(EXIT_FAILURE);
            }
        }
    }

    bool dbInput = false;
    if (FileUtil::fileExists(par.db1dbtype.c_str()) == true) {
        if (filenames.size() > 1) {
            Debug(Debug::ERROR) << "Only one database can be used with database input\n";
            EXIT(EXIT_FAILURE);
        }
        if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH) {
            Debug(Debug::ERROR) << "Database input cannot be combined with --createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH << "\n";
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
        subMat = new NucleotideMatrix(par.scoringMatrixFile.values.nucleotide().c_str(), 2.0, -0.0f);
    } else if(par.dbType == 1) {
        dbType = Parameters::DBTYPE_AMINO_ACIDS;
        subMat = new SubstitutionMatrix(par.scoringMatrixFile.values.aminoacid().c_str(), 2.0, -0.0f);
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

    if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH && sizeof(DBKeyType) < sizeof(uint64_t)) {
        Debug(Debug::ERROR) << "--createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH << " needs 64-bit IDs. Compile MMseqs2 with -DMMSEQS_INT64_IDS=1\n";
        EXIT(EXIT_FAILURE);
    }

    if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH && par.filenames[0] == "stdin") {
        Debug(Debug::ERROR) << "Stdin input cannot be combined with --createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH << "\n";
        EXIT(EXIT_FAILURE);
    }

    if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_SOFT && par.filenames[0] == "stdin") {
        Debug(Debug::WARNING) << "Stdin input cannot be combined with --createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_SOFT << "\n";
        Debug(Debug::WARNING) << "We recompute with --createdb-mode 1\n";
        par.createdbMode = Parameters::SEQUENCE_SPLIT_MODE_HARD;
    }

    if ((par.maskMode == 1 || par.maskNrepeats > 0) && par.createdbMode != Parameters::SEQUENCE_SPLIT_MODE_GPU) {
        if (MMseqsNode::isMaster()) {
            Debug(Debug::WARNING) << "Masking can only be used with --createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_GPU << "\n";
            Debug(Debug::WARNING) << "We recompute with --mask 0 or --mask-n-repeat 0\n";
        }
        par.maskMode = false;
        par.maskNrepeats = 0;
    }

    const unsigned int shuffleSplits = par.shuffleDatabase ? 32 : 1;
    if ((par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_SOFT || par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH
         || par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_LENGTH_DESCENDING) && par.compressed) {
        if (MMseqsNode::isMaster()) {
            Debug(Debug::WARNING) << "Compressed database cannot be combined with --createdb-mode " << par.createdbMode << "\n";
            Debug(Debug::WARNING) << "We recompute with --compressed 0\n";
        }
        par.compressed = 0;
    }

    if ((par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_SOFT || par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_GPU) && par.parallelRead) {
        Debug(Debug::WARNING) << "Parallel read cannot be combined with --createdb-mode " << par.createdbMode << "\n";
        Debug(Debug::WARNING) << "We recompute with --parallel-read 0\n";
        par.parallelRead = 0;
    }

    if (par.createdbMode != Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH) {
        if (par.PARAM_COMPRESS_HEADERS.wasSet && par.compressHeaders) {
            Debug(Debug::WARNING) << "Header compression can only be used with --createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH << "\n";
            Debug(Debug::WARNING) << "We recompute with --compress-headers 0\n";
        }
        par.compressHeaders = 0;
    }

    if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH && par.identifierOffset != 0) {
        if (MMseqsNode::isMaster()) {
            Debug(Debug::WARNING) << "Identifier offset cannot be combined with --createdb-mode " << par.createdbMode << "\n";
            Debug(Debug::WARNING) << "We recompute with --id-offset 0\n";
        }
        par.identifierOffset = 0;
    }

    if (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH && par.parallelRead) {
        if (MMseqsNode::isMaster()) {
            Debug(Debug::WARNING) << "Parallel read cannot be combined with --createdb-mode " << par.createdbMode << "\n";
            Debug(Debug::WARNING) << "We recompute with --parallel-read 0\n";
        }
        par.parallelRead = 0;
    }

    if(par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH) {
        delete subMat;
        return createdbLinfinity(par, filenames, dataFile, dbType);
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

    bool parallelRead = par.parallelRead == true
                        && (par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_HARD || par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_LENGTH_DESCENDING)
                        && dbInput == false && par.compressed == 0 && par.threads > 1 && filenames.size() >= 2;
    if (parallelRead) {
        for (size_t i = 0; i < filenames.size(); i++) {
            struct stat st;
            if (filenames[i] == "stdin" || stat(filenames[i].c_str(), &st) != 0 || S_ISREG(st.st_mode) == false) {
                parallelRead = false;
                break;
            }
        }
    }

    redoComputation:
    FILE *source = fopen(sourceFile.c_str(), "w");
    if (source == NULL) {
        Debug(Debug::ERROR) << "Cannot open " << sourceFile << " for writing\n";
        EXIT(EXIT_FAILURE);
    }
    DBWriter hdrWriter(hdrDataFile.c_str(), hdrIndexFile.c_str(), shuffleSplits, par.compressed, Parameters::DBTYPE_GENERIC_DB);
    DBWriter seqWriter(dataFile.c_str(), indexFile.c_str(), shuffleSplits, par.compressed, (dbType == -1) ? Parameters::DBTYPE_OMIT_FILE : dbType );
    if (parallelRead == false) {
        hdrWriter.open();
        seqWriter.open();
    }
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
    std::vector<std::pair<std::vector<char>, std::string>> batchEntries(BATCH_SIZE);
    size_t batchPos = 0;
    if (parallelRead) {
        entries_num = writeFilesInParallel(filenames, source, dataFile, indexFile, sourceLookup, shuffleSplits, par.identifierOffset, dbType,
                                           isNuclCnt, sampleCount, par.threads, Util::computeMemory(par.splitMemoryLimit));
    }
    for (size_t fileIdx = 0; parallelRead == false && fileIdx < fileCount; fileIdx++) {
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
        if (parallelRead == false) {
            hdrWriter.close(true, false);
            seqWriter.close(true, false);
        }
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
                lengthOrder[i] = std::make_pair(seqReader.getEntryLen(i), i);
            }
            SORT_PARALLEL(lengthOrder.begin(), lengthOrder.end(), compareByLengthDescending);
            std::vector<unsigned int> sortedLookup(lengthOrder.size());
#pragma omp parallel for schedule(static) num_threads(par.threads)
            for (size_t i = 0; i < lengthOrder.size(); i++) {
                sortedLookup[i] = sourceLookup[0][lengthOrder[i].second];
            }
            sourceLookup[0].swap(sortedLookup);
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
