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
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>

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
            size_t bufferStart = 0;
            size_t fileOffset = outOffsets[chunkOrder[0]];
            size_t writePos = 0;
            for (size_t i = 0; i < chunkOrder.size(); i++) {
                size_t id = chunkOrder[i];
                if (outOffsets[id] != fileOffset + writePos - bufferStart) {
                    FileUtil::pwriteAll(fileno(dataOut), dataFileTmp.c_str(), writeBuffer.data() + bufferStart, writePos - bufferStart, fileOffset);
                    bufferStart = writePos;
                    fileOffset = outOffsets[id];
                }
                memcpy(writeBuffer.data() + writePos, readBuffer.data() + index[id].offset - readOffset, index[id].length);
                writePos += index[id].length;
            }
            FileUtil::pwriteAll(fileno(dataOut), dataFileTmp.c_str(), writeBuffer.data() + bufferStart, writePos - bufferStart, fileOffset);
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

// count bytes per split, then write at the final offsets
static DBKeyType writeFilesInParallel(Parameters &par, const std::vector<std::string> &filenames, const std::string &dataFile,
                                      std::vector<unsigned int> *sourceLookup, size_t shuffleSplits, size_t &isNuclCnt, size_t &sampleCount) {
    const size_t fileCount = filenames.size();
    const int threads = std::min(par.threads, static_cast<int>(fileCount));
    const std::string dataFiles[2] = {dataFile, dataFile + "_h"};
    std::vector<size_t> entryCount(fileCount, 0);
    std::vector<std::vector<size_t>> noIdentifier(fileCount);
    std::vector<char> isNucleotide(fileCount * 10, 0);
    // bytes per (file, data type, split), then their write offsets
    std::vector<size_t> splitOffsets(fileCount * 2 * shuffleSplits, 0);
    std::vector<size_t> fileStart(fileCount + 1, 0);
    size_t *entryLength[2] = {NULL, NULL};
    FILE *dataOut[2] = {NULL, NULL};
    size_t bufferSize = std::min(static_cast<size_t>(1024 * 1024), Util::computeMemory(par.splitMemoryLimit) / (threads * 2 * shuffleSplits));
    Debug::Progress progress(2 * fileCount);
    for (size_t pass = 0; pass < 2; pass++) {
        if (pass == 1) {
            for (size_t fileIdx = 0; fileIdx < fileCount; fileIdx++) {
                for (size_t i = 0; i < noIdentifier[fileIdx].size(); i++) {
                    Debug(Debug::WARNING) << "Cannot extract identifier from entry " << noIdentifier[fileIdx][i] << "\n";
                }
                if (entryCount[fileIdx] == 0) {
                    Debug(Debug::WARNING) << "File " << FileUtil::baseName(filenames[fileIdx]) << " is empty or invalid and was ignored\n";
                }
                for (size_t i = 0; sampleCount < 10 && i < std::min(entryCount[fileIdx], static_cast<size_t>(10)); i++) {
                    isNuclCnt += isNucleotide[fileIdx * 10 + i];
                    sampleCount++;
                }
                fileStart[fileIdx + 1] = fileStart[fileIdx] + entryCount[fileIdx];
            }
            for (size_t type = 0; type < 2; type++) {
                size_t offset = 0;
                for (size_t split = 0; split < shuffleSplits; split++) {
                    for (size_t fileIdx = 0; fileIdx < fileCount; fileIdx++) {
                        size_t fileSplit = (split + shuffleSplits - (par.identifierOffset + fileStart[fileIdx]) % shuffleSplits) % shuffleSplits;
                        size_t bytes = splitOffsets[(fileIdx * 2 + type) * shuffleSplits + fileSplit];
                        splitOffsets[(fileIdx * 2 + type) * shuffleSplits + fileSplit] = offset;
                        offset += bytes;
                        if (type == 0) {
                            sourceLookup[split].insert(sourceLookup[split].end(), (entryCount[fileIdx] + shuffleSplits - 1 - fileSplit) / shuffleSplits, fileIdx);
                        }
                    }
                }
                entryLength[type] = new(std::nothrow) size_t[fileStart[fileCount]];
                Util::checkAllocation(entryLength[type], "Can not allocate entryLength memory in writeFilesInParallel");
                for (size_t i = 0; i < shuffleSplits; i++) {
                    std::string splitFile = dataFiles[type] + "." + SSTR(i);
                    if (FileUtil::fileExists(splitFile.c_str())) {
                        FileUtil::remove(splitFile.c_str());
                    }
                }
                dataOut[type] = FileUtil::openAndDelete(dataFiles[type].c_str(), "w");
            }
        }
#pragma omp parallel num_threads(threads)
        {
            std::string header;
            header.reserve(1024);
            std::vector<std::string> buffers(2 * shuffleSplits);
            if (pass == 1) {
                for (size_t i = 0; i < buffers.size(); i++) {
                    buffers[i].reserve(bufferSize);
                }
            }
#pragma omp for schedule(dynamic, 1)
            for (size_t fileIdx = 0; fileIdx < fileCount; fileIdx++) {
                progress.updateProgress();
                size_t *offsets = &splitOffsets[fileIdx * 2 * shuffleSplits];
                KSeqWrapper *kseq = KSeqFactory(filenames[fileIdx].c_str());
                size_t entry = 0;
                while (kseq->ReadEntry()) {
                    const KSeqWrapper::KSeqEntry &e = kseq->entry;
                    if (e.name.l == 0) {
                        Debug(Debug::ERROR) << "Fasta entry " << entry << " is invalid\n";
                        EXIT(EXIT_FAILURE);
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
                    for (size_t type = 0; type < 2; type++) {
                        size_t size = length[type] + 2;
                        size_t &offset = offsets[type * shuffleSplits + entry % shuffleSplits];
                        if (pass == 0) {
                            offset += size;
                            continue;
                        }
                        entryLength[type][fileStart[fileIdx] + entry] = size;
                        std::string &buffer = buffers[type * shuffleSplits + entry % shuffleSplits];
                        if (buffer.size() + size > bufferSize) {
                            FileUtil::pwriteAll(fileno(dataOut[type]), dataFiles[type].c_str(), buffer.data(), buffer.size(), offset);
                            offset += buffer.size();
                            buffer.clear();
                        }
                        if (size > bufferSize) {
                            FileUtil::pwriteAll(fileno(dataOut[type]), dataFiles[type].c_str(), data[type], length[type], offset);
                            offset += length[type];
                        } else {
                            buffer.append(data[type], length[type]);
                        }
                        buffer.append("\n\0", 2);
                    }
                    header.clear();
                    entry++;
                }
                entryCount[fileIdx] = entry;
                if (pass == 1) {
                    for (size_t i = 0; i < buffers.size(); i++) {
                        size_t type = i / shuffleSplits;
                        FileUtil::pwriteAll(fileno(dataOut[type]), dataFiles[type].c_str(), buffers[i].data(), buffers[i].size(), offsets[i]);
                        buffers[i].clear();
                    }
                }
                delete kseq;
            }
        }
    }

    const size_t entries = fileStart[fileCount];
    char buffer[1024];
    for (size_t type = 0; type < 2; type++) {
        std::string indexFile = dataFiles[type] + ".index";
        FILE *indexOut = FileUtil::openAndDelete(indexFile.c_str(), "w");
        size_t offset = 0;
        for (size_t split = 0; split < shuffleSplits; split++) {
            for (size_t id = (split + shuffleSplits - par.identifierOffset % shuffleSplits) % shuffleSplits; id < entries; id += shuffleSplits) {
                size_t len = DBWriter::indexToBuffer(buffer, par.identifierOffset + id, offset, entryLength[type][id]);
                if (fwrite(buffer, sizeof(char), len, indexOut) != len) {
                    Debug(Debug::ERROR) << "Cannot write to index file " << indexFile << "\n";
                    EXIT(EXIT_FAILURE);
                }
                offset += entryLength[type][id];
            }
        }
        if (fclose(indexOut) != 0 || fclose(dataOut[type]) != 0) {
            Debug(Debug::ERROR) << "Cannot close database " << dataFiles[type] << "\n";
            EXIT(EXIT_FAILURE);
        }
        delete[] entryLength[type];
    }
    return entries;
}


int createdb(int argc, const char **argv, const Command& command) {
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
    if ((par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_SOFT
         || par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_LENGTH_DESCENDING) && par.compressed) {
        Debug(Debug::WARNING) << "Compressed database cannot be combined with --createdb-mode " << par.createdbMode << "\n";
        Debug(Debug::WARNING) << "We recompute with --compressed 0\n";
        par.compressed = 0;
    }

    if ((par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_SOFT || par.createdbMode == Parameters::SEQUENCE_SPLIT_MODE_GPU) && par.parallelRead) {
        Debug(Debug::WARNING) << "Parallel read cannot be combined with --createdb-mode " << par.createdbMode << "\n";
        Debug(Debug::WARNING) << "We recompute with --parallel-read 0\n";
        par.parallelRead = 0;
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

    bool parallelRead = par.parallelRead == true && dbInput == false && par.compressed == 0 && par.threads > 1 && filenames.size() > 1;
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
        if (parallelRead) {
            continue;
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
    if (parallelRead) {
        entries_num = writeFilesInParallel(par, filenames, dataFile, sourceLookup, shuffleSplits, isNuclCnt, sampleCount);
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
