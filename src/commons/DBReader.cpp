#include "DBReader.h"
#include "ClusterDelta.h"
#include "FastSort.h"
#include "S3Client.h"
#include <algorithm>
#include <climits>
#include <cstring>
#include <cstddef>
#include <numeric>
#include <random>

#include <sys/mman.h>
#include <sys/stat.h>

#include <fcntl.h>

#include "MemoryMapped.h"
#include "Debug.h"
#include "Util.h"
#include "FileUtil.h"
#include "itoa.h"
#include "simd.h"
#include "zstd/contrib/seekable_format/zstd_seekable.h"

#ifdef OPENMP
#include <omp.h>
#endif

static void openDataFile(const std::string &fileName, size_t MAYBE_UNUSED(dataSize), std::vector<int> &fds, std::vector<int> &bufferedFds) {
    bufferedFds.push_back(S3Client::openFile(fileName, O_RDONLY));
    int fd = -1;
#ifdef O_DIRECT
    // O_DIRECT only for large data on local devices
    StorageType storage = getStorageType(bufferedFds.back());
    bool isLocal = storage == STORAGE_LOCAL_FLASH || storage == STORAGE_LOCAL_DISK;
    if (isLocal && dataSize > static_cast<size_t>(Util::getTotalSystemMemory() * 0.1)) {
        fd = ::open(fileName.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    }
#endif
    fds.push_back((fd < 0) ? bufferedFds.back() : fd);
}

template <typename T>
DBReader<T>::DBReader(const char* dataFileName_, const char* indexFileName_, int threads, int dataMode) :
threads(threads), dataMode(dataMode), dataFileName(strdup(dataFileName_)),
        indexFileName(strdup(indexFileName_)), size(0), dataFiles(NULL), dataSizeOffset(NULL), dataFileCnt(0),
        totalDataSize(0), dataSize(0), lastKey(T()), closed(1), dbtype(Parameters::DBTYPE_GENERIC_DB),
        compressedBuffers(NULL), compressedBufferSizes(NULL), dstream(NULL), index(NULL), id2local(NULL), local2id(NULL),
        dataMapped(false), accessType(0), externalData(false), didMlock(false),
        deltaReader(NULL), deltaBDbr(NULL), deltaMode(DELTA_NONE)
{}

template <typename T>
DBReader<T>::DBReader(DBReader<T>::Index *index, size_t size, size_t dataSize, T lastKey,
        int dbType, size_t maxSeqLen, int threads) :
        threads(threads), dataMode(USE_INDEX), dataFileName(NULL), indexFileName(NULL),
        size(size), dataFiles(NULL), dataSizeOffset(NULL), dataFileCnt(0), totalDataSize(0), dataSize(dataSize), lastKey(lastKey),
        maxSeqLen(maxSeqLen), closed(1), dbtype(dbType), compressedBuffers(NULL), compressedBufferSizes(NULL), dstream(NULL), indexSize(size), index(index), sortedByOffset(true),
        id2local(NULL), local2id(NULL), dataMapped(false), accessType(NOSORT), externalData(true), didMlock(false),
        deltaReader(NULL), deltaBDbr(NULL), deltaMode(DELTA_NONE)
{}

static inline void setDeltaLastKey(DBKeyType &out, DBKeyType val) { out = val; }
static inline void setDeltaLastKey(std::string &, DBKeyType) {}

template <typename T>
DBReader<T>::DBReader(ClusterDelta::Reader *delta, int deltaMode_, DBReader<DBKeyType> *bDbr, int threads) :
        threads(threads), dataMode(USE_INDEX | USE_DATA), dataFileName(NULL), indexFileName(NULL),
        size(0), dataFiles(NULL), dataSizeOffset(NULL), dataFileCnt(0), totalDataSize(0), dataSize(0), lastKey(T()),
        maxSeqLen(0), closed(0), dbtype(Parameters::DBTYPE_GENERIC_DB), compression(UNCOMPRESSED), padded(0), packedAlphabet(false),
        compressedBuffers(NULL), compressedBufferSizes(NULL), dstream(NULL), index(NULL),
        lookupSize(0), lookup(NULL), sourceSize(0), source(NULL), sortedByOffset(true),
        id2local(NULL), local2id(NULL), dataMapped(false), accessType(NOSORT), externalData(true), didMlock(false),
        deltaReader(delta), deltaBDbr(bDbr), deltaMode(deltaMode_) {
    const ClusterDelta::Meta &m = delta->getMeta();
    if (deltaMode == DELTA_ALN) {
        size = m.nClusters;
        dbtype = Parameters::DBTYPE_ALIGNMENT_RES;
        dataSize = m.totalEdges * 64;
        maxSeqLen = m.maxMemberSeqLen;
        if (deltaBDbr != NULL && deltaBDbr->getSize() > 0) {
            setDeltaLastKey(lastKey, deltaBDbr->getLastKey());
        }
    } else {
        size = static_cast<size_t>(m.totalMembers);
        dbtype = (deltaMode == DELTA_SEQ) ? static_cast<int>(m.memberDbtype) : Parameters::DBTYPE_GENERIC_DB;
        dataSize = (deltaMode == DELTA_SEQ) ? (static_cast<size_t>(m.totalAaCount) + 2 * size) : (size * 64);
        maxSeqLen = (deltaMode == DELTA_SEQ) ? (m.maxMemberSeqLen + 2) : (m.maxHeaderLen + 1);
        if (size > 0) {
            setDeltaLastKey(lastKey, static_cast<DBKeyType>(size - 1));
        }
    }
}

template <typename T>
void DBReader<T>::setDataFile(const char* dataFileName_)  {
    if (dataFileName != NULL) {
        unmapData();
        free(dataFileName);
    }

    dataMode |= USE_DATA;
    dataFileName = strdup(dataFileName_);
}

template <typename T>
void DBReader<T>::readMmapedDataInMemory(){
    if ((dataMode & USE_DATA) && (dataMode & USE_FREAD) == 0) {
        //Debug(Debug::INFO) << "Touch data file " << dataFileName << "\n";
        for(size_t fileIdx = 0; fileIdx < dataFileCnt; fileIdx++){
            size_t dataSize = dataSizeOffset[fileIdx+1]-dataSizeOffset[fileIdx];
            magicBytes += Util::touchMemory(dataFiles[fileIdx], dataSize);
        }

    }
}

template <typename T>
void DBReader<T>::mlock(){
    if (dataMode & USE_DATA) {
        if (didMlock == false) {
            for(size_t fileIdx = 0; fileIdx < dataFileCnt; fileIdx++) {
                size_t dataSize = dataSizeOffset[fileIdx+1]-dataSizeOffset[fileIdx];
                ::mlock(dataFiles[fileIdx], dataSize);
            }
        }
        didMlock = true;
    }
}

template <typename T>
void DBReader<T>::printMagicNumber(){
    Debug(Debug::INFO) << magicBytes << "\n";
}

template <typename T> DBReader<T>::~DBReader(){
    closeDelta();
    if(dataFileName != NULL) {
        free(dataFileName);
    }

    if(indexFileName != NULL) {
        free(indexFileName);
    }

    if(dataSizeOffset != NULL){
        delete [] dataSizeOffset;
    }

    if(dataFiles != NULL){
        delete [] dataFiles;
    }
}

template <typename T> bool DBReader<T>::open(int accessType){
    if (deltaReader != NULL) {
        this->accessType = accessType;
        closed = 0;
        return true;
    }
    // count the number of entries
    this->accessType = accessType;
    bool isLinfinity = false;
    if (dataFileName != NULL) {
        // node files share one dbtype file
        std::string dbtypeName(dataFileName);
        size_t nodePos = dbtypeName.find_last_of('.');
        if ((dataMode & USE_LINFINITY) && nodePos != std::string::npos && Util::isNumber(dbtypeName.substr(nodePos + 1))
            && FileUtil::statSharedFile(dbtypeName + ".dbtype") == false) {
            dbtypeName.resize(nodePos);
        }
        dbtype = FileUtil::parseDbType(dbtypeName.c_str());
        isLinfinity = getExtendedDbtype(dbtype) & Parameters::DBTYPE_EXTENDED_LINFINITY;
        hasBinaryIndex = isLinfinity && (Parameters::isEqualDbtype(dbtype, Parameters::DBTYPE_CLUSTER_RES)
                                         || Parameters::isEqualDbtype(dbtype, Parameters::DBTYPE_PREFILTER_RES));
        if (isLinfinity && (dataMode & USE_LINFINITY) == 0) {
            Debug(Debug::ERROR) << "Database " << dataFileName << " is a linfinity database (--createdb-mode 3), which this command does not support\n";
            EXIT(EXIT_FAILURE);
        }
        if (isLinfinity && accessType != NOSORT && accessType != HARDNOSORT && accessType != LINEAR_ACCCESS) {
            Debug(Debug::ERROR) << "Database " << dataFileName << " is a linfinity database (--createdb-mode 3) and is read in key order only\n";
            EXIT(EXIT_FAILURE);
        }
    }
    if (dataMode & USE_DATA) {
        dataFileNames = (dataMode & USE_S3) ? std::vector<std::string>(1, dataFileName) : FileUtil::findDatafiles(dataFileName);
        if (dataFileNames.empty()) {
            Debug(Debug::ERROR) << "No datafile could be found for " << dataFileName << "!\n";
            EXIT(EXIT_FAILURE);
        }
        totalDataSize = 0;
        dataFileCnt = dataFileNames.size();
        dataSizeOffset = new size_t[dataFileNames.size() + 1];
        dataFiles = new char*[dataFileNames.size()];
        for(size_t fileIdx = 0; fileIdx < dataFileNames.size(); fileIdx++){
            if (isLinfinity) {
                dataFiles[fileIdx] = NULL;
                dataSizeOffset[fileIdx] = 0;
                continue;
            }
            FILE* dataFile = fopen(dataFileNames[fileIdx].c_str(), "r");
            if (dataFile == NULL) {
                Debug(Debug::ERROR) << "Cannot open data file " << dataFileName << "!\n";
                EXIT(EXIT_FAILURE);
            }
            size_t dataSize;
            dataFiles[fileIdx] = mmapData(dataFile, &dataSize);
            dataSizeOffset[fileIdx]=totalDataSize;
            totalDataSize += dataSize;
            if (fclose(dataFile) != 0) {
                Debug(Debug::ERROR) << "Cannot close file " << dataFileName << "\n";
                EXIT(EXIT_FAILURE);
            }
        }
        dataSizeOffset[dataFileNames.size()]=totalDataSize;
        dataMapped = true;
        if (accessType == LINEAR_ACCCESS || accessType == SORT_BY_OFFSET) {
            setSequentialAdvice();
        }
    }
    if (dataMode & USE_LOOKUP || dataMode & USE_LOOKUP_REV) {
        std::string lookupFilename = (std::string(dataFileName) + ".lookup");
        MemoryMapped lookupData(lookupFilename, MemoryMapped::WholeFile, MemoryMapped::SequentialScan);
        if (lookupData.isValid() == false) {
            Debug(Debug::ERROR) << "Cannot open lookup file " << lookupFilename << "!\n";
            EXIT(EXIT_FAILURE);
        }
        char* lookupDataChar = (char *) lookupData.getData();
        size_t lookupDataSize = lookupData.size();
        lookupSize = Util::ompCountLines(lookupDataChar, lookupDataSize, threads);
        lookup = new(std::nothrow) LookupEntry[this->lookupSize];
        incrementMemory(sizeof(LookupEntry) * this->lookupSize);
        readLookup(lookupDataChar, lookupDataSize, lookup);
        if (dataMode & USE_LOOKUP) {
            SORT_PARALLEL(lookup, lookup + lookupSize, LookupEntry::compareById);
        } else {
            SORT_PARALLEL(lookup, lookup + lookupSize, LookupEntry::compareByAccession);
        }
        lookupData.close();
    }

    if (dataMode & USE_SOURCE || dataMode & USE_SOURCE_REV) {
        std::string sourceFilename = (std::string(dataFileName) + ".source");
        MemoryMapped sourceData(sourceFilename, MemoryMapped::WholeFile, MemoryMapped::SequentialScan);
        if (sourceData.isValid() == false) {
            Debug(Debug::ERROR) << "Cannot open source file " << sourceFilename << "!\n";
            EXIT(EXIT_FAILURE);
        }
        char* sourceDataChar = (char *) sourceData.getData();
        size_t sourceDataSize = sourceData.size();
        sourceSize = Util::ompCountLines(sourceDataChar, sourceDataSize, threads);
        source = new(std::nothrow) SourceEntry[this->sourceSize];
        incrementMemory(sizeof(SourceEntry) * this->sourceSize);
        readSource(sourceDataChar, sourceDataSize, source);
        if (dataMode & USE_SOURCE) {
            SORT_SERIAL(source, source + sourceSize, SourceEntry::compareById);
        } else {
            SORT_SERIAL(source, source + sourceSize, SourceEntry::compareByFileName);
        }
        sourceData.close();
    }

    bool isSortedById = false;
    std::vector<size_t> fileSizes;
    if (externalData == false && hasBinaryIndex) {
        // read only entry count and data size
        size_t indexFileSize;
        int indexFd = S3Client::openFile(indexFileName, O_RDONLY, &indexFileSize);
        uint64_t lastIndexPair[2] = { 0, 0 };
        if (indexFileSize >= sizeof(lastIndexPair)) {
            FileUtil::preadAll(indexFd, indexFileName, (char *) lastIndexPair, sizeof(lastIndexPair), indexFileSize - sizeof(lastIndexPair));
        }
        // last pair is (DB_KEY_INVALID, data size)
        if (indexFileSize % sizeof(lastIndexPair) != 0 || lastIndexPair[0] != static_cast<uint64_t>(DB_KEY_INVALID)) {
            Debug(Debug::ERROR) << "Index file " << indexFileName << " is incomplete\n";
            EXIT(EXIT_FAILURE);
        }
        FileUtil::closeSharedFd(indexFd, indexFileName);

        size = indexFileSize / (2 * sizeof(uint64_t)) - 1;
        dataSize = lastIndexPair[1];
        maxSeqLen = 0;
        lastKey = T();
        sortedByOffset = true;
        indexSize = 1;

        index = new(std::nothrow) Index[indexSize]();
        Util::checkAllocation(index, "Cannot allocate index memory in DBReader");
        incrementMemory(sizeof(Index) * indexSize);

        index2dbfile = new(std::nothrow) unsigned int[indexSize]();
        Util::checkAllocation(index2dbfile, "Cannot allocate index memory in DBReader");
        incrementMemory(indexSize * sizeof(unsigned int));

        entryOffsetsFileNames.push_back(indexFileName);
        fileSizes.push_back(dataSize);
        fileSizes.push_back(indexFileSize);
    } else if (externalData == false) {
        MemoryMapped indexData;
        char* indexDataChar = mapIndexData(indexData);
        size_t indexDataSize = indexData.size();

        if (dataMode & USE_LAZY_INDEX) {
            size_t pageSize = Util::getPageSize();
            size_t entryCount = 0;
            size_t localDataSize = 0;
            size_t localMaxSeqLen = 0;
            DBKeyType localLastKey = 0;
#pragma omp parallel num_threads(threads) reduction(+: entryCount, localDataSize) reduction(max: localMaxSeqLen, localLastKey)
            {
                std::vector<Index> records;
#pragma omp for schedule(static)
                for (size_t page = 0; page < indexDataSize; page += pageSize) {
                    readIndexLines(indexDataChar, page, std::min(indexDataSize, page + pageSize), records);
                    for (size_t i = 0; i < records.size(); i++) {
                        entryCount++;
                        localDataSize += records[i].length;
                        localMaxSeqLen = std::max(records[i].length, localMaxSeqLen);
                        localLastKey = std::max(localLastKey, indexIdToNum(&records[i].id));
                    }
                }
            }
            size = entryCount;
            dataSize = localDataSize;
            maxSeqLen = localMaxSeqLen;
            lastKey = localLastKey;
        } else if (isLinfinity) {
            indexSize = Util::ompCountLines(indexDataChar, indexDataSize, threads);
            index = new(std::nothrow) Index[indexSize];
            Util::checkAllocation(index, "Cannot allocate index memory in DBReader");
            incrementMemory(sizeof(Index) * indexSize);

            // headers use <db>.file_keys as index
            const bool isHeader = Parameters::isEqualDbtype(dbtype, Parameters::DBTYPE_GENERIC_DB);
            if (isCompressed(dbtype) == COMPRESSED && isHeader == false) {
                Debug(Debug::ERROR) << "Database " << dataFileName << " is a linfinity database (--createdb-mode 3) and cannot be compressed\n";
                EXIT(EXIT_FAILURE);
            }

            index2dbfile = new(std::nothrow) unsigned int[indexSize];
            Util::checkAllocation(index2dbfile, "Cannot allocate index memory in DBReader");
            incrementMemory(indexSize * sizeof(unsigned int));

            const char *cols[7];
            fileSizes.assign(dataFileNames.size() + (isHeader ? indexSize : 0), 0);
            size = 0;
            dataSize = 0;
            maxSeqLen = 0;
            sortedByOffset = false;
            for (size_t i = 0; i < indexSize; i++) {
                size_t columns = Util::getWordsOfLine(indexDataChar, cols, 7);
                readIndexId(&index[i].id, indexDataChar, cols);
                index[i].offset = isHeader ? 0 : Util::fast_atoi<size_t>(cols[1]);
                index[i].length = isHeader ? 0 : Util::fast_atoi<size_t>(cols[2]);
                size_t count = Util::fast_atoi<size_t>(cols[isHeader ? 1 : 3]);
                index2dbfile[i] = isHeader ? static_cast<unsigned int>(i) : Util::fast_atoi<unsigned int>(cols[4]);
                if (isHeader) {
                    entryOffsetsFileNames.push_back(std::string(dataFileName) + ".index." + SSTR(i));
                    fileSizes[dataFileNames.size() + i] = (count + 1) * sizeof(uint64_t);
                }
                if ((count == 0 && isHeader == false) || indexIdToNum(&index[i].id) != size) {
                    Debug(Debug::ERROR) << "Keys in index file " << indexFileName << " are not consecutive at line " << i << "\n";
                    EXIT(EXIT_FAILURE);
                }
                if ((dataMode & USE_DATA) && index2dbfile[i] >= dataFileNames.size()) {
                    Debug(Debug::ERROR) << "Index file " << indexFileName << " refers to missing data file " << dataFileName << "." << index2dbfile[i] << "\n";
                    EXIT(EXIT_FAILURE);
                }
                if (dataMode & USE_DATA) {
                    fileSizes[index2dbfile[i]] += count * index[i].length;
                }
                rangeRepresentativeCounts.push_back((columns > 5) ? Util::fast_atoi<size_t>(cols[5]) : count);
                rangeSeedMemberCounts.push_back((columns > 6) ? Util::fast_atoi<size_t>(cols[6]) : 0);
                size += count;
                dataSize += count * index[i].length;
                maxSeqLen = std::max(maxSeqLen, index[i].length);
                indexDataChar = Util::skipLine(indexDataChar);
            }
            lastKey = (size == 0) ? 0 : size - 1;
            size_t tableSize = 1;
            while (tableSize < indexSize) {
                tableSize *= 2;
            }
            while ((tableSize << idRangeShift) < size) {
                idRangeShift++;
            }
            for (size_t i = 0; i < tableSize; i++) {
                T key = T();
                key += i << idRangeShift;
                idRangeTable.push_back(bsearch(index, indexSize, key));
            }
            idRangeTable.push_back(indexSize);
        } else {
            size = Util::ompCountLines(indexDataChar, indexDataSize, threads);
            loadIndex(indexDataChar, indexDataSize);
        }
        indexData.close();
    }

    if (externalData == false && isLinfinity && (dataMode & USE_DATA)) {
        for (size_t fileIdx = 0; fileIdx < dataFileNames.size() + entryOffsetsFileNames.size(); fileIdx++) {
            const std::string &fileName = (fileIdx < dataFileNames.size()) ? dataFileNames[fileIdx] : entryOffsetsFileNames[fileIdx - dataFileNames.size()];
            if ((dataMode & USE_S3) && fileIdx < dataFileNames.size()) {
                dataFds.push_back(S3Client::OBJECT_FD);
                bufferedFds.push_back(S3Client::OBJECT_FD);
                continue;
            }
            openDataFile(fileName, fileSizes[fileIdx], dataFds, bufferedFds);
        }

        batchReader = new BatchReader(threads, dataFds[0]);

        if (isCompressed(dbtype) == COMPRESSED) {
            frameOffsets.resize(dataFileNames.size());
            uncompressedFrameSizes.resize(dataFileNames.size());
        }
    }

    compression = isLinfinity ? UNCOMPRESSED : isCompressed(dbtype);
    padded = (getExtendedDbtype(dbtype) & Parameters::DBTYPE_EXTENDED_GPU);
    // A DB may pack two alphabets into a single byte (primary * auxAlphabetSize + aux, so
    // values run past 20); such a DB is flagged with Parameters::DBTYPE_EXTENDED_AUX_SEQ and
    // stores those raw bytes on disk whether it is padded or not. getUnpadded()'s numeric->ASCII
    // re-encoding assumes single-alphabet codes in 0..20 and must be skipped for that layout.
    packedAlphabet = (getExtendedDbtype(dbtype) & Parameters::DBTYPE_EXTENDED_AUX_SEQ) != 0;

    if(compression == COMPRESSED || padded || frameOffsets.empty() == false){
        compressedBufferSizes = new size_t[threads];
        compressedBuffers = new char*[threads];
        if (compression == COMPRESSED || frameOffsets.empty() == false) {
            dstream = new ZSTD_DStream*[threads];
        }
        for(int i = 0; i < threads; i++){
            // allocated buffer
            compressedBufferSizes[i] = std::max(maxSeqLen+2, (size_t) 1024);
            compressedBuffers[i] = (char*) malloc(compressedBufferSizes[i]);
            incrementMemory(compressedBufferSizes[i]);
            if(compressedBuffers[i]==NULL){
                Debug(Debug::ERROR) << "Cannot allocate compressedBuffer!\n";
                EXIT(EXIT_FAILURE);
            }
            if (compression == COMPRESSED || frameOffsets.empty() == false) {
                dstream[i] = ZSTD_createDStream();
                if (dstream[i]==NULL) {
                    Debug(Debug::ERROR) << "ZSTD_createDStream() error \n";
                    EXIT(EXIT_FAILURE);
                }
            }
        }
    }

    closed = 0;
    return isSortedById;
}

template<typename T>
bool DBReader<T>::isSortedByOffset(){
    return sortedByOffset;
}

template <typename T> char* DBReader<T>::mmapData(FILE * file, size_t *dataSize) {
    struct stat sb;
    if (fstat(fileno(file), &sb) < 0) {
        int errsv = errno;
        Debug(Debug::ERROR) << "Failed to fstat File=" << dataFileName << ". Error " << errsv << ".\n";
        EXIT(EXIT_FAILURE);
    }

    *dataSize = sb.st_size;
    int fd =  fileno(file);

    char *ret;
    if(*dataSize > 0){
        if ((dataMode & USE_FREAD) == 0) {
            int mode;
            if (dataMode & USE_WRITABLE) {
                mode = PROT_READ | PROT_WRITE;
            } else {
                mode = PROT_READ;
            }
            ret = static_cast<char*>(mmap(NULL, *dataSize, mode, MAP_PRIVATE, fd, 0));
            if (ret == MAP_FAILED){
                int errsv = errno;
                Debug(Debug::ERROR) << "Failed to mmap memory dataSize=" << *dataSize <<" File=" << dataFileName << ". Error " << errsv << ".\n";
                EXIT(EXIT_FAILURE);
            }
            // if this mapping reads the file first, the page cache keeps it in huge pages
            Util::adviseHugePages(ret, *dataSize);
        } else {
            ret = static_cast<char*>(malloc(*dataSize));
            Util::checkAllocation(ret, "Not enough system memory to read in the whole data file.");
            incrementMemory(*dataSize);

            size_t result = fread(ret, 1, *dataSize, file);
            if (result != *dataSize) {
                Debug(Debug::ERROR) << "Failed to read in datafile (" << dataFileName << "). Error " << errno << "\n";
                EXIT(EXIT_FAILURE);
            }
        }
        return ret;
    }else{
        return NULL;
    }
}

template <typename T> void DBReader<T>::remapData(){
    if ((dataMode & USE_DATA) && (dataMode & USE_FREAD) == 0 && index2dbfile == NULL) {
        unmapData();
        for(size_t fileIdx = 0; fileIdx < dataFileNames.size(); fileIdx++){
            FILE* dataFile = fopen(dataFileNames[fileIdx].c_str(), "r");
            if (dataFile == NULL) {
                Debug(Debug::ERROR) << "Cannot open data file " << dataFileNames[fileIdx] << "!\n";
                EXIT(EXIT_FAILURE);
            }
            size_t dataSize = 0;
            dataFiles[fileIdx] = mmapData(dataFile, &dataSize);
            if (fclose(dataFile) != 0) {
                Debug(Debug::ERROR) << "Cannot close file " << dataFileNames[fileIdx] << "\n";
                EXIT(EXIT_FAILURE);
            }
        }
        dataMapped = true;
    }
}

static void closeDataFiles(std::vector<int> &fds, std::vector<int> &bufferedFds) {
    for (size_t i = 0; i < fds.size(); i++) {
        if (fds[i] != bufferedFds[i]) {
            ::close(fds[i]);
        }
        if (bufferedFds[i] >= 0) {
            ::close(bufferedFds[i]);
        }
    }
    fds.clear();
    bufferedFds.clear();
}

template <typename T> void DBReader<T>::close(){
    if (deltaReader != NULL) {
        closeDelta();
        closed = 1;
        return;
    }
    if (dataMode & USE_LOOKUP || dataMode & USE_LOOKUP_REV) {
        delete[] lookup;
    }

    if(dataMode & USE_DATA){
        unmapData();
    }

    if (id2local != NULL) {
        delete[] id2local;
        decrementMemory(size*sizeof(DBLocalId));
    }
    if (local2id != NULL) {
        delete[] local2id;
        decrementMemory(size*sizeof(DBLocalId));
    }

    if(compressedBuffers){
        for(int i = 0; i < threads; i++){
            if (dstream != NULL) {
                ZSTD_freeDStream(dstream[i]);
            }
            free(compressedBuffers[i]);
            decrementMemory(compressedBufferSizes[i]);
        }
        delete [] compressedBuffers;
        delete [] compressedBufferSizes;
        delete [] dstream;
        dstream = NULL;
        compressedBuffers = NULL;
        compressedBufferSizes = NULL;
    }

    if (batchReader != NULL) {
        releaseDataPages();
    }
    if(externalData == false) {
        delete[] index;
        decrementMemory(indexSize * sizeof(Index));
    }

    if (index2dbfile != NULL) {
        delete[] index2dbfile;
        index2dbfile = NULL;
        decrementMemory(indexSize * sizeof(unsigned int));
    }
    delete batchReader;
    batchReader = NULL;
    delete[] entryMarks;
    entryMarks = NULL;
    markedIndexFd = -1;
    indexFirst = 0;
    closeDataFiles(dataFds, bufferedFds);
    closeDataFiles(localDataFds, localBufferedFds);
    localBlocks.clear();
    entryOffsetsFileNames.clear();
    rangeRepresentativeCounts.clear();
    rangeSeedMemberCounts.clear();
    idRangeTable.clear();
    idRangeShift = 0;
    decrementMemory(blockIdOffsets.size() * sizeof(size_t) + blockPins.size() * sizeof(unsigned int));
    blockIdOffsets.clear();
    blockPins.clear();
    cachedBlocks.clear();
    firstCachedBlock = 0;
    blockCacheSize = 0;
    for (size_t fileIdx = 0; fileIdx < frameOffsets.size(); fileIdx++) {
        decrementMemory(frameOffsets[fileIdx].size() * sizeof(size_t));
    }
    frameOffsets.clear();
    uncompressedFrameSizes.clear();
    closed = 1;
}

template <typename T> size_t DBReader<T>::bsearch(const Index * index, size_t N, T value)
{
    Index val;
    val.id = value;
    return std::upper_bound(index, index + N, val, Index::compareByIdOnly) - index;
}


template <typename T> char* DBReader<T>::getUnpadded(size_t id, int thrIdx) {
    char *data = getDataUncompressed(id);
    size_t seqLen = getSeqLen(id);

    if (packedAlphabet) {
        // Packed two-alphabet bytes (up to 251) are the on-disk representation of the unpadded DB
        // as well, and are decoded downstream by Sequence's remap tables. Hand them back verbatim;
        // running them through CODE_TO_CHAR below would index a 21-entry table out of bounds.
        // Only the trailing SIMD padding is dropped, which getSeqLen() already excludes.
        memcpy(compressedBuffers[thrIdx], data, seqLen);
        compressedBuffers[thrIdx][seqLen + 0] = '\n';
        compressedBuffers[thrIdx][seqLen + 1] = '\0';
        return compressedBuffers[thrIdx];
    }

    static const char CODE_TO_CHAR[21] = {
            'A', /*  0 */ 'C', /*  1 */ 'D', /*  2 */
            'E', /*  3 */ 'F', /*  4 */ 'G', /*  5 */
            'H', /*  6 */ 'I', /*  7 */ 'K', /*  8 */
            'L', /*  9 */ 'M', /* 10 */ 'N', /* 11 */
            'P', /* 12 */ 'Q', /* 13 */ 'R', /* 14 */
            'S', /* 15 */ 'T', /* 16 */ 'V', /* 17 */
            'W', /* 18 */ 'Y', /* 19 */ 'X'  /* 20 */
    };

    for(size_t i = 0; i < seqLen; i++){
        unsigned char code = static_cast<unsigned char>(data[i]);
        unsigned char baseCode = (code >= 32) ? code - 32 : code;
        // restore masked characters as lowercase with bit twiddling
        compressedBuffers[thrIdx][i] = (code >= 32) ? (CODE_TO_CHAR[baseCode] | ' ') : CODE_TO_CHAR[baseCode];
    }
    compressedBuffers[thrIdx][seqLen + 0] = '\n';
    compressedBuffers[thrIdx][seqLen + 1] = '\0';
    return compressedBuffers[thrIdx];
}

template <typename T> char* DBReader<T>::getDataCompressed(size_t id, int thrIdx) {
    char *data = getDataUncompressed(id);

    unsigned int cSize = *(reinterpret_cast<unsigned int *>(data));

    size_t totalSize = 0;
    const void *cBuff = static_cast<void *>(data + sizeof(unsigned int));
    const char *dataStart = data + sizeof(unsigned int);
    bool isCompressed = (dataStart[cSize] == 0) ? true : false;
    if(isCompressed){
        ZSTD_inBuffer input = {cBuff, cSize, 0};
        while (input.pos < input.size) {
            ZSTD_outBuffer output = {compressedBuffers[thrIdx], compressedBufferSizes[thrIdx], 0};
            // size of next compressed block
            size_t toRead = ZSTD_decompressStream(dstream[thrIdx], &output, &input);
            if (ZSTD_isError(toRead)) {
                Debug(Debug::ERROR) << id << " ZSTD_decompressStream " << ZSTD_getErrorName(toRead) << "\n";
                EXIT(EXIT_FAILURE);
            }
            totalSize += output.pos;
        }
        compressedBuffers[thrIdx][totalSize] = '\0';
    }else{
        memcpy(compressedBuffers[thrIdx], cBuff, cSize);
        compressedBuffers[thrIdx][cSize] = '\0';
    }
    return compressedBuffers[thrIdx];
}

template <typename T> size_t DBReader<T>::getAminoAcidDBSize() {
    checkClosed();
    if (Parameters::isEqualDbtype(dbtype, Parameters::DBTYPE_HMM_PROFILE)){
        // Get the actual profile column without the null byte per entry
        return (dataSize / Sequence::PROFILE_READIN_SIZE) - size;
    } else {
        // Get the actual number of residues witout \n\0 per entry
        return dataSize - (2 * size);
    }
}

template <typename T> char* DBReader<T>::getData(size_t id, int thrIdx){
    if (deltaReader != NULL) {
        return getDeltaData(id, thrIdx);
    }
    if(compression == COMPRESSED){
        return getDataCompressed(id, thrIdx);
    }else if (padded) {
        return getUnpadded(id, thrIdx);
    } else {
        return getDataUncompressed(id);
    }
}

template <typename T> char* DBReader<T>::getDataUncompressed(size_t id){
    if (deltaReader != NULL) {
        return getDeltaData(id);
    }
    checkClosed();
    if(!(dataMode & USE_DATA)) {
        Debug(Debug::ERROR) << "DBReader is just open in INDEXONLY mode. Call of getData is not allowed" << "\n";
        EXIT(EXIT_FAILURE);
    }
    if (id >= size){
        Debug(Debug::ERROR) << "Invalid database read for database data file=" << dataFileName << ", database index=" << indexFileName << "\n";
        Debug(Debug::ERROR) << "getData: local id (" << id << ") >= db size (" << size << ")\n";
        EXIT(EXIT_FAILURE);
    }


    if (local2id != NULL) {
        return getDataByOffset(index[local2id[id]].offset);
    }else if (index2dbfile != NULL || batchReader != NULL) {
        return getDataFromLoadedBuffer(id);
    }else{
        return getDataByOffset(index[id].offset);
    }
}

template <typename T> char* DBReader<T>::getDataByOffset(size_t offset) {
    if (offset >= totalDataSize){
        Debug(Debug::ERROR) << "Invalid database read for database data file=" << dataFileName << ", database index=" << indexFileName << "\n";
        Debug(Debug::ERROR) << "Size of data: " << totalDataSize << "\n";
        Debug(Debug::ERROR) << "Requested offset: " << offset << "\n";
        EXIT(EXIT_FAILURE);
    }
    size_t cnt = 0;
    while ((offset >= dataSizeOffset[cnt] && offset < dataSizeOffset[cnt+1]) == false ) {
        cnt++;
    }
    size_t fileOffset = offset - dataSizeOffset[cnt];
    return dataFiles[cnt]+fileOffset;
}

template <typename T>
void DBReader<T>::touchData(size_t id) {
    if (deltaReader != NULL) {
        return;
    }
    if((dataMode & USE_DATA) && (dataMode & USE_FREAD) == 0) {
        char *data = getDataUncompressed(id);
        size_t currDataOffset = getOffset(id);
        size_t nextDataOffset = findNextOffsetid(id);
        size_t dataSize = nextDataOffset-currDataOffset;
        magicBytes = Util::touchMemory(data, dataSize);
    }
}

template <typename T> char* DBReader<T>::getDataByDBKey(T dbKey, int thrIdx) {
    size_t id = getId(dbKey);
    if (deltaReader != NULL) {
        return (id != DB_ENTRY_NOT_FOUND) ? getDeltaData(id, thrIdx) : NULL;
    }
    if(compression == COMPRESSED ){
        return (id != DB_ENTRY_NOT_FOUND) ? getDataCompressed(id, thrIdx) : NULL;
    } if(padded) {
        return (id != DB_ENTRY_NOT_FOUND) ? getUnpadded(id, thrIdx) : NULL;
    } else{
        return (id != DB_ENTRY_NOT_FOUND) ? getDataByOffset(index[id].offset) : NULL;
    }
}

template <typename T> size_t DBReader<T>::getLookupSize() const {
    checkClosed();
    return lookupSize;
}

template <typename T> size_t DBReader<T>::getSourceSize() const {
    checkClosed();
    return sourceSize;
}

template <typename T> size_t DBReader<T>::getSize() const {
    checkClosed();
    return size;
}

template <typename T> T DBReader<T>::getDbKey (size_t id){
    checkClosed();
    if (deltaReader != NULL) {
        return getDeltaDbKey(id, static_cast<T *>(NULL));
    }
    if (id >= size){
        Debug(Debug::ERROR) << "Invalid database read for id=" << id << ", database index=" << indexFileName << "\n";
        Debug(Debug::ERROR) << "getDbKey: local id (" << id << ") >= db size (" << size << ")\n";
        EXIT(EXIT_FAILURE);
    }
    if (local2id != NULL) {
        id = local2id[id];
    } else if (index2dbfile != NULL) {
        T key = T();
        key += hasBinaryIndex ? loadedBuffer.keys[findLoadedEntryOffsetsPos(id)] : id;
        return key;
    }
    return index[findLoadedIndexPos(id)].id;
}

template <typename T> size_t DBReader<T>::getLookupIdByKey(T dbKey) {
    if ((dataMode & USE_LOOKUP) == 0) {
        Debug(Debug::ERROR) << "DBReader for datafile=" << dataFileName << ".lookup was not opened with lookup mode\n";
        EXIT(EXIT_FAILURE);
    }
    LookupEntry val;
    val.id = dbKey;
    size_t id = std::upper_bound(lookup, lookup + lookupSize, val, LookupEntry::compareByIdOnly) - lookup;

    return (id < lookupSize && lookup[id].id == dbKey) ? id : SIZE_MAX;
}

template <typename T> size_t DBReader<T>::getLookupIdByAccession(const std::string& accession) {
    if ((dataMode & USE_LOOKUP_REV) == 0) {
        Debug(Debug::ERROR) << "DBReader for datafile=" << dataFileName << ".lookup was not opened with lookup mode\n";
        EXIT(EXIT_FAILURE);
    }
    LookupEntry val;
    val.entryName = accession;
    size_t id = std::upper_bound(lookup, lookup + lookupSize, val, LookupEntry::compareByAccessionOnly) - lookup;

    return (id < lookupSize && lookup[id].entryName.compare(accession) == 0) ? id : SIZE_MAX;
}

template <typename T> T DBReader<T>::getLookupKey(size_t id){
    if (id >= lookupSize){
        Debug(Debug::ERROR) << "Invalid database read for id=" << id << ", database index=" << dataFileName << ".lookup\n";
        Debug(Debug::ERROR) << "getLookupKey: local id (" << id << ") >= db size (" << lookupSize << ")\n";
        EXIT(EXIT_FAILURE);
    }
    return lookup[id].id;
}

template <typename T> std::string DBReader<T>::getLookupEntryName (size_t id){
    if (id >= lookupSize){
        Debug(Debug::ERROR) << "Invalid database read for id=" << id << ", database index=" << dataFileName << ".lookup\n";
        Debug(Debug::ERROR) << "getLookupEntryName: local id (" << id << ") >= db size (" << lookupSize << ")\n";
        EXIT(EXIT_FAILURE);
    }
    return lookup[id].entryName;
}

template <typename T> DBKeyType DBReader<T>::getLookupFileNumber(size_t id){
    if (id >= lookupSize){
        Debug(Debug::ERROR) << "Invalid database read for id=" << id << ", database index=" << dataFileName << ".lookup\n";
        Debug(Debug::ERROR) << "getLookupFileNumber: local id (" << id << ") >= db size (" << lookupSize << ")\n";
        EXIT(EXIT_FAILURE);
    }
    return lookup[id].fileNumber;
}

template<>
void DBReader<DBKeyType>::lookupEntryToBuffer(std::string& buffer, const LookupEntry& entry) {
    buffer.append(SSTR(entry.id));
    buffer.append(1, '\t');
    buffer.append(entry.entryName);
    buffer.append(1, '\t');
    buffer.append(SSTR(entry.fileNumber));
    buffer.append(1, '\n');
}

template<>
void DBReader<std::string>::lookupEntryToBuffer(std::string& buffer, const LookupEntry& entry) {
    buffer.append(entry.id);
    buffer.append(1, '\t');
    buffer.append(entry.entryName);
    buffer.append(1, '\t');
    buffer.append(SSTR(entry.fileNumber));
    buffer.append(1, '\n');
}

template <typename T> T DBReader<T>::getSourceKey(size_t id){
    if (id >= sourceSize){
        Debug(Debug::ERROR) << "Invalid database read for id=" << id << ", database index=" << dataFileName << ".source\n";
        Debug(Debug::ERROR) << "getSource id: local id (" << id << ") >= db size (" << sourceSize << ")\n";
        EXIT(EXIT_FAILURE);
    }
    return source[id].id;
}

template <typename T> std::string DBReader<T>::getSourceFileName (size_t id){
    if (id >= sourceSize){
        Debug(Debug::ERROR) << "Invalid database read for id=" << id << ", database index=" << dataFileName << ".source\n";
        Debug(Debug::ERROR) << "getSourceFileName: local id (" << id << ") >= db size (" << sourceSize << ")\n";
        EXIT(EXIT_FAILURE);
    }
    return source[id].fileName;
}

template <typename T> size_t DBReader<T>::getSourceIdByFileName(const std::string& fName) {
    if ((dataMode & USE_SOURCE_REV) == 0) {
        Debug(Debug::ERROR) << "DBReader for datafile=" << dataFileName << ".source was not opened with source mode\n";
        EXIT(EXIT_FAILURE);
    }
    SourceEntry val;
    val.fileName = fName;
    size_t id = std::upper_bound(source, source + sourceSize, val, SourceEntry::compareByFileNameOnly) - source;
    if (id >= sourceSize) {
        Debug(Debug::ERROR) << "Source file " << fName << " exceed source size\n";
        EXIT(EXIT_FAILURE);
    }
    if (source[id].fileName.compare(fName) != 0) {
        Debug(Debug::ERROR) << "Source file " << fName << " not found\n";
        EXIT(EXIT_FAILURE);
    }
    return (id < sourceSize && source[id].fileName.compare(fName) == 0) ? id : SIZE_MAX;
}

template <typename T> void DBReader<T>::sortSourceById(){
    if (source != NULL) {
        SORT_SERIAL(source, source + sourceSize, SourceEntry::compareById);
    }
}

template <typename T> void DBReader<T>::sortSourceByFileName(){
    if (source != NULL) {
        SORT_SERIAL(source, source + sourceSize, SourceEntry::compareByFileName);
    }
}

template <typename T> size_t DBReader<T>::getId (T dbKey){
    if (deltaReader != NULL) {
        return getDeltaId(dbKey);
    }
    if (index2dbfile != NULL) {
        size_t id = indexIdToNum(&dbKey);
        return (id < size) ? id : DB_ENTRY_NOT_FOUND;
    }
    size_t id = bsearch(index, size, dbKey);
    if (id2local != NULL) {
        return (id < size && index[id].id == dbKey) ? id2local[id] : DB_ENTRY_NOT_FOUND;
    }
    return (id < size && index[id].id == dbKey ) ? id : DB_ENTRY_NOT_FOUND;
}

template <typename T> size_t DBReader<T>::maxCount(char c) {
    checkClosed();

    size_t max = 0;
    if (compression == COMPRESSED || deltaReader != NULL) {
        size_t entries = getSize();
#ifdef OPENMP
        size_t localThreads = std::max(std::min(entries, static_cast<size_t>(threads)), (size_t)1);
#endif
#pragma omp parallel num_threads(localThreads)
        {
            unsigned int thread_idx = 0;
#ifdef OPENMP
            thread_idx = (unsigned int) omp_get_thread_num();
#endif
#pragma omp for schedule(dynamic, 10) reduction(max:max)
            for (size_t id = 0; id < entries; id++) {
                char *data = getData(id, thread_idx);
                size_t count = 0;
                for (size_t i = 0; i < getEntryLen(id); ++i) {
                    if (data[i] == c) {
                        count++;
                    }
                }
                max = std::max(max, count);
            }
        }
        return max;
    }

    size_t count = 0;
    for(size_t fileIdx = 0; fileIdx < dataFileCnt; fileIdx++) {
        size_t dataSize = dataSizeOffset[fileIdx+1] - dataSizeOffset[fileIdx];
        char * data = dataFiles[fileIdx];
        for (size_t i = 0; i < dataSize; ++i) {
            if (data[i] == c) {
                count++;
            }

            if (data[i] == '\0') {
                max = std::max(max, count);
                count = 0;
            }
        }
    }

    return max;
}

template <typename T> void DBReader<T>::checkClosed() const {
    if (closed == 1){
        Debug(Debug::ERROR) << "Trying to read a closed database.\n";
        EXIT(EXIT_FAILURE);
    }
}

template <typename T> size_t DBReader<T>::findIdRange(size_t id) {
    T key = T();
    key += id;
    size_t range = 0;
    size_t rangeEnd = indexSize;
    if (idRangeTable.empty() == false) {
        size_t i = std::min(id >> idRangeShift, idRangeTable.size() - 2);
        range = idRangeTable[i];
        rangeEnd = idRangeTable[i + 1];
    }
    range += bsearch(index + range, rangeEnd - range, key);
    return (range < indexSize && index[range].id == key) ? range : range - 1;
}

template <typename T> size_t DBReader<T>::getRangeEndId(size_t range) {
    return (range + 1 < indexSize) ? indexIdToNum(&index[range + 1].id) : size;
}

template <typename T> size_t DBReader<T>::getSeqLenFromRange(size_t &range, size_t id) {
    if (range >= indexSize || id < indexIdToNum(&index[range].id) || id >= getRangeEndId(range)) {
        range = findIdRange(id);
    }
    return index[range].length - 2;
}

template <typename T> size_t DBReader<T>::findEntryByIndexColumn(size_t column, size_t value) {
    size_t entry = 0;
    for (size_t indexPairCount = size + 1; indexPairCount > 0;) {
        size_t half = indexPairCount / 2;
        uint64_t indexPair[2];
        readIndexPairs(entry + half, entry + half + 1, indexPair);
        if (indexPair[column] < value) {
            entry += half + 1;
            indexPairCount -= half + 1;
        } else {
            indexPairCount = half;
        }
    }
    return entry;
}

template <typename T> typename DBReader<T>::Index DBReader<T>::getIndexEntry(size_t id) {
    uint64_t indexPairs[4];
    readIndexPairs(id, id + 2, indexPairs);
    Index entry = { T(), indexPairs[1], indexPairs[3] - indexPairs[1] };
    entry.id += indexPairs[0];
    return entry;
}

template <typename T> void DBReader<T>::readIndexPairs(size_t first, size_t end, uint64_t *indexPairs) {
    FileUtil::preadAll(bufferedFds[dataFileNames.size()], indexFileName, (char *) indexPairs, (end - first) * 2 * sizeof(uint64_t), first * 2 * sizeof(uint64_t));
}

template <typename T> void DBReader<T>::readData(size_t offset, size_t bytes, char *destination) {
    BatchReader::ReadRequest request = { bufferedFds[0], dataFileNames[0].c_str(), destination, offset, bytes, bytes };
    batchReader->readSync(std::vector<BatchReader::ReadRequest>(1, request));
}

template <typename T> size_t DBReader<T>::getHeadersSize(size_t idBegin, size_t idEnd) {
    size_t headersSize = 0;
    for (size_t range = findIdRange(idBegin); range < indexSize && indexIdToNum(&index[range].id) < idEnd; range++) {
        size_t firstId = indexIdToNum(&index[range].id);
        size_t endId = getRangeEndId(range);
        size_t begin = std::max(idBegin, firstId) - firstId;
        size_t end = std::min(idEnd, endId) - firstId;
        if (begin >= end) {
            continue;
        }
        int fd = bufferedFds[dataFileNames.size() + index2dbfile[range]];
        const char *headerOffsetsFile = entryOffsetsFileNames[index2dbfile[range]].c_str();
        uint64_t offsets[2];
        std::vector<BatchReader::ReadRequest> requests = {
            { fd, headerOffsetsFile, (char *) &offsets[0], begin * sizeof(uint64_t), sizeof(uint64_t), sizeof(uint64_t) },
            { fd, headerOffsetsFile, (char *) &offsets[1], end * sizeof(uint64_t), sizeof(uint64_t), sizeof(uint64_t) }
        };
        batchReader->readSync(requests);
        headersSize += offsets[1] - offsets[0];
    }
    return headersSize;
}

template <typename T> size_t DBReader<T>::findLoadedEntryOffsetsPos(size_t id) {
    // one more offset per range
    return id - loadedBuffer.idBegin + findIdRange(id) - findIdRange(loadedBuffer.idBegin);
}

template <typename T> size_t DBReader<T>::findEntryInDataFile(const Index &entry, size_t &fileOffset, size_t &readLength) {
    size_t fileIdx = std::upper_bound(dataSizeOffset, dataSizeOffset + dataFileCnt, entry.offset) - dataSizeOffset - 1;
    size_t fileEnd = dataSizeOffset[fileIdx + 1];
    // a soft linked fasta may lack the last null byte
    if (entry.offset >= fileEnd || entry.length > fileEnd - entry.offset + 1) {
        Debug(Debug::ERROR) << "Entry " << entry.id << " ends after the end of data file " << dataFileNames[fileIdx] << "\n";
        EXIT(EXIT_FAILURE);
    }
    fileOffset = entry.offset - dataSizeOffset[fileIdx];
    readLength = std::min(entry.length, fileEnd - entry.offset);
    return fileIdx;
}

template <typename T> size_t DBReader<T>::planReadRequests(size_t idBegin, size_t idEnd, bool isReadingOffsets, std::vector<BatchReader::ReadRequest> &readRequests,
                                                           std::vector<size_t> &entryOffsets, std::vector<size_t> &keys,
                                                           std::vector<BatchReader::ReadRequest> &compressedReadRequests, std::vector<size_t> &requestFirstIds) {

    std::vector<BatchReader::ReadRequest> offsetsRequests;
    offsetsRequests.swap(readRequests);
    compressedReadRequests.clear();
    requestFirstIds.clear();
    size_t offsetSize = (hasBinaryIndex ? 2 : 1) * sizeof(uint64_t);
    if (batchReader == NULL || idBegin >= idEnd) {
        return 0;
    }

    size_t pageSize = Util::getPageSize();
    size_t bytes = 0;
    if (index2dbfile == NULL) {
        // one request per data file
        for (size_t id = idBegin; id < idEnd;) {
            size_t begin;
            size_t end;
            size_t readLength;
            size_t fileIdx = findEntryInDataFile(index[id], begin, readLength);
            Index fileEnd = { T(), dataSizeOffset[fileIdx + 1], 0 };
            size_t endId = std::lower_bound(index + id + 1, index + idEnd, fileEnd, Index::compareByOffset) - index;
            findEntryInDataFile(index[endId - 1], end, readLength);
            begin = begin / pageSize * pageSize;
            BatchReader::ReadRequest request = { dataFds[fileIdx], dataFileNames[fileIdx].c_str(), NULL, begin, MathUtil::roundUp(end + index[endId - 1].length, pageSize) - begin, end + readLength - begin };
            readRequests.push_back(request);
            requestFirstIds.push_back(id);
            bytes += request.size;
            id = endId;
        }
        return bytes;
    }

    size_t firstRange = findIdRange(idBegin);
    if (entryOffsetsFileNames.empty() == false && isReadingOffsets == false) {
        // one more offset per range
        size_t entryCount = idEnd - idBegin + findIdRange(idEnd - 1) - firstRange + 1;
        entryOffsets.resize(std::max(entryOffsets.size(), entryCount));
        keys.resize(std::max(keys.size(), hasBinaryIndex ? entryCount : 0));
    }

    for (size_t range = firstRange; range < indexSize && indexIdToNum(&index[range].id) < idEnd; range++) {
        size_t firstId = indexIdToNum(&index[range].id);
        size_t from = std::max(idBegin, firstId);
        size_t to = std::min(idEnd, getRangeEndId(range));
        size_t begin = getIdOffset(range, from);
        size_t end = getIdOffset(range, to);
        size_t fileIdx = index2dbfile[range];
        if (isReadingOffsets) {
            begin = (from - firstId) * offsetSize;
            end = (to - firstId + 1) * offsetSize;
            fileIdx += dataFileNames.size();
        } else if (hasBinaryIndex) {
            const BatchReader::ReadRequest &offsetsRequest = offsetsRequests[range - firstRange];
            const uint64_t *indexPairs = (const uint64_t *) (offsetsRequest.destination + (idBegin * offsetSize - offsetsRequest.fileOffset));
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i <= idEnd - idBegin; i++) {
                keys[i] = indexPairs[2 * i];
                entryOffsets[i] = indexPairs[2 * i + 1];
            }
            begin = entryOffsets[0];
            end = entryOffsets[idEnd - idBegin];
        } else if (entryOffsetsFileNames.empty() == false) {
            const BatchReader::ReadRequest &offsetsRequest = offsetsRequests[range - firstRange];
            size_t offsetsPos = (from - firstId) * sizeof(uint64_t);
            const uint64_t *offsets = (const uint64_t *) (offsetsRequest.destination + (offsetsPos - offsetsRequest.fileOffset));
            std::copy(offsets, offsets + (to - from) + 1, entryOffsets.begin() + (from - idBegin) + range - firstRange);
            begin = offsets[0];
            end = offsets[to - from];
        }

        bool isLocalCopy = localCopyFds.empty() == false && isReadingOffsets == false;
        int fd = isLocalCopy ? localCopyFds[fileIdx] : dataFds[fileIdx];
        bool isCompressedHeaders = frameOffsets.empty() == false && isReadingOffsets == false;
        if (isCompressedHeaders && frameOffsets[fileIdx].empty()) {
            size_t fileSize;
            int seekTableFd = S3Client::openFile(dataFileNames[fileIdx], O_RDONLY, &fileSize);
            const size_t footerSize = ZSTD_seekTableFooterSize;
            char footer[footerSize];
            bool isValid = fileSize >= footerSize;
            uint32_t frameCount = 0;
            uint32_t magic = 0;
            if (isValid) {
                FileUtil::preadAll(seekTableFd, dataFileNames[fileIdx].c_str(), footer, footerSize, fileSize - footerSize);
                memcpy(&frameCount, footer, sizeof(uint32_t));
                memcpy(&magic, footer + 5, sizeof(uint32_t));
            }
            size_t seekTableSize = 8 + static_cast<size_t>(frameCount) * 8 + footerSize;
            isValid = isValid && magic == ZSTD_SEEKABLE_MAGICNUMBER && (footer[4] & 0xFC) == 0 && seekTableSize <= fileSize;
            std::vector<uint32_t> seekTable(isValid ? 2 + 2 * static_cast<size_t>(frameCount) : 0);
            if (isValid) {
                FileUtil::preadAll(seekTableFd, dataFileNames[fileIdx].c_str(), (char *) seekTable.data(), seekTable.size() * sizeof(uint32_t), fileSize - seekTableSize);
            }
            isValid = isValid && seekTable[0] == (ZSTD_MAGIC_SKIPPABLE_START | 0xE) && seekTable[1] == seekTableSize - 8;
            FileUtil::closeSharedFd(seekTableFd, dataFileNames[fileIdx]);
            uncompressedFrameSizes[fileIdx] = (isValid && frameCount > 0) ? seekTable[3] : 1;
            frameOffsets[fileIdx].assign(1, 0);
            for (size_t frame = 0; isValid && frame < frameCount; frame++) {
                size_t frameSize = seekTable[3 + 2 * frame];
                isValid = frameSize > 0 && (frameSize == uncompressedFrameSizes[fileIdx] || (frame + 1 == frameCount && frameSize < uncompressedFrameSizes[fileIdx]));
                frameOffsets[fileIdx].push_back(frameOffsets[fileIdx].back() + seekTable[2 + 2 * frame]);
            }
            if (isValid == false || frameOffsets[fileIdx].back() + seekTableSize != fileSize) {
                Debug(Debug::ERROR) << "Invalid zstd seek table in " << dataFileNames[fileIdx] << "\n";
                EXIT(EXIT_FAILURE);
            }
            incrementMemory(frameOffsets[fileIdx].size() * sizeof(size_t));
        }

        size_t alignment = isCompressedHeaders ? uncompressedFrameSizes[fileIdx] : pageSize;
        if (readRequests.empty() || readRequests.back().fd != fd) {
            const char *fileName = isLocalCopy ? (*localCopyNames)[fileIdx].c_str()
                                   : ((fileIdx < dataFileNames.size()) ? dataFileNames[fileIdx].c_str() : entryOffsetsFileNames[fileIdx - dataFileNames.size()].c_str());
            BatchReader::ReadRequest request = { fd, fileName, NULL, begin / alignment * alignment, 0, 0 };
            readRequests.push_back(request);
            requestFirstIds.push_back(from);
        }
        BatchReader::ReadRequest &request = readRequests.back();
        request.minSize = end - request.fileOffset;
        request.size = MathUtil::roundUp(MathUtil::roundUp(end, alignment) - request.fileOffset, pageSize);
        if (isCompressedHeaders) {
            size_t endFrame = (end + alignment - 1) / alignment;
            if (endFrame >= frameOffsets[fileIdx].size()) {
                Debug(Debug::ERROR) << "Header offsets exceed the zstd seek table of " << dataFileNames[fileIdx] << "\n";
                EXIT(EXIT_FAILURE);
            }
            size_t compressedEnd = frameOffsets[fileIdx][endFrame];
            BatchReader::ReadRequest compressedRequest = { fd, request.fileName, NULL, frameOffsets[fileIdx][request.fileOffset / alignment] / pageSize * pageSize, 0, 0 };
            compressedRequest.minSize = compressedEnd - compressedRequest.fileOffset;
            compressedRequest.size = MathUtil::roundUp(compressedEnd, pageSize) - compressedRequest.fileOffset;
            compressedReadRequests.push_back(compressedRequest);
        }
    }

    for (size_t i = 0; i < readRequests.size(); i++) {
        bytes += readRequests[i].size;
    }
    for (size_t i = 0; i < compressedReadRequests.size(); i++) {
        bytes += compressedReadRequests[i].size;
    }
    return bytes;
}

template <typename T> void DBReader<T>::locateIdEntry(size_t id, size_t &block, BatchReader::ReadRequest &entry) {
    size_t fileIdx;
    if (index2dbfile == NULL) {
        const Index &indexEntry = index[findLoadedIndexPos(id)];
        fileIdx = findEntryInDataFile(indexEntry, entry.fileOffset, entry.minSize);
        entry.size = indexEntry.length;
    } else {
        size_t range = findIdRange(id);
        fileIdx = index2dbfile[range];
        entry.fileOffset = getIdOffset(range, id);
        entry.minSize = index[range].length;
        entry.size = entry.minSize;
    }
    entry.fd = bufferedFds[fileIdx];
    if (localBlocks.empty() == false) {
        if (block == SIZE_MAX || id < blockIdOffsets[block] || id >= blockIdOffsets[block + 1]) {
            block = getIdBlock(id);
        }
        entry.fd = localBlocks[block] ? localDataFds[fileIdx] : entry.fd;
    }
    // single entries are too small for S3
    if (blockIdOffsets.empty() == false && entry.fd <= S3Client::OBJECT_FD) {
        block = getIdBlock(id);
        size_t lastId = blockIdOffsets[block + 1] - 1;
        size_t lastRange = findIdRange(lastId);
        entry.fileOffset = getIdOffset(findIdRange(blockIdOffsets[block]), blockIdOffsets[block]);
        entry.minSize = getIdOffset(lastRange, lastId) + index[lastRange].length - entry.fileOffset;
        entry.size = entry.minSize;
    }
    entry.fileName = dataFileNames[fileIdx].c_str();
    entry.destination = NULL;
}

template <typename T> size_t DBReader<T>::planIdReadRequests(const std::vector<DBKeyType> &ids, const std::vector<BatchReader::ReadRequest> *entryRequests,
                                                             std::vector<BatchReader::ReadRequest> &readRequests, std::vector<size_t> &requestFirstIds) {
    readRequests.clear();
    requestFirstIds.clear();
    if (batchReader == NULL) {
        return 0;
    }

    size_t pageSize = Util::getPageSize();
    // merge entries less than a page apart
    size_t block = SIZE_MAX;
    BatchReader::ReadRequest located;
    for (size_t i = 0; i < ids.size(); i++) {
        if (entryRequests == NULL) {
            locateIdEntry(ids[i], block, located);
        }
        const BatchReader::ReadRequest &entry = (entryRequests == NULL) ? located : (*entryRequests)[i];
        size_t begin = entry.fileOffset;
        if (readRequests.empty() || readRequests.back().fd != entry.fd || begin < readRequests.back().fileOffset
            || begin > readRequests.back().fileOffset + readRequests.back().minSize + pageSize) {
            BatchReader::ReadRequest request = { entry.fd, entry.fileName, NULL, begin / pageSize * pageSize, 0, 0 };
            readRequests.push_back(request);
            requestFirstIds.push_back((blockIdOffsets.empty() == false && entry.fd <= S3Client::OBJECT_FD) ? blockIdOffsets[block] : ids[i]);
        }
        BatchReader::ReadRequest &request = readRequests.back();
        request.minSize = std::max(request.minSize, begin + entry.minSize - request.fileOffset);
        request.size = std::max(request.size, MathUtil::roundUp(begin + entry.size, pageSize) - request.fileOffset);
    }
    size_t bytes = 0;
    for (size_t i = 0; i < readRequests.size(); i++) {
        bytes += readRequests[i].size;
    }
    return bytes;
}

template <typename T> bool DBReader<T>::prepareBufferToLoad(EntryReadBuffer &buffer, size_t idBegin, size_t idEnd, const std::vector<DBKeyType> *ids,
                                                             const std::vector<BatchReader::ReadRequest> *entryRequests, size_t freeIdEnd) {
    std::vector<BatchReader::ReadRequest> readRequests;
    std::vector<BatchReader::ReadRequest> compressedReadRequests;
    std::vector<size_t> requestFirstIds;
    // read uncached blocks whole
    const std::vector<DBKeyType> *idsToRead = ids;
    std::vector<DBKeyType> missedIds;
    std::vector<size_t> blocks;
    std::vector<BatchReader::ReadRequest> blockReadRequests;

    if (ids != NULL && blockCacheSize > 0) {
        idsToRead = &missedIds;
        size_t block = SIZE_MAX;
        bool isCached = false;
        for (size_t i = 0; i < ids->size(); i++) {
            if (block == SIZE_MAX || (*ids)[i] < blockIdOffsets[block] || (*ids)[i] >= blockIdOffsets[block + 1]) {
                block = getIdBlock((*ids)[i]);
                isCached = isCachedBlock(block);
                if (isCached == false) {
                    planReadRequests(blockIdOffsets[block], blockIdOffsets[block + 1], false, readRequests, buffer.entryOffsets, buffer.keys, compressedReadRequests, requestFirstIds);
                    BatchReader::ReadRequest &request = readRequests[0];
                    bool isLocal = isLocalBlock(block);
                    if (isLocal) {
                        request.fd = localDataFds[index2dbfile[findIdRange(blockIdOffsets[block])]];
                    }
                    if (isLocal == false || request.size <= localBlockCacheSize) {
                        freeBlocks(std::min(freeIdEnd, static_cast<size_t>(ids->front())), request.size, isLocal, ids->front());
                    }
                    isCached = request.size <= getFreeCacheSize(isLocal);
                    if (isCached) {
                        if (freeBlockBuffers.empty()) {
                            request.destination = allocateReadBuffer(blockBufferSize);
                        } else {
                            request.destination = freeBlockBuffers.back();
                            freeBlockBuffers.pop_back();
                        }
                        blockCacheUsedSize += request.size;
                        localBlockCacheUsedSize += isLocal ? request.size : 0;
                        blocks.push_back(block);
                        blockReadRequests.push_back(request);
                    }
                    releaseBlockBuffers(blockCacheSize);
                }
            }
            if (isCached == false) {
                missedIds.push_back((*ids)[i]);
            }
        }
    }

    // read the offsets first for headers and clusters
    for (bool isReadingOffsets = entryOffsetsFileNames.empty() == false; ; isReadingOffsets = false) {
        size_t bytes;
        if (ids != NULL) {
            bytes = planIdReadRequests(*idsToRead, (idsToRead == ids) ? entryRequests : NULL, readRequests, requestFirstIds);
        } else {
            bytes = planReadRequests(idBegin, idEnd, isReadingOffsets, readRequests, buffer.entryOffsets, buffer.keys, compressedReadRequests, requestFirstIds);
        }
        if (readRequests.empty() && blocks.empty()) {
            return false;
        }
        if (bytes > buffer.allocatedSize) {
            batchReader->waitForReads();
            Util::releasePages(buffer.buffer, buffer.allocatedSize);
            free(buffer.buffer);
            decrementMemory(buffer.allocatedSize);
            buffer.buffer = allocateReadBuffer(bytes);
            buffer.allocatedSize = bytes;
        }
        char *destination = buffer.buffer;
        for (size_t i = 0; i < readRequests.size(); i++) {
            readRequests[i].destination = destination;
            destination += readRequests[i].size;
            // soft-linked FASTA terminator
            if (index2dbfile == NULL && readRequests[i].minSize < readRequests[i].size) {
                readRequests[i].destination[readRequests[i].minSize] = '\0';
            }
        }
        for (size_t i = 0; i < compressedReadRequests.size(); i++) {
            compressedReadRequests[i].destination = destination;
            destination += compressedReadRequests[i].size;
        }
        if (isReadingOffsets == false) {
            break;
        }
        batchReader->readSync(readRequests);
    }

    readRequests.insert(readRequests.end(), blockReadRequests.begin(), blockReadRequests.end());
    buffer.blocks.swap(blocks);
    buffer.readRequests.swap(readRequests);
    buffer.compressedReadRequests.swap(compressedReadRequests);
    buffer.requestFirstIds.swap(requestFirstIds);
    buffer.isIdLoad = ids != NULL;
    buffer.isPrefetched = false;
    buffer.idBegin = idBegin;
    buffer.idEnd = idEnd;
    return true;
}

template <typename T> void DBReader<T>::loadData(size_t idBegin, size_t idEnd, const std::vector<DBKeyType> *ids, size_t freeIdEnd) {
    if (prefetchBuffer.isPrefetched && prefetchBuffer.isIdLoad == (ids != NULL) && prefetchBuffer.idBegin == idBegin && prefetchBuffer.idEnd == idEnd) {
        batchReader->waitForReads();
        prefetchBuffer.isPrefetched = false;
        std::swap(loadedBuffer, prefetchBuffer);
    } else if (prepareBufferToLoad(loadedBuffer, idBegin, idEnd, ids, NULL, freeIdEnd)) {
        batchReader->readSync(frameOffsets.empty() ? loadedBuffer.readRequests : loadedBuffer.compressedReadRequests);
    }
    cacheBlocks(loadedBuffer);
    decompressLoadedBuffer();
}

template <typename T> void DBReader<T>::prefetchData(size_t idBegin, size_t idEnd, const std::vector<DBKeyType> *ids, size_t freeIdEnd, const std::vector<BatchReader::ReadRequest> *entryRequests) {
    if (prepareBufferToLoad(prefetchBuffer, idBegin, idEnd, ids, entryRequests, freeIdEnd)) {
        batchReader->readAsync(frameOffsets.empty() ? prefetchBuffer.readRequests : prefetchBuffer.compressedReadRequests);
        prefetchBuffer.isPrefetched = true;
    }
}

template <typename T> void DBReader<T>::prefetchData(const std::vector<DBKeyType> &ids) {
    // locate the entries in parallel
    if (blockCacheSize == 0) {
#pragma omp single
        {
            prefetchIdRequests.resize(ids.size());
        }
        size_t block = SIZE_MAX;
#pragma omp for schedule(static)
        for (size_t i = 0; i < ids.size(); i++) {
            locateIdEntry(ids[i], block, prefetchIdRequests[i]);
        }
    }
#pragma omp single nowait
    if (ids.empty() == false) {
        prefetchData(ids.front(), ids.back() + 1, &ids, SIZE_MAX, (blockCacheSize == 0) ? &prefetchIdRequests : NULL);
    }
}

template <typename T> std::vector<size_t> DBReader<T>::cachePrefetchedBlocks() {
    std::vector<size_t> blocks;
    if (prefetchBuffer.isPrefetched) {
        prefetchBuffer.isPrefetched = false;
        blocks = prefetchBuffer.blocks;
        cacheBlocks(prefetchBuffer);
    }
    return blocks;
}

template <typename T> void DBReader<T>::openBatchReader() {
    for (size_t fileIdx = 0; fileIdx < dataFileNames.size(); fileIdx++) {
        openDataFile(dataFileNames[fileIdx], totalDataSize, dataFds, bufferedFds);
    }
    batchReader = new BatchReader(threads, dataFds[0]);
}

template <typename T> void DBReader<T>::openMarkedEntries(int indexFd, const std::string &indexFile) {
    openBatchReader();
    markedIndexFd = indexFd;
    markedIndexFile = indexFile;
    entryMarks = new(std::nothrow) uint64_t[size / 64 + 1];
    Util::checkAllocation(entryMarks, "Can not allocate entryMarks memory in DBReader");
    memset(entryMarks, 0, (size / 64 + 1) * sizeof(uint64_t));
}

template <typename T> void DBReader<T>::loadMarkedEntries(size_t bytes, char *buffer, size_t bufferSize) {
    const size_t wordCount = size / 64 + 1;
#pragma omp single
    {
        if (loadedBuffer.allocatedSize > 0) {
            releaseDataPages();
        }
        if (bytes <= bufferSize) {
            loadedBuffer.buffer = buffer;
        } else {
            Util::releasePages(buffer, bufferSize);
            loadedBuffer.buffer = allocateReadBuffer(bytes);
            loadedBuffer.allocatedSize = bytes;
        }
        if (loadedEntries == NULL) {
            loadedEntries = new(std::nothrow) LoadedEntries[wordCount];
            Util::checkAllocation(loadedEntries, "Can not allocate loadedEntries memory in DBReader");
        }
    }
#pragma omp for schedule(static)
    for (size_t word = 0; word < wordCount; word++) {
        loadedEntries[word].marks = entryMarks[word];
        entryMarks[word] = 0;
    }
    if (markedIndexFd >= 0) {
#pragma omp single
        {
            indexSize = 0;
            for (size_t word = 0; word < wordCount; word++) {
                loadedEntries[word].indexOffset = indexSize;
                indexSize += __builtin_popcountll(loadedEntries[word].marks);
            }
            index = (Index *) loadedBuffer.buffer;
        }
        readMarkedEntries(true);
    }

#pragma omp for schedule(static)
    for (size_t word = 0; word < wordCount; word++) {
        loadedEntries[word].bufferOffset = 0;
        for (uint64_t marks = loadedEntries[word].marks; marks != 0; marks &= marks - 1) {
            loadedEntries[word].bufferOffset += index[findLoadedIndexPos(word * 64 + __builtin_ctzll(marks))].length;
        }
    }
#pragma omp single
    {
        size_t bufferOffset = (markedIndexFd >= 0) ? indexSize * sizeof(Index) : 0;
        for (size_t word = 0; word < wordCount; word++) {
            size_t blockSize = loadedEntries[word].bufferOffset;
            loadedEntries[word].bufferOffset = bufferOffset;
            bufferOffset += blockSize;
        }
        if (bufferOffset > bytes) {
            Debug(Debug::ERROR) << "The marked entries of " << dataFileName << " need " << bufferOffset << " bytes, more than the buffer of " << bytes << " bytes\n";
            EXIT(EXIT_FAILURE);
        }
    }
    readMarkedEntries(false);
}

struct EntryCopy {
    size_t fileOffset;
    size_t length;
    char *destination;
};

static void readJoinedEntries(std::vector<EntryCopy> &entries, int fd, int bufferedFd, const char *fileName, char *readBuffer, size_t readBufferSize, size_t readBegin,
                              size_t readEnd, size_t pageSize) {
    if (entries.empty()) {
        return;
    }
    BatchReader::ReadRequest request = { fd, fileName, readBuffer, readBegin, MathUtil::roundUp(readEnd, pageSize) - readBegin, readEnd - readBegin };
    int readError;
    if (request.size > readBufferSize) {
        // one entry longer than the buffer
        FileUtil::preadAll(bufferedFd, fileName, entries[0].destination, entries[0].length, entries[0].fileOffset);
    } else {
        if (BatchReader::preadRequest(request, readError) == false) {
            FileUtil::preadAll(bufferedFd, fileName, readBuffer, readEnd - readBegin, readBegin);
        }
        for (size_t i = 0; i < entries.size(); i++) {
            memcpy(entries[i].destination, readBuffer + (entries[i].fileOffset - readBegin), entries[i].length);
        }
    }
    entries.clear();
}

template <typename T> void DBReader<T>::readMarkedEntries(bool isReadingIndex) {
    std::vector<EntryCopy> entries;
    size_t pageSize = Util::getPageSize();
    int fd = -1;
    int bufferedFd = -1;
    const char *fileName = NULL;
    size_t readBegin = 0;
    size_t readEnd = 0;
    char *readBuffer = allocateReadBuffer(MARKED_READ_SIZE);
#pragma omp for schedule(dynamic, 64) nowait
    for (size_t block = 0; block < size / 64 + 1; block++) {
        char *destination = loadedBuffer.buffer + (isReadingIndex ? loadedEntries[block].indexOffset * sizeof(Index) : loadedEntries[block].bufferOffset);
        for (uint64_t marks = loadedEntries[block].marks; marks != 0; marks &= marks - 1) {
            size_t id = block * 64 + __builtin_ctzll(marks);
            int entryFd = markedIndexFd;
            int entryBufferedFd = markedIndexFd;
            const char *entryFileName = markedIndexFile.c_str();
            EntryCopy entry = { id * sizeof(Index), sizeof(Index), destination };
            size_t entryLength = sizeof(Index);
            if (isReadingIndex == false) {
                const Index &indexEntry = index[findLoadedIndexPos(id)];
                size_t fileIdx = findEntryInDataFile(indexEntry, entry.fileOffset, entry.length);
                entryFd = dataFds[fileIdx];
                entryBufferedFd = bufferedFds[fileIdx];
                entryFileName = dataFileNames[fileIdx].c_str();
                entryLength = indexEntry.length;
                // soft-linked FASTA terminator
                if (entry.length < entryLength) {
                    destination[entry.length] = '\0';
                }
            }
            destination += entryLength;
            if (entries.empty() || entryFd != fd || entry.fileOffset < readBegin || entry.fileOffset > readEnd + 32 * 1024
                || MathUtil::roundUp(std::max(readEnd, entry.fileOffset + entry.length), pageSize) > readBegin + MARKED_READ_SIZE) {
                readJoinedEntries(entries, fd, bufferedFd, fileName, readBuffer, MARKED_READ_SIZE, readBegin, readEnd, pageSize);
                fd = entryFd;
                bufferedFd = entryBufferedFd;
                fileName = entryFileName;
                readBegin = entry.fileOffset / pageSize * pageSize;
                readEnd = 0;
            }
            entries.push_back(entry);
            readEnd = std::max(readEnd, entry.fileOffset + entry.length);
        }
    }
    readJoinedEntries(entries, fd, bufferedFd, fileName, readBuffer, MARKED_READ_SIZE, readBegin, readEnd, pageSize);
    free(readBuffer);
    decrementMemory(MARKED_READ_SIZE);
#pragma omp barrier
}

template <typename T> void DBReader<T>::startLoadData(size_t idBegin, size_t idEnd, size_t readSize) {
    readChunkIdEnd = idEnd;
    readChunkSize = readSize;
    if (prefetchBuffer.isPrefetched && prefetchBuffer.idBegin == idBegin && prefetchBuffer.idEnd == idEnd) {
        loadData(idBegin, idEnd);
    } else if (prepareBufferToLoad(loadedBuffer, idBegin, idEnd, NULL, NULL)) {
        readChunkIdEnd = idBegin;
        waitForLoadedData();
    }
}

template <typename T> size_t DBReader<T>::waitForLoadedData() {
    if (batchReader != NULL) {
        batchReader->waitForReads();
    }
    size_t readIdEnd = readChunkIdEnd;
    if (readIdEnd >= loadedBuffer.idEnd) {
        return readIdEnd;
    }

    size_t idBegin = readIdEnd;
    size_t idEnd = idBegin;
    size_t bytes = 0;
    size_t beginRange = findIdRange(idBegin);
    for (size_t range = beginRange; idEnd < loadedBuffer.idEnd && bytes < readChunkSize; range++) {
        size_t rangeEnd = std::min(getRangeEndId(range), loadedBuffer.idEnd);
        size_t keyCount = std::min(rangeEnd - idEnd, (readChunkSize - bytes + index[range].length - 1) / index[range].length);
        idEnd += keyCount;
        bytes += keyCount * index[range].length;
    }

    size_t pageSize = Util::getPageSize();
    size_t beginOffset = MathUtil::roundUp(getIdOffset(beginRange, idBegin), pageSize);
    size_t endRange = (idEnd < loadedBuffer.idEnd) ? findIdRange(idEnd) : beginRange;
    size_t endOffset = MathUtil::roundUp(getIdOffset(endRange, idEnd), pageSize);

    std::vector<BatchReader::ReadRequest> chunkReadRequests;
    for (size_t i = 0; i < loadedBuffer.readRequests.size(); i++) {
        const BatchReader::ReadRequest &request = loadedBuffer.readRequests[i];
        size_t requestIdBegin = loadedBuffer.requestFirstIds[i];
        size_t requestIdEnd = (i + 1 < loadedBuffer.requestFirstIds.size()) ? loadedBuffer.requestFirstIds[i + 1] : loadedBuffer.idEnd;
        if (requestIdEnd <= idBegin || requestIdBegin >= idEnd) {
            continue;
        }
        size_t begin = (idBegin <= requestIdBegin) ? request.fileOffset : beginOffset;
        size_t end = (idEnd >= requestIdEnd) ? request.fileOffset + request.size : endOffset;
        size_t minEnd = std::min(end, request.fileOffset + request.minSize);
        if (begin < minEnd) {
            BatchReader::ReadRequest chunkReadRequest = { request.fd, request.fileName, request.destination + (begin - request.fileOffset),
                                                         begin, end - begin, minEnd - begin };
            chunkReadRequests.push_back(chunkReadRequest);
        }
    }

    readChunkIdEnd = idEnd;
    batchReader->readAsync(chunkReadRequests);
    return readIdEnd;
}

template <typename T> size_t DBReader<T>::getPrefetchBufferSize(size_t idBegin, size_t idEnd) {
    EntryReadBuffer plan = EntryReadBuffer();
    const size_t bytes = planReadRequests(idBegin, idEnd, false, plan.readRequests, plan.entryOffsets, plan.keys, plan.compressedReadRequests, plan.requestFirstIds);
    return loadedBuffer.allocatedSize + std::max(prefetchBuffer.allocatedSize, bytes);
}

template <typename T> void DBReader<T>::loadData(const std::vector<DBKeyType> &ids, size_t freeIdEnd) {
    if (ids.empty() == false) {
        loadData(ids.front(), ids.back() + 1, &ids, freeIdEnd);
    }
}

template <typename T> void DBReader<T>::cacheBlocks(EntryReadBuffer &buffer) {
    if (buffer.blocks.empty()) {
        return;
    }
    batchReader->waitForReads();
    size_t firstBlockRequest = buffer.readRequests.size() - buffer.blocks.size();
    for (size_t i = 0; i < buffer.blocks.size(); i++) {
        cachedBlocks[buffer.blocks[i]] = buffer.readRequests[firstBlockRequest + i];
        firstCachedBlock = std::min(firstCachedBlock, buffer.blocks[i]);
    }
    buffer.readRequests.resize(firstBlockRequest);
    buffer.blocks.clear();
}

template <typename T> int DBReader<T>::writeLoadedData(const std::vector<int> &fds) {
    for (size_t i = 0; i < loadedBuffer.readRequests.size(); i++) {
        const BatchReader::ReadRequest &request = loadedBuffer.readRequests[i];
        int fd = fds[index2dbfile[findIdRange(loadedBuffer.requestFirstIds[i])]];
        int writeError = 0;
        FileUtil::setDirectIo(fd, true);
        // the next load rewrites a shared last page
        if (FileUtil::tryPwriteAll(fd, request.destination, request.size, request.fileOffset, writeError) < request.size) {
            return writeError;
        }
    }
    return 0;
}

template <typename T> void DBReader<T>::openLocalDataFiles(const std::string &localDataFileName) {
    for (size_t fileIdx = 0; fileIdx < dataFileNames.size(); fileIdx++) {
        std::string fileName = localDataFileName + dataFileNames[fileIdx].substr(strlen(dataFileName));
        openDataFile(fileName, FileUtil::getFileSize(fileName), localDataFds, localBufferedFds);
    }
    localBlocks.assign(blockIdOffsets.size() - 1, 0);
}

template <typename T> void DBReader<T>::setLocalBlock(size_t block, bool isLocal) {
    localBlocks[block] = isLocal;
    // count a cached or prefetched block as local
    size_t cachedSize = isCachedBlock(block) ? cachedBlocks[block].size : 0;
    size_t firstBlockRequest = prefetchBuffer.readRequests.size() - prefetchBuffer.blocks.size();
    for (size_t i = 0; i < prefetchBuffer.blocks.size(); i++) {
        cachedSize += (prefetchBuffer.blocks[i] == block) ? prefetchBuffer.readRequests[firstBlockRequest + i].size : 0;
    }
    localBlockCacheUsedSize = isLocal ? localBlockCacheUsedSize + cachedSize : localBlockCacheUsedSize - cachedSize;
}

template <typename T> void DBReader<T>::setBlockCacheSize(size_t cacheSize) {
    blockCacheSize = cacheSize;
    releaseBlockBuffers(blockCacheSize);
    if (blockIdOffsets.empty() == false) {
        cachedBlocks.resize((cacheSize > 0) ? blockIdOffsets.size() - 1 : cachedBlocks.size());
        return;
    }
    blockBufferSize = MathUtil::roundUp(BatchReader::MAX_READ_REQUEST_SIZE + maxSeqLen, Util::getPageSize());
    unsigned int fileIdx = UINT_MAX;
    size_t block = 0;
    for (size_t range = 0; range < indexSize; range++) {
        size_t firstId = indexIdToNum(&index[range].id);
        size_t count = getRangeEndId(range) - firstId;
        for (size_t i = 0; i < count;) {
            size_t entryBlock = getIdOffset(range, firstId + i) / BatchReader::MAX_READ_REQUEST_SIZE;
            if (index2dbfile[range] != fileIdx || entryBlock != block) {
                blockIdOffsets.push_back(firstId + i);
                fileIdx = index2dbfile[range];
                block = entryBlock;
            }
            // first entry of the next block
            i = ((entryBlock + 1) * BatchReader::MAX_READ_REQUEST_SIZE - index[range].offset + index[range].length - 1) / index[range].length;
        }
    }
    blockIdOffsets.push_back(size);
    blockPins.assign(blockIdOffsets.size() - 1, 0);
    cachedBlocks.resize((cacheSize > 0) ? blockIdOffsets.size() - 1 : 0);
    incrementMemory(blockIdOffsets.size() * sizeof(size_t) + blockPins.size() * sizeof(unsigned int));
}

template <typename T> size_t DBReader<T>::getIdBlock(size_t id) const {
    return std::upper_bound(blockIdOffsets.begin(), blockIdOffsets.end(), id) - blockIdOffsets.begin() - 1;
}

template <typename T> void DBReader<T>::freeBlocks(size_t idEnd, size_t neededSize, bool isLocal, size_t loadId) {
    while (firstCachedBlock < cachedBlocks.size() && isCachedBlock(firstCachedBlock) == false) {
        firstCachedBlock++;
    }
    for (size_t block = firstCachedBlock; block < cachedBlocks.size() && neededSize > getFreeCacheSize(isLocal); block++) {
        if (isCachedBlock(block) == false) {
            continue;
        }
        bool isFreeLocal = isLocal == false && localBlockCacheUsedSize > localBlockCacheSize && isLocalBlock(block) && blockIdOffsets[block + 1] <= loadId;
        if (blockIdOffsets[block + 1] > idEnd && isFreeLocal == false) {
            break;
        }
        if (__atomic_load_n(&blockPins[block], __ATOMIC_ACQUIRE) == 0) {
            freeBlockBuffers.push_back(cachedBlocks[block].destination);
            blockCacheUsedSize -= cachedBlocks[block].size;
            localBlockCacheUsedSize -= isLocalBlock(block) ? cachedBlocks[block].size : 0;
            cachedBlocks[block].destination = NULL;
        }
    }
}

// blocks and free buffers share the cache
template <typename T> void DBReader<T>::releaseBlockBuffers(size_t cacheSize) {
    const size_t count = freeBlockBuffers.size();
    size_t kept = count;
    while (kept > 0 && blockCacheUsedSize + kept * blockBufferSize > cacheSize) {
        kept--;
    }
    // no other queued task runs under the lock of the caller
#pragma omp task if (0)
#pragma omp taskloop grainsize(1)
    for (size_t i = kept; i < count; i++) {
        Util::releasePages(freeBlockBuffers[i], blockBufferSize);
        free(freeBlockBuffers[i]);
    }
    decrementMemory((count - kept) * blockBufferSize);
    freeBlockBuffers.resize(kept);
}

template <typename T> size_t DBReader<T>::getFreeCacheSize(bool isLocal) const {
    size_t freeSize = blockCacheSize - std::min(blockCacheSize, blockCacheUsedSize);
    return isLocal ? std::min(freeSize, localBlockCacheSize - std::min(localBlockCacheSize, localBlockCacheUsedSize)) : freeSize;
}

template <typename T> void DBReader<T>::decompressLoadedBuffer() {
    if (frameOffsets.empty() || loadedBuffer.readRequests.empty()) {
        return;
    }
    // one header read request per range
    size_t firstRange = findIdRange(loadedBuffer.idBegin);
    std::vector<std::pair<size_t, size_t> > requestFrames;
    for (size_t i = 0; i < loadedBuffer.readRequests.size(); i++) {
        const BatchReader::ReadRequest &request = loadedBuffer.readRequests[i];
        size_t frameSize = uncompressedFrameSizes[index2dbfile[firstRange + i]];
        for (size_t frame = request.fileOffset / frameSize; frame * frameSize < request.fileOffset + request.minSize; frame++) {
            requestFrames.push_back(std::make_pair(i, frame));
        }
    }

#pragma omp parallel num_threads(threads)
    {
        unsigned int thread_idx = 0;
#ifdef OPENMP
        thread_idx = (unsigned int) omp_get_thread_num();
#endif
#pragma omp for schedule(dynamic, 1)
        for (size_t i = 0; i < requestFrames.size(); i++) {
            size_t requestIdx = requestFrames[i].first;
            size_t frame = requestFrames[i].second;
            const BatchReader::ReadRequest &request = loadedBuffer.readRequests[requestIdx];
            const BatchReader::ReadRequest &compressedRequest = loadedBuffer.compressedReadRequests[requestIdx];
            size_t fileIdx = index2dbfile[firstRange + requestIdx];
            size_t frameSize = uncompressedFrameSizes[fileIdx];
            size_t compressedOffset = frameOffsets[fileIdx][frame];
            size_t size = ZSTD_decompressDCtx(dstream[thread_idx], request.destination + (frame * frameSize - request.fileOffset), frameSize,
                                                    compressedRequest.destination + (compressedOffset - compressedRequest.fileOffset), frameOffsets[fileIdx][frame + 1] - compressedOffset);
            if (ZSTD_isError(size) || size < std::min(frameSize, request.fileOffset + request.minSize - frame * frameSize)) {
                Debug(Debug::ERROR) << "Cannot decompress " << request.fileName << ": " << (ZSTD_isError(size) ? ZSTD_getErrorName(size) : "frame is shorter than its seek table entry") << "\n";
                EXIT(EXIT_FAILURE);
            }
        }
    }
}

template <typename T> char* DBReader<T>::getDataFromLoadedBuffer(size_t id) {
    if (loadedEntries != NULL && ((loadedEntries[id / 64].marks >> (id % 64)) & 1) != 0) {
        size_t bufferOffset = loadedEntries[id / 64].bufferOffset;
        for (uint64_t marks = loadedEntries[id / 64].marks & ((1ull << (id % 64)) - 1); marks != 0; marks &= marks - 1) {
            bufferOffset += index[findLoadedIndexPos(id / 64 * 64 + __builtin_ctzll(marks))].length;
        }
        return loadedBuffer.buffer + bufferOffset;
    }
    LoadedBufferCursor cursor;
    return getDataFromLoadedBuffer(id, cursor);
}

template <typename T> char* DBReader<T>::getDataFromLoadedBuffer(size_t id, LoadedBufferCursor &cursor) {
    if (batchReader != NULL && id < size) {
        size_t fileIdx;
        size_t fileOffset;
        size_t length;
        if (index2dbfile == NULL) {
            fileIdx = findEntryInDataFile(index[findLoadedIndexPos(id)], fileOffset, length);
        } else {
            length = getSeqLenFromRange(cursor.range, id) + 2;
            fileIdx = index2dbfile[cursor.range];
            fileOffset = getIdOffset(cursor.range, id);
        }
        if (entryOffsetsFileNames.empty() == false) {
            size_t pos = findLoadedEntryOffsetsPos(id);
            fileOffset = loadedBuffer.entryOffsets[pos];
            length = loadedBuffer.entryOffsets[pos + 1] - fileOffset;
        }
        if (cachedBlocks.empty() == false || localBlocks.empty() == false) {
            if (cursor.block == SIZE_MAX || id < blockIdOffsets[cursor.block] || id >= blockIdOffsets[cursor.block + 1]) {
                cursor.block = getIdBlock(id);
                cursor.cachedBlock = isCachedBlock(cursor.block) ? &cachedBlocks[cursor.block] : NULL;
            }
            if (cursor.cachedBlock != NULL) {
                return cursor.cachedBlock->destination + (fileOffset - cursor.cachedBlock->fileOffset);
            }
        }
        const std::vector<int> &fds = loadedBuffer.isIdLoad ? (isLocalBlock(cursor.block) ? localDataFds : bufferedFds) : (localCopyFds.empty() ? dataFds : localCopyFds);
        int fd = fds[fileIdx];
        const std::vector<size_t> &firstIds = loadedBuffer.requestFirstIds;
        size_t &requestEnd = cursor.requestEnd;
        if (requestEnd < firstIds.size() && firstIds[requestEnd] <= id) {
            requestEnd++;
        }
        if (requestEnd > firstIds.size() || (requestEnd > 0 && firstIds[requestEnd - 1] > id) || (requestEnd < firstIds.size() && firstIds[requestEnd] <= id)) {
            requestEnd = std::upper_bound(firstIds.begin(), firstIds.end(), id) - firstIds.begin();
        }
        if (requestEnd > 0) {
            const BatchReader::ReadRequest &request = loadedBuffer.readRequests[requestEnd - 1];
            if (request.fd == fd && fileOffset >= request.fileOffset && fileOffset + length <= request.fileOffset + request.minSize) {
                return request.destination + (fileOffset - request.fileOffset);
            }
        }
    }
    return NULL;
}

template<typename T>
bool DBReader<T>::readIndex(char *data, size_t indexDataSize, Index *index, size_t & dataSize) {
    size_t threadCnt = 1;
#ifdef OPENMP
    threadCnt = static_cast<size_t>(std::max(threads, 1));
#endif
    // split the index into whole lines per thread
    std::vector<size_t> dataOffsets(threadCnt + 1, indexDataSize);
    dataOffsets[0] = 0;
    for (size_t thread = 1; thread < threadCnt; thread++) {
        size_t pos = std::max(dataOffsets[thread - 1], indexDataSize / threadCnt * thread);
        while (pos > 0 && pos < indexDataSize && data[pos - 1] != '\n') {
            pos++;
        }
        dataOffsets[thread] = pos;
    }
    std::vector<size_t> entryOffsets(threadCnt + 1, 0);
#pragma omp parallel for schedule(static, 1) num_threads(threadCnt)
    for (size_t thread = 0; thread < threadCnt; thread++) {
        size_t begin = dataOffsets[thread];
        size_t end = dataOffsets[thread + 1];
        entryOffsets[thread + 1] = std::count(data + begin, data + end, '\n') + ((end > begin && data[end - 1] != '\n') ? 1 : 0);
    }
    std::partial_sum(entryOffsets.begin(), entryOffsets.end(), entryOffsets.begin());
    if (entryOffsets[threadCnt] > this->size) {
        Debug(Debug::ERROR) << "Corrupt memory, too many entries: " << entryOffsets[threadCnt] << " > " << this->size << "\n";
        EXIT(EXIT_FAILURE);
    }

    size_t isSortedById = true;
    size_t localMaxSeqLen = 0;
    size_t localDataSize = 0;
    DBKeyType localLastKey = 0;
#pragma omp parallel for schedule(static, 1) num_threads(threadCnt) reduction(max: localMaxSeqLen, localLastKey) reduction(+: localDataSize) reduction(min:isSortedById)
    for (size_t thread = 0; thread < threadCnt; thread++) {
        char *indexDataChar = data + dataOffsets[thread];
        const char *cols[3];
        T prevId = T(); // makes 0 or empty string
        for (size_t id = entryOffsets[thread]; id < entryOffsets[thread + 1]; id++) {
            Util::getWordsOfLine(indexDataChar, cols, 3);
            readIndexId(&index[id].id, indexDataChar, cols);
            isSortedById *= (index[id].id >= prevId);
            size_t offset = Util::fast_atoi<size_t>(cols[1]);
            size_t length = Util::fast_atoi<size_t>(cols[2]);
            localDataSize += length;
            index[id].offset = offset;
            index[id].length = length;
            localMaxSeqLen = std::max(length, localMaxSeqLen);
            indexDataChar = Util::skipLine(indexDataChar);
            localLastKey = std::max(localLastKey, indexIdToNum(&index[id].id));
            prevId = index[id].id;
        }
    }
    // each thread compared only the ids of its own entries
    for (size_t thread = 1; thread < threadCnt; thread++) {
        size_t id = entryOffsets[thread];
        if (id > 0 && id < entryOffsets[threadCnt]) {
            isSortedById *= (index[id].id >= index[id - 1].id);
        }
    }
    dataSize = localDataSize;
    maxSeqLen = localMaxSeqLen;
    lastKey = localLastKey;
    return isSortedById;
}

template <typename T> void DBReader<T>::loadIndex(char *indexDataChar, size_t indexDataSize) {
    MemoryMapped indexData;
    if (indexDataChar == NULL) {
        indexDataChar = mapIndexData(indexData);
        indexDataSize = indexData.size();
    }
    indexSize = size;
    index = new(std::nothrow) Index[indexSize];
    Util::checkAllocation(index, "Cannot allocate index memory in DBReader");
    incrementMemory(sizeof(Index) * indexSize);

    bool isSortedById = readIndex(indexDataChar, indexDataSize, index, dataSize);

    // sortIndex also handles access modes that don't require sorting
    sortIndex(isSortedById);

    size_t prevOffset = 0; // makes 0 or empty string
    sortedByOffset = true;
    for (size_t i = 0; i < size; i++) {
        sortedByOffset = sortedByOffset && index[i].offset >= prevOffset;
        prevOffset = index[i].offset;
    }
    indexData.close();
}

template <typename T> void DBReader<T>::loadIndex(int fd, const std::string &fileName, size_t first, size_t end) {
    if (end - first != indexSize) {
        delete[] index;
        decrementMemory(sizeof(Index) * indexSize);
        index = new(std::nothrow) Index[end - first];
        Util::checkAllocation(index, "Cannot allocate index memory in DBReader");
        incrementMemory(sizeof(Index) * (end - first));
    }
    FileUtil::preadAll(fd, fileName.c_str(), (char *) index, (end - first) * sizeof(Index), first * sizeof(Index));
    indexFirst = first;
    indexSize = end - first;
}

template <typename T> char *DBReader<T>::mapIndexData(MemoryMapped &indexData) {
    if (indexData.open(indexFileName, MemoryMapped::WholeFile, MemoryMapped::SequentialScan) == false) {
        Debug(Debug::ERROR) << "Cannot open index file " << indexFileName << "\n";
        EXIT(EXIT_FAILURE);
    }
    return (char *) indexData.getData();
}

template <typename T> void DBReader<T>::readIndexLines(char *data, size_t begin, size_t end, std::vector<Index> &records) {
    records.clear();
    char *line = data + begin;
    while (line > data && line[-1] != '\n') {
        line--;
    }
    const char *cols[3];
    for (char *lineEnd; (lineEnd = (char *) memchr(line, '\n', (data + end) - line)) != NULL; line = lineEnd + 1) {
        Util::getWordsOfLine(line, cols, 3);
        Index record;
        readIndexId(&record.id, line, cols);
        record.offset = Util::fast_atoi<size_t>(cols[1]);
        record.length = Util::fast_atoi<size_t>(cols[2]);
        records.push_back(record);
    }
}

template<typename T> T DBReader<T>::getLastKey() {
    return lastKey;
}

template<>
void DBReader<std::string>::readIndexId(std::string* id, char* line, const char** cols){
    ptrdiff_t keySize =  ((cols[1] - 1) - line) ;
    id->assign(line, keySize);
}
template<>
void DBReader<DBKeyType>::readIndexId(DBKeyType* id, char*, const char** cols) {
    *id = Util::fast_atoi<DBKeyType>(cols[0]);
}

template<>
DBKeyType DBReader<std::string>::indexIdToNum(std::string * id){
    return id->size();
}
template<>
DBKeyType DBReader<DBKeyType>::indexIdToNum(DBKeyType * id) {
    return *id;
}

template <typename T> size_t DBReader<T>::getIdOffset(size_t range, size_t id) {
    return index[range].offset + (id - indexIdToNum(&index[range].id)) * index[range].length;
}

template <typename T> char *DBReader<T>::allocateReadBuffer(size_t bytes) {
    incrementMemory(bytes);
    return static_cast<char *>(mem_align(Util::getPageSize(), bytes));
}

template <typename T> void DBReader<T>::unmapData() {
    if (dataMapped == true) {
        for(size_t fileIdx = 0; fileIdx < dataFileNames.size(); fileIdx++) {
            size_t fileSize = dataSizeOffset[fileIdx+1] -dataSizeOffset[fileIdx];
            if(fileSize > 0) {
                if (didMlock == true) {
                    munlock(dataFiles[fileIdx], fileSize);
                }
                if ((dataMode & USE_FREAD) == 0) {
                    if (munmap(dataFiles[fileIdx], fileSize) < 0) {
                        Debug(Debug::ERROR) << "Failed to munmap memory dataSize=" << fileSize << " File=" << dataFileName
                                            << "\n";
                        EXIT(EXIT_FAILURE);
                    }
                } else {
                    free(dataFiles[fileIdx]);
                    decrementMemory(dataSize);
                }
            }
        }
    }

    didMlock = false;
    dataMapped = false;
}

template <typename T>  size_t DBReader<T>::getDataOffset(T i) {
    size_t id = bsearch(index, size, i);
    return index[id].offset;
}

template <>
size_t DBReader<DBKeyType>::indexMemorySize(const DBReader<DBKeyType> &idx) {
    size_t memSize = // size + dataSize
            2 * sizeof(size_t)
            // maxSeqLen + lastKey + dbtype
            + sizeof(DBKeyType) + sizeof(int) + sizeof(unsigned int)
            // index
            + idx.size * sizeof(DBReader<DBKeyType>::Index);

    return memSize;
}

template <>
char* DBReader<DBKeyType>::serialize(const DBReader<DBKeyType> &idx) {
    char* data = (char*) malloc(indexMemorySize(idx));
    char* p = data;
    memcpy(p, &idx.size, sizeof(size_t));
    p += sizeof(size_t);
    memcpy(p, &idx.dataSize, sizeof(size_t));
    p += sizeof(size_t);
    memcpy(p, &idx.lastKey, sizeof(DBKeyType));
    p += sizeof(DBKeyType);
    memcpy(p, &idx.dbtype, sizeof(int));
    p += sizeof(int);
    unsigned int maxSeqLen = idx.maxSeqLen;
    memcpy(p, &maxSeqLen, sizeof(unsigned int));
    p += sizeof(unsigned int);
    memcpy(p, idx.index, idx.size * sizeof(DBReader<DBKeyType>::Index));
    p += idx.size * sizeof(DBReader<DBKeyType>::Index);
    return data;
}

template <>
DBReader<DBKeyType> *DBReader<DBKeyType>::unserialize(const char* data, int threads) {
    const char* p = data;
    size_t size = *((size_t*)p);
    p += sizeof(size_t);
    size_t dataSize = *((size_t*)p);
    p += sizeof(size_t);
    DBKeyType lastKey = *((DBKeyType*)p);
    p += sizeof(DBKeyType);
    int dbType = *((int*)p);
    p += sizeof(int);
    unsigned int maxSeqLen = *((unsigned int*)p);
    p += sizeof(unsigned int);
    DBReader<DBKeyType>::Index *idx = (DBReader<DBKeyType>::Index *)p;
    p += size * sizeof(DBReader<DBKeyType>::Index);

    return new DBReader<DBKeyType>(idx, size, dataSize, lastKey, dbType, maxSeqLen, threads);
}

template<typename T>
void DBReader<T>::setData(char *data, size_t dataSize) {
    if(dataFiles == NULL){
        dataFiles = new char*[1];
        dataSizeOffset = new size_t[2];
        dataSizeOffset[0] = 0;
        dataSizeOffset[1] = dataSize;
        totalDataSize = dataSize;
        dataFileCnt = 1;
        dataFiles[0] = data;
    }else{
        Debug(Debug::ERROR) << "DataFiles is already set." << "\n";
        EXIT(EXIT_FAILURE);
    }
}

template<typename T>
void DBReader<T>::setMode(const int mode) {
    this->dataMode = mode;
}

template<typename T>
size_t DBReader<T>::getOffset(size_t id) {
    if (id >= size){
        Debug(Debug::ERROR) << "Invalid database read for id=" << id << ", database index=" << indexFileName << "\n";
        Debug(Debug::ERROR) << "getOffset: local id (" << id << ") >= db size (" << size << ")\n";
        EXIT(EXIT_FAILURE);
    }
    if (deltaReader != NULL) {
        return id;
    }
    if (local2id != NULL) {
        id = local2id[id];
    }
    return index[id].offset;
}

template<typename T>
size_t DBReader<T>::findNextOffsetid(size_t id) {
    if (deltaReader != NULL) {
        return id + 1;
    }
    size_t idOffset = getOffset(id);
    size_t nextOffset = SIZE_MAX;
    for(size_t i = 0; i < size; i++){
        if(index[i].offset > idOffset && index[i].offset < nextOffset){
            nextOffset=index[i].offset;
        }
    }
    // if the offset is the last element in the index
    if(nextOffset == SIZE_MAX){
        nextOffset = dataSizeOffset[dataFileCnt];
    }
    return nextOffset;
}

template<typename T>
int DBReader<T>::isCompressed(int dbtype) {
    return (dbtype & (1 << 31)) ? COMPRESSED : UNCOMPRESSED;
}


template <typename T> void DBReader<T>::releaseDataPages() {
    if (batchReader != NULL) {
        batchReader->waitForReads();
        freeBlocks(size, SIZE_MAX);
        releaseBlockBuffers(0);

        if (loadedBuffer.allocatedSize > 0) {
            Util::releasePages(loadedBuffer.buffer, loadedBuffer.allocatedSize);
            free(loadedBuffer.buffer);
            decrementMemory(loadedBuffer.allocatedSize);
        }
        loadedBuffer = EntryReadBuffer();
        Util::releasePages(prefetchBuffer.buffer, prefetchBuffer.allocatedSize);
        free(prefetchBuffer.buffer);
        decrementMemory(prefetchBuffer.allocatedSize);
        prefetchBuffer = EntryReadBuffer();
        delete[] loadedEntries;
        loadedEntries = NULL;
        if (markedIndexFd >= 0) {
            index = NULL;
            indexSize = 0;
        }
        return;
    }
#ifdef MADV_DONTNEED
    // glibc ignores POSIX_MADV_DONTNEED
    if (dataMapped == false || (dataMode & USE_FREAD) || (dataMode & USE_WRITABLE)) {
        return;
    }
    for (size_t i = 0; i < dataFileCnt; i++) {
        madvise(dataFiles[i], dataSizeOffset[i + 1] - dataSizeOffset[i], MADV_DONTNEED);
    }
#endif
}

template<typename T>
void DBReader<T>::setSequentialAdvice() {
    for(size_t i = 0; i < dataFileCnt; i++){
        size_t dataSize = dataSizeOffset[i+1] - dataSizeOffset[i];
        Util::madviseLogged(dataFiles[i], dataSize, POSIX_MADV_SEQUENTIAL, dataFileName);
    }
}

template<typename T>
void DBReader<T>::readLookup(char *data, size_t dataSize, DBReader::LookupEntry *lookup) {
    size_t i = 0;
    size_t currPos = 0;
    char* lookupData = (char *) data;
    const char * cols[3];
    while (currPos < dataSize){
        if (i >= this->lookupSize) {
            Debug(Debug::ERROR) << "Corrupt memory, too many entries!\n";
            EXIT(EXIT_FAILURE);
        }
        Util::getWordsOfLine(lookupData, cols, 3);
        lookup[i].id = Util::fast_atoi<size_t>(cols[0]);
        lookup[i].entryName = std::string(cols[1], (cols[2] - cols[1]) - 1);
        lookup[i].fileNumber = Util::fast_atoi<DBKeyType>(cols[2]);
        lookupData = Util::skipLine(lookupData);

        currPos = lookupData - (char *) data;

        i++;
    }
}

template <typename T>
void DBReader<T>::readSource(char *data, size_t dataSize, DBReader::SourceEntry *source) {
    size_t i=0;
    size_t currPos = 0;
    char* sourceData = (char *) data;
    const char * cols[3];
    while (currPos < dataSize){
        if (i >= this->sourceSize) {
            Debug(Debug::ERROR) << "Corrupt memory, too many entries!\n";
            EXIT(EXIT_FAILURE);
        }
        Util::getFieldsOfLine(sourceData, cols, 3);
        source[i].id = Util::fast_atoi<size_t>(cols[0]);
        std::string fileName = std::string(cols[1], (cols[2] - cols[1]));
        size_t lastDotPosition = fileName.rfind('.');

        if (lastDotPosition != std::string::npos) {
            fileName = fileName.substr(0, lastDotPosition);
        }
        source[i].fileName = fileName;
        sourceData = Util::skipLine(sourceData);

        currPos = sourceData - (char *) data;

        i++;
    }
}

// TODO: Move to DbUtils?

// linfinity node files
static const char *LINFINITY_NODE_SUFFIXES[] = { ".index", ".bits", ".member_sizes", ".seed_member_requests" };

template<typename T>
void DBReader<T>::moveDatafiles(const std::vector<std::string>& files, const std::string& destination) {
    // a killed move starts again at file 0
    for (size_t i = files.size(); i-- > 0;) {
        std::string extention = files[i].substr(files[i].find_last_of(".") + 1);
        if (Util::isNumber(extention)) {
            std::string dst = (destination + "." + extention);
            FileUtil::move(files[i].c_str(), dst.c_str());
        } else {
            if (files.size() > 1) {
                Debug(Debug::ERROR) << "Both merged and unmerged database exist at the same path\n";
                EXIT(EXIT_FAILURE);
            }
            
            FileUtil::move(files[i].c_str(), destination.c_str());
        }
    }
}

template<typename T>
void DBReader<T>::moveDb(const std::string &srcDbName, const std::string &dstDbName) {
    std::vector<std::string> files = FileUtil::findDatafiles(srcDbName.c_str());
    moveDatafiles(files, dstDbName);

    for (size_t i = 0; i < ARRAY_SIZE(LINFINITY_NODE_SUFFIXES); i++) {
        moveDatafiles(FileUtil::findDatafiles((srcDbName + LINFINITY_NODE_SUFFIXES[i]).c_str()), dstDbName + LINFINITY_NODE_SUFFIXES[i]);
    }
    const char *suffixes[] = { ".index", ".dbtype", ".lookup", ".file_keys", ".partitions" };
    for (size_t i = 0; i < ARRAY_SIZE(suffixes); i++) {
        if (FileUtil::fileExists((srcDbName + suffixes[i]).c_str())) {
            FileUtil::move((srcDbName + suffixes[i]).c_str(), (dstDbName + suffixes[i]).c_str());
        }
    }
}

template<typename T>
void DBReader<T>::removeDb(const std::string &databaseName){
    std::vector<std::string> files = FileUtil::findDatafiles(databaseName.c_str());
    // S3Client removes the segments of one file in parallel
#pragma omp parallel for schedule(dynamic, 1) if (S3Client::isEnabled() == false)
    for (size_t i = 0; i < files.size(); ++i) {
        S3Client::removeFile(files[i]);
    }
    // linfinity prefilter and exchange files in S3
    if (S3Client::isEnabled()) {
        S3Client::removeFiles(databaseName + ".");
    }
    for (size_t suffix = 0; suffix < ARRAY_SIZE(LINFINITY_NODE_SUFFIXES); suffix++) {
        std::vector<std::string> nodeFiles = FileUtil::findDatafiles((databaseName + LINFINITY_NODE_SUFFIXES[suffix]).c_str());
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < nodeFiles.size(); ++i) {
            FileUtil::remove(nodeFiles[i].c_str());
        }
    }
    const char *suffixes[] = { ".index", ".dbtype", ".source", ".lookup", ".partitions", ".file_keys", ".merged" };
    for (size_t suffix = 0; suffix < ARRAY_SIZE(suffixes); suffix++) {
        std::string file = databaseName + suffixes[suffix];
        if (FileUtil::fileExists(file.c_str())) {
            FileUtil::remove(file.c_str());
        }
    }
}

typedef void (*DbAction)(const std::string &, const std::string &);
void copyLinkDb(const std::string &databaseName, const std::string &outDb, DBFiles::Files dbFilesFlags, DbAction action) {
    if (dbFilesFlags & DBFiles::DATA) {
        std::vector<std::string> names = FileUtil::findDatafiles(databaseName.c_str());
        if (names.size() == 1 && names[0] == databaseName) {
            action(names[0], outDb);
        } else {
            for (size_t i = 0; i < names.size(); i++) {
                std::string::size_type idx = names[i].rfind('.');
                std::string ext;
                if (idx != std::string::npos) {
                    ext = names[i].substr(idx);
                } else {
                    Debug(Debug::ERROR) << "File extension was not found but it is expected to be there!\n"
                                        << "Filename: " << names[i] << ".\n";
                    EXIT(EXIT_FAILURE);
                }
                action(names[i], outDb + ext);
            }
        }
    }

    struct DBSuffix {
        DBFiles::Files flag;
        const char* suffix;
    };

    const DBSuffix suffices[] = {
        { DBFiles::DATA_INDEX,    ".index"            },
        { DBFiles::DATA_INDEX,    ".bits"             },
        { DBFiles::DATA_INDEX,    ".member_sizes"     },
        { DBFiles::DATA_INDEX,    ".seed_member_requests" },
        { DBFiles::DATA_INDEX,    ".partitions"       },
        { DBFiles::DATA_DBTYPE,   ".dbtype"           },
        { DBFiles::HEADER,        "_h"                },
        { DBFiles::HEADER_INDEX,  "_h.index"          },
        { DBFiles::HEADER_INDEX,  ".file_keys"        },
        { DBFiles::HEADER_DBTYPE, "_h.dbtype"         },
        { DBFiles::LOOKUP,        ".lookup"           },
        { DBFiles::SOURCE,        ".source"           },
        { DBFiles::TAX_MAPPING,   "_mapping"          },
        { DBFiles::TAX_NAMES,     "_names.dmp"        },
        { DBFiles::TAX_NODES,     "_nodes.dmp"        },
        { DBFiles::TAX_MERGED,    "_merged.dmp"       },
        { DBFiles::TAX_MERGED,    "_taxonomy"         },
        { DBFiles::CA3M_DATA,     "_ca3m.ffdata"      },
        { DBFiles::CA3M_INDEX,    "_ca3m.ffindex"     },
        { DBFiles::CA3M_SEQ,      "_sequence.ffdata"  },
        { DBFiles::CA3M_SEQ_IDX,  "_sequence.ffindex" },
        { DBFiles::CA3M_HDR,      "_header.ffdata"    },
        { DBFiles::CA3M_HDR_IDX,  "_header.ffindex"   },
    };

    // keep the file numbers of linfinity files
    for (size_t i = 0; i < ARRAY_SIZE(suffices); ++i) {
        if (dbFilesFlags & suffices[i].flag) {
            std::vector<std::string> names = FileUtil::findDatafiles((databaseName + suffices[i].suffix).c_str());
            for (size_t j = 0; j < names.size(); j++) {
                action(names[j], outDb + names[j].substr(databaseName.size()));
            }
        }
    }
}

template<typename T>
void DBReader<T>::aliasDb(const std::string &databaseName, const std::string &alias, DBFiles::Files dbFilesFlags) {
    copyLinkDb(databaseName, alias, dbFilesFlags, FileUtil::symlinkAlias);
}

template<typename T>
void DBReader<T>::softlinkDb(const std::string &databaseName, const std::string &outDb, DBFiles::Files dbFilesFlags) {
    copyLinkDb(databaseName, outDb, dbFilesFlags, FileUtil::symlinkAbs);
}

template<typename T>
void DBReader<T>::copyDb(const std::string &databaseName, const std::string &outDb, DBFiles::Files dbFilesFlags) {
    copyLinkDb(databaseName, outDb, dbFilesFlags, FileUtil::copyFile);
}

template<typename T>
std::vector<size_t> DBReader<T>::getFileKeyOffsets(size_t fileCount) {
    size_t dataFileCount = FileUtil::findDatafiles(dataFileName).size();
    if (dataFileCount != fileCount) {
        Debug(Debug::ERROR) << "Database " << dataFileName << " was created on " << dataFileCount << " nodes, but this step runs on " << fileCount << ". Use the same number of nodes\n";
        EXIT(EXIT_FAILURE);
    }
    std::vector<size_t> offsets(fileCount + 1, 0);
    for (size_t range = 0; range < indexSize; range++) {
        offsets[index2dbfile[range] + 1] = getRangeEndId(range);
    }
    for (size_t fileIdx = 0; fileIdx < fileCount; fileIdx++) {
        offsets[fileIdx + 1] = std::max(offsets[fileIdx + 1], offsets[fileIdx]);
    }
    return offsets;
}

template<typename T>
std::vector<size_t> DBReader<T>::getEvenNodeKeyOffsets(size_t nodeCount) {
    std::vector<size_t> offsets(nodeCount + 1);
    for (size_t node = 0; node <= nodeCount; node++) {
        offsets[node] = size * node / nodeCount;
    }
    return offsets;
}

template<typename T>
std::vector<size_t> DBReader<T>::getSplitKeyOffsets(size_t idBegin, size_t idEnd, size_t splitSize, size_t keySize) {
    std::vector<size_t> offsets(1, idBegin);
    if (index2dbfile == NULL) {
        for (size_t id = idBegin; id < idEnd; id = offsets.back()) {
            Index splitEnd = { T(), index[id].offset + splitSize, 0 };
            size_t endId = std::lower_bound(index + id + 1, index + idEnd, splitEnd, Index::compareByOffset) - index;
            bool isLastEntryCut = endId > id + 1 && index[endId - 1].offset + index[endId - 1].length > splitEnd.offset;
            offsets.push_back(isLastEntryCut ? endId - 1 : endId);
        }
        return offsets;
    }
    size_t splitFill = 0;
    for (size_t key = idBegin; key < idEnd;) {
        size_t range = findIdRange(key);
        size_t rangeEnd = std::min(idEnd, getRangeEndId(range));
        size_t rangeKeySize = index[range].length + keySize;
        if (splitFill > 0 && splitFill + rangeKeySize > splitSize) {
            offsets.push_back(key);
            splitFill = 0;
        }
        size_t keyCount = std::min(rangeEnd - key, std::max((size_t) 1, (splitSize - splitFill) / rangeKeySize));
        key += keyCount;
        splitFill += keyCount * rangeKeySize;
    }
    offsets.push_back(idEnd);
    return offsets;
}

template<typename T>
void DBReader<T>::decomposeDomainByAminoAcid(size_t worldRank, size_t worldSize, size_t *startEntry, size_t *numEntries){
    const size_t dataSize = getDataSize();
    const size_t dbEntries = getSize();
    if (worldSize > dataSize) {
        // Assume the domain numEntries is greater than the world numEntries.
        Debug(Debug::ERROR) << "World Size: " << worldSize << " dbSize: " << dataSize << "\n";
        EXIT(EXIT_FAILURE);
    }

    if (worldSize == 1) {
        *startEntry = 0;
        *numEntries = dbEntries;
        return;
    }

    if (dbEntries <= worldSize) {
        *startEntry = worldRank < dbEntries ? worldRank : 0;
        *numEntries = worldRank < dbEntries ? 1 : 0;
        return;
    }

    if (deltaReader != NULL) {
        Util::decomposeDomain(dbEntries, worldRank, worldSize, startEntry, numEntries);
        return;
    }

    size_t chunkSize = ceil(static_cast<double>(dataSize) / static_cast<double>(worldSize));

    size_t *entriesPerWorker = (size_t*)calloc(worldSize, sizeof(size_t));

    size_t currentRank = 0;
    size_t sumCharsAssignedToCurrRank = 0;
    for (size_t i = 0; i < dbEntries; ++i) {
        if (sumCharsAssignedToCurrRank >= chunkSize) {
            sumCharsAssignedToCurrRank = 0;
            currentRank++;
        }
        sumCharsAssignedToCurrRank += index[i].length;
        entriesPerWorker[currentRank] += 1;
    }

    *startEntry = 0;
    *numEntries = entriesPerWorker[worldRank];
    for (size_t j = 0; j < worldRank; ++j) {
        *startEntry += entriesPerWorker[j];
    }
    free(entriesPerWorker);
}

template <typename T>
char *DBReader<T>::getDeltaData(size_t id, int thrIdx) {
    checkClosed();
    size_t len = 0;
    const char *ptr = NULL;
    if (deltaMode == DELTA_SEQ) {
        ptr = deltaReader->getSequence(static_cast<DBKeyType>(id), thrIdx, len);
    } else if (deltaMode == DELTA_HDR) {
        ptr = deltaReader->getHeader(static_cast<DBKeyType>(id), thrIdx, len);
    } else if (deltaMode == DELTA_ALN) {
        ptr = deltaReader->getAlignmentBlock(id, thrIdx, len);
    }
    return const_cast<char *>(ptr);
}

template <typename T>
size_t DBReader<T>::getDeltaEntryLen(size_t id) {
    checkClosed();
    if (deltaMode == DELTA_SEQ) {
        return deltaReader->getSequenceLen(static_cast<DBKeyType>(id)) + 2; // trailing "\n\0"
    }
    if (deltaMode == DELTA_HDR) {
        return deltaReader->getHeaderLen(static_cast<DBKeyType>(id)) + 1;   // includes '\n', + trailing '\0'
    }
    if (deltaMode == DELTA_ALN) {
        return deltaReader->getAlignmentBlockLen(id) + 1;                   // trailing '\0'
    }
    return 0;
}

template <typename T>
size_t DBReader<T>::getDeltaSeqLen(size_t id) {
    size_t entryLen = getDeltaEntryLen(id);
    return (entryLen >= 2) ? (entryLen - 2) : 0;
}

template <typename T>
size_t DBReader<T>::getDeltaId(DBKeyType dbKey) {
    if (deltaMode == DELTA_ALN) {
        return (deltaBDbr != NULL) ? deltaBDbr->getId(dbKey) : DB_ENTRY_NOT_FOUND;
    }
    return (static_cast<size_t>(dbKey) < size) ? static_cast<size_t>(dbKey) : DB_ENTRY_NOT_FOUND;
}

template <typename T>
size_t DBReader<T>::getDeltaId(const std::string &) {
    return DB_ENTRY_NOT_FOUND;
}

template <typename T>
DBKeyType DBReader<T>::getDeltaDbKey(size_t id, DBKeyType *) {
    if (deltaMode == DELTA_ALN) {
        return (deltaBDbr != NULL) ? deltaBDbr->getDbKey(id) : 0;
    }
    return static_cast<DBKeyType>(id);
}

template <typename T>
std::string DBReader<T>::getDeltaDbKey(size_t, std::string *) {
    return std::string();
}

template <typename T>
void DBReader<T>::closeDelta() {
    delete deltaReader;
    deltaReader = NULL;
    if (deltaBDbr != NULL) {
        deltaBDbr->close();
        delete deltaBDbr;
        deltaBDbr = NULL;
    }
}

template class DBReader<DBKeyType>;
template class DBReader<std::string>;
