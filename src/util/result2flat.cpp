#include <cstdio>
#include <Parameters.h>

#include "DBReader.h"
#include "Debug.h"
#include "Util.h"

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

int result2flat(int argc, const char **argv, const Command &command) {
    Parameters &par = Parameters::getInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);

    DBReader<DBKeyType> querydb_header(par.hdr1.c_str(), par.hdr1Index.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX|DBReader<DBKeyType>::USE_DATA);
    querydb_header.open(DBReader<DBKeyType>::NOSORT);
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
