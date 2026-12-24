#include <cstdio>
#include <Parameters.h>

#include "DBReader.h"
#include "Debug.h"
#include "Util.h"

#include <algorithm>
#ifdef OPENMP
#include <omp.h>
#endif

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
        Debug(Debug::ERROR) << "Cannot open file " << par.db4 << "\n";
        EXIT(EXIT_FAILURE);
    }

    const size_t entriesPerTask = 1024;
    const size_t tasksPerBatch = 16 * static_cast<size_t>(par.threads);
    const size_t entryCount = dbr_data.getSize();
    const size_t taskCount = (entryCount + entriesPerTask - 1) / entriesPerTask;
    std::vector<std::string> taskFastaText(tasksPerBatch);
    for (size_t batchBegin = 0; batchBegin < taskCount; batchBegin += tasksPerBatch) {
        size_t batchEnd = std::min(taskCount, batchBegin + tasksPerBatch);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t task = batchBegin; task < batchEnd; task++) {
            unsigned int thread_idx = 0;
#ifdef OPENMP
            thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
            std::string &buffer = taskFastaText[task - batchBegin];
            buffer.clear();
            for (size_t i = task * entriesPerTask; i < std::min(entryCount, (task + 1) * entriesPerTask); i++) {
                // Write the header, taken from the original queryDB
                buffer.push_back('>');
                DBKeyType key = dbr_data.getDbKey(i);
                char *header_data = querydb_header.getDataByDBKey(key, thread_idx);

                std::string headerStr;
                if (par.useHeader == true){
                    size_t lineLen = Util::skipLine(header_data) - header_data;
                    headerStr.assign(header_data, lineLen);

                    if (headerStr.length() > 0) {
                        if (headerStr[headerStr.length() - 1] == '\n') {
                            headerStr[headerStr.length() - 1] = ' ';
                        }
                    }
                }else{
                    headerStr=Util::parseFastaHeader(header_data);
                }
                buffer.append(headerStr);
                buffer.push_back('\n');

                // write data
                char *data = dbr_data.getData(i, thread_idx);
                std::string dbKeyBuffer;
                const char * words[2];
                while (*data != '\0') {
                    // dbKeyBuffer can contain sequence
                    Util::getWordsOfLine(data, words, 2);
                    char *target_header_data = NULL;
                    size_t keyLen = 0;
                    for(size_t  i = 0; i < DbValidator::resultDb.size(); i++){
                        if(Parameters::isEqualDbtype(dbr_data.getDbtype(), DbValidator::resultDb[i])  ) {
                            keyLen = (words[1] - words[0]);
                            dbKeyBuffer.append(words[0], keyLen);
                            const DBKeyType dbKey = Util::fast_atoi<DBKeyType>(dbKeyBuffer.c_str());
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
        // Flush in input order regardless of which worker finished first.
        for (size_t task = batchBegin; task < batchEnd; task++) {
            const std::string &text = taskFastaText[task - batchBegin];
            if (fwrite(text.data(), 1, text.size(), fastaFP) != text.size()) {
                Debug(Debug::ERROR) << "Cannot write file " << par.db4 << "\n";
                EXIT(EXIT_FAILURE);
            }
        }
    }

    if (fclose(fastaFP) != 0) {
        Debug(Debug::ERROR) << "Cannot close file " << par.db4 << "\n";
        EXIT(EXIT_FAILURE);
    }
    targetdb_header.close();
    querydb_header.close();
    dbr_data.close();

    return EXIT_SUCCESS;
}
