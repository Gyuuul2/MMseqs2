#define XXH_INLINE_ALL
#include "xxhash.h"

#include "S3Client.h"
#include "Debug.h"
#include "FastSort.h"
#include "FileUtil.h"
#include "LinfinityUtil.h"
#include "MMseqsNode.h"
#include "Parameters.h"
#include "Util.h"

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <mutex>
#include <unistd.h>
#include <sys/stat.h>

#ifdef HAVE_S3
#include <curl/curl.h>
#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <openssl/hmac.h>
#include <openssl/ssl.h>
#endif

bool S3Client::enabled = false;
const int S3Client::OBJECT_FD;
const size_t S3Client::SEGMENT_SIZE;

static const char OBJECT_FILE_PREFIX[] = "MMseqs2 S3 object with bytes: ";

FILE *S3Client::createFile(const std::string &fileName) {
    if (enabled) {
        removeFile(fileName);
    }
    return createTmpFile(fileName);
}

void S3Client::closeFile(FILE *file, const std::string &fileName) {
    bool isObject = isUpload(fileno(file));
    size_t size = closeTmpFile(file, fileName);
    if (isObject) {
        FileUtil::publishFile(fileName, OBJECT_FILE_PREFIX + SSTR(size) + "\n");
    }
}

int S3Client::openFile(const std::string &fileName, int flags, size_t *size) {
    static int openedObjects = 0;
    size_t fileSize;
    int fd = FileUtil::openSharedFd(fileName, flags, &fileSize);
    char content[64] = "";
    if (fileSize < sizeof(content)) {
        FileUtil::preadAll(fd, fileName.c_str(), content, fileSize, 0);
    }
    if (Util::startWith(OBJECT_FILE_PREFIX, content)) {
        close(fd);
        if (enabled == false) {
            Debug(Debug::ERROR) << "The data of " << fileName << " is in S3 under this name. Please use --s3-tmp, and lndb instead of mvdb and cpdb\n";
            EXIT(EXIT_FAILURE);
        }
        fileSize = Util::fast_atoi<size_t>(content + strlen(OBJECT_FILE_PREFIX));
        fd = OBJECT_FD - __sync_add_and_fetch(&openedObjects, 1);
    }
    if (size != NULL) {
        *size = fileSize;
    }
    return fd;
}

void S3Client::removeFile(const std::string &fileName) {
    struct stat st;
    // keep the object of a link
    if (lstat(fileName.c_str(), &st) == 0 && S_ISLNK(st.st_mode) == false) {
        size_t size;
        int fd = openFile(fileName, O_RDONLY, &size);
        if (fd >= 0) {
            close(fd);
        } else {
            std::vector<std::string> objectKeys;
            addSegmentObjectKeys(objectKeys, fileName, size);
            removeObjects(objectKeys);
        }
    }
    FileUtil::remove(fileName.c_str());
}

static std::string bucket;
static std::string keyPrefix;
static std::string stagingDirectory;
static size_t maxThreads = 1;
static size_t maxCleanupHandles = 1;
static bool isRemovingStopped = false;

struct S3Segment {
    S3Segment() : coveredBytes(0), holeBytes(0), isUploaded(false), fd(-1), writtenEnd(0) {}
    // written or hole bytes
    size_t coveredBytes;
    size_t holeBytes;
    bool isUploaded;
    // -1 if not open
    int fd;
    size_t writtenEnd;
};

struct S3Upload {
    std::string objectPath;
    std::string stagingName;
    std::vector<S3Segment> segments;
};
// by file descriptor
static std::vector<S3Upload *> uploads;
static std::mutex uploadMutex;

// call with uploadMutex
static S3Upload *findUpload(int fd) {
    return (fd >= 0 && static_cast<size_t>(fd) < uploads.size()) ? uploads[fd] : NULL;
}

// UriEncode of SigV4
static std::string uriEncode(const std::string &value, bool encodeSlash) {
    std::string encoded;
    for (size_t i = 0; i < value.size(); i++) {
        unsigned char c = value[i];
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~' || (c == '/' && encodeSlash == false)) {
            encoded += c;
        } else {
            char hex[4];
            snprintf(hex, sizeof(hex), "%%%02X", c);
            encoded += hex;
        }
    }
    return encoded;
}

static std::string getXmlValue(const std::string &xml, const std::string &tag) {
    size_t begin = xml.find("<" + tag + ">");
    size_t end = xml.find("</" + tag + ">");
    if (begin == std::string::npos || end == std::string::npos || end < begin) {
        return "";
    }
    begin += tag.size() + 2;
    return xml.substr(begin, end - begin);
}

static std::string unescapeXml(const std::string &text) {
    const char *entities[][2] = { { "&amp;", "&" }, { "&lt;", "<" }, { "&gt;", ">" }, { "&quot;", "\"" }, { "&apos;", "'" } };
    std::string plain;
    for (size_t i = 0; i < text.size(); i++) {
        size_t entity = 0;
        while (entity < ARRAY_SIZE(entities) && text.compare(i, strlen(entities[entity][0]), entities[entity][0]) != 0) {
            entity++;
        }
        if (entity < ARRAY_SIZE(entities)) {
            plain += entities[entity][1];
            i += strlen(entities[entity][0]) - 1;
        } else {
            plain += text[i];
        }
    }
    return plain;
}

// real path without the leading /
static std::string getObjectPath(const std::string &fileName) {
    std::string path;
    if (FileUtil::symlinkExists(fileName)) {
        path = FileUtil::getRealPathFromSymLink(fileName);
    } else {
        path = FileUtil::getRealPathFromSymLink(FileUtil::dirName(fileName) + "/.") + "/" + FileUtil::baseName(fileName);
    }
    return path.substr(path.find_first_not_of('/'));
}

// the shared folder is slow for a lookup per request
static std::string getCachedObjectPath(const std::string &fileName) {
    static std::vector<std::pair<std::string, std::string> > objectPaths;
    static std::mutex objectPathMutex;
    std::pair<std::string, std::string> path(fileName, "");
    {
        std::lock_guard<std::mutex> lock(objectPathMutex);
        std::vector<std::pair<std::string, std::string> >::iterator it = std::lower_bound(objectPaths.begin(), objectPaths.end(), path);
        if (it != objectPaths.end() && it->first == fileName) {
            return it->second;
        }
    }
    path.second = getObjectPath(fileName);
    std::lock_guard<std::mutex> lock(objectPathMutex);
    objectPaths.insert(std::lower_bound(objectPaths.begin(), objectPaths.end(), path), path);
    return path.second;
}

// a hash first spreads the keys over S3 partitions
static std::string getSegmentObjectKey(const std::string &objectPath, size_t segment) {
    char hash[3];
    snprintf(hash, sizeof(hash), "%02x", static_cast<unsigned int>(XXH64(objectPath.data(), objectPath.size(), 0) & 0xFF));
    return keyPrefix + hash + "/" + objectPath + "/" + SSTR(segment);
}

struct S3Request {
    S3Request(const char *method, const std::string &objectKey) : method(method), objectKey(objectKey), uploadFd(-1), uploadSize(0), uploadDataSize(0), uploadData(NULL), download(NULL), downloadSize(0) {}
    const char *method;
    std::string objectKey;
    std::string query;
    std::vector<std::pair<std::string, std::string> > headers;
    int uploadFd;
    size_t uploadSize;
    // holes past it
    size_t uploadDataSize;
    std::string uploadName;
    // instead of uploadFd
    const char *uploadData;
    char *download;
    size_t downloadSize;
};

#ifdef HAVE_S3
static std::string region;
static std::string endpoint;
static std::string host;
static bool isPathStyle = false;
// never freed
static X509_STORE *caCertificates = NULL;

struct S3Credentials {
    std::string accessKey;
    std::string secretKey;
    std::string sessionToken;
    time_t expiration;
};
static S3Credentials credentials;
static bool isInstanceRole = false;
static bool isRefreshing = false;
static time_t nextRefreshTime = 0;
static std::string metadataToken;
static time_t metadataTokenExpiration = 0;
static std::mutex credentialsMutex;

static std::vector<CURL *> freeHandles;
// more connections than the network needs only make single requests wait
enum HandleType { HANDLE_DOWNLOAD, HANDLE_UPLOAD, HANDLE_CLEANUP, HANDLE_TYPE_COUNT };
static size_t handlesInUse[HANDLE_TYPE_COUNT];
static std::mutex handleMutex;
// never freed
static std::condition_variable *handleConditions = new std::condition_variable[HANDLE_TYPE_COUNT];

static std::string toHex(const std::string &data) {
    static const char digits[] = "0123456789abcdef";
    std::string hex(2 * data.size(), '0');
    for (size_t i = 0; i < data.size(); i++) {
        hex[2 * i] = digits[static_cast<unsigned char>(data[i]) >> 4];
        hex[2 * i + 1] = digits[static_cast<unsigned char>(data[i]) & 15];
    }
    return hex;
}

static std::string sha256(const std::string &data) {
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int size = 0;
    EVP_Digest(data.data(), data.size(), digest, &size, EVP_sha256(), NULL);
    return std::string((const char *) digest, size);
}

static std::string hmac(const std::string &key, const std::string &data) {
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int size = 0;
    HMAC(EVP_sha256(), key.data(), static_cast<int>(key.size()), (const unsigned char *) data.data(), data.size(), digest, &size);
    return std::string((const char *) digest, size);
}

static const char UNSIGNED_PAYLOAD[] = "UNSIGNED-PAYLOAD";

// SigV4
static std::string getAuthorization(const std::string &method, const std::string &path, const std::string &query, std::vector<std::pair<std::string, std::string> > &headers,
                                    const S3Credentials &used, const std::string &amzDate) {
    SORT_SERIAL(headers.begin(), headers.end());
    std::string canonicalHeaders;
    std::string signedHeaders;
    for (size_t i = 0; i < headers.size(); i++) {
        canonicalHeaders += headers[i].first + ":" + headers[i].second + "\n";
        signedHeaders += (i > 0 ? ";" : "") + headers[i].first;
    }
    std::string scope = amzDate.substr(0, 8) + "/" + region + "/s3/aws4_request";
    std::string request = method + "\n" + path + "\n" + query + "\n" + canonicalHeaders + "\n" + signedHeaders + "\n" + UNSIGNED_PAYLOAD;
    std::string stringToSign = "AWS4-HMAC-SHA256\n" + amzDate + "\n" + scope + "\n" + toHex(sha256(request));
    std::string key = hmac(hmac(hmac(hmac("AWS4" + used.secretKey, amzDate.substr(0, 8)), region), "s3"), "aws4_request");
    return "AWS4-HMAC-SHA256 Credential=" + used.accessKey + "/" + scope + ",SignedHeaders=" + signedHeaders + ",Signature=" + toHex(hmac(key, stringToSign));
}

static std::string getJsonValue(const std::string &json, const std::string &name) {
    size_t at = json.find("\"" + name + "\"");
    at = (at == std::string::npos) ? at : json.find(':', at);
    size_t begin = (at == std::string::npos) ? at : json.find('"', at);
    size_t end = (begin == std::string::npos) ? begin : json.find('"', begin + 1);
    return (end == std::string::npos) ? "" : json.substr(begin + 1, end - begin - 1);
}

static size_t appendBody(char *data, size_t size, size_t count, void *body) {
    ((std::string *) body)->append(data, size * count);
    return size * count;
}

static long requestMetadata(const char *method, const std::string &path, const std::string &header, std::string &body) {
    CURL *curl = curl_easy_init();
    body.clear();
    struct curl_slist *list = curl_slist_append(NULL, header.c_str());
    curl_easy_setopt(curl, CURLOPT_URL, ("http://169.254.169.254/latest/" + path).c_str());
    curl_easy_setopt(curl, CURLOPT_CUSTOMREQUEST, method);
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, list);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    // ignore http_proxy
    curl_easy_setopt(curl, CURLOPT_PROXY, "");
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 2L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 5L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, appendBody);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &body);
    CURLcode code = curl_easy_perform(curl);
    curl_slist_free_all(list);
    long status = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    curl_easy_cleanup(curl);
    return (code == CURLE_OK) ? status : 0;
}

// IMDSv2
static bool getInstanceMetadata(const std::string &path, std::string &value) {
    for (int attempt = 0; attempt < 3; attempt++) {
        time_t now = time(NULL);
        if (metadataToken.empty() || now + 60 >= metadataTokenExpiration) {
            if (requestMetadata("PUT", "api/token", "X-aws-ec2-metadata-token-ttl-seconds: 21600", metadataToken) != 200) {
                metadataToken.clear();
                continue;
            }
            metadataTokenExpiration = now + 21600;
        }
        long status = requestMetadata("GET", "meta-data/" + path, "X-aws-ec2-metadata-token: " + metadataToken, value);
        if (status == 200) {
            return true;
        }
        if (status == 401) {
            metadataToken.clear();
        }
    }
    return false;
}

static bool loadInstanceCredentials(S3Credentials &loaded) {
    std::string roles;
    std::string json;
    if (getInstanceMetadata("iam/security-credentials/", roles) == false) {
        return false;
    }
    std::string role = roles.substr(0, roles.find('\n'));
    if (role.empty() || getInstanceMetadata("iam/security-credentials/" + role, json) == false) {
        return false;
    }
    loaded.accessKey = getJsonValue(json, "AccessKeyId");
    loaded.secretKey = getJsonValue(json, "SecretAccessKey");
    loaded.sessionToken = getJsonValue(json, "Token");
    struct tm expiration;
    memset(&expiration, 0, sizeof(expiration));
    std::string expirationValue = getJsonValue(json, "Expiration");
    if (loaded.accessKey.empty() || loaded.secretKey.empty() || strptime(expirationValue.c_str(), "%Y-%m-%dT%H:%M:%SZ", &expiration) == NULL) {
        return false;
    }
    loaded.expiration = timegm(&expiration);
    return true;
}

// one thread renews the role credentials
static S3Credentials getCredentials(const S3Credentials *expired) {
    std::unique_lock<std::mutex> lock(credentialsMutex);
    time_t now = time(NULL);
    bool isExpired = expired != NULL && expired->accessKey == credentials.accessKey && expired->sessionToken == credentials.sessionToken;
    if (isInstanceRole == false || isRefreshing || now < nextRefreshTime || (isExpired == false && now + 900 < credentials.expiration)) {
        return credentials;
    }
    isRefreshing = true;
    nextRefreshTime = now + 10;
    lock.unlock();
    S3Credentials loaded;
    bool isLoaded = loadInstanceCredentials(loaded);
    lock.lock();
    isRefreshing = false;
    if (isLoaded) {
        credentials = loaded;
    }
    return credentials;
}

static CURL *acquireHandle(HandleType type) {
    std::unique_lock<std::mutex> lock(handleMutex);
    while (handlesInUse[type] == ((type == HANDLE_CLEANUP) ? maxCleanupHandles : maxThreads)) {
        handleConditions[type].wait(lock);
    }
    CURL *curl = NULL;
    if (freeHandles.empty()) {
        curl = curl_easy_init();
    } else {
        curl = freeHandles.back();
        freeHandles.pop_back();
    }
    handlesInUse[type]++;
    return curl;
}

static void releaseHandle(CURL *curl, HandleType type) {
    std::lock_guard<std::mutex> lock(handleMutex);
    freeHandles.push_back(curl);
    handlesInUse[type]--;
    handleConditions[type].notify_one();
}

struct S3Transfer {
    CURL *curl;
    const S3Request *request;
    std::string body;
    size_t sent;
    size_t received;
    bool isTooLong;
    int readError;
    size_t readErrorOffset;
};

static size_t onBody(char *data, size_t size, size_t count, void *pointer) {
    S3Transfer &transfer = *(S3Transfer *) pointer;
    const S3Request &request = *transfer.request;
    size_t bytes = size * count;
    long status = 0;
    curl_easy_getinfo(transfer.curl, CURLINFO_RESPONSE_CODE, &status);
    if (status / 100 != 2 || request.download == NULL) {
        return appendBody(data, size, count, &transfer.body);
    }
    if (transfer.received + bytes > request.downloadSize) {
        transfer.isTooLong = true;
        return 0;
    }
    memcpy(request.download + transfer.received, data, bytes);
    transfer.received += bytes;
    return bytes;
}

static size_t onUpload(char *buffer, size_t size, size_t count, void *pointer) {
    S3Transfer &transfer = *(S3Transfer *) pointer;
    const S3Request &request = *transfer.request;
    size_t bytes = std::min(size * count, request.uploadSize - transfer.sent);
    if (request.uploadData != NULL) {
        memcpy(buffer, request.uploadData + transfer.sent, bytes);
        transfer.sent += bytes;
        return bytes;
    }
    for (size_t done = 0; done < bytes;) {
        if (transfer.sent + done >= request.uploadDataSize) {
            memset(buffer + done, 0, bytes - done);
            break;
        }
        ssize_t readSize = pread(request.uploadFd, buffer + done, bytes - done, transfer.sent + done);
        if (readSize < 0 && errno == EINTR) {
            continue;
        }
        if (readSize <= 0) {
            transfer.readError = (readSize < 0) ? errno : -1;
            transfer.readErrorOffset = transfer.sent + done;
            return CURL_READFUNC_ABORT;
        }
        done += readSize;
    }
    transfer.sent += bytes;
    return bytes;
}

static int onSeek(void *pointer, curl_off_t offset, int origin) {
    if (origin != SEEK_SET) {
        return CURL_SEEKFUNC_CANTSEEK;
    }
    ((S3Transfer *) pointer)->sent = offset;
    return CURL_SEEKFUNC_OK;
}

static CURLcode onSslContext(CURL *, void *sslContext, void *) {
    SSL_CTX_set1_cert_store(static_cast<SSL_CTX *>(sslContext), caCertificates);
    return CURLE_OK;
}

static std::string getObjectUri(const std::string &objectKey) {
    return "s3://" + bucket + "/" + objectKey;
}

// AWS SDK standard retries with full jitter
static long sendRequest(const S3Request &request, std::string &body, bool mayFail) {
    const std::string path = uriEncode(isPathStyle ? "/" + bucket + (request.objectKey.empty() ? "" : "/" + request.objectKey) : "/" + request.objectKey, false);
    const std::string url = endpoint + path + (request.query.empty() ? "" : "?" + request.query);
    time_t failedSince = 0;
    time_t throttledSince = 0;
    time_t warnedAt = 0;
    unsigned int attempts = 0;
    unsigned int failedAttempts = 0;
    unsigned int seed = static_cast<unsigned int>(time(NULL)) ^ static_cast<unsigned int>((size_t) &request);
    bool isExpired = false;
    S3Credentials used;
    const HandleType handleType = mayFail ? HANDLE_CLEANUP : (request.download != NULL) ? HANDLE_DOWNLOAD : HANDLE_UPLOAD;
    CURL *curl = acquireHandle(handleType);
    for (;;) {
        used = getCredentials(isExpired ? &used : NULL);
        char amzDate[17];
        time_t now = time(NULL);
        struct tm utc;
        gmtime_r(&now, &utc);
        strftime(amzDate, sizeof(amzDate), "%Y%m%dT%H%M%SZ", &utc);
        std::vector<std::pair<std::string, std::string> > headers = request.headers;
        headers.push_back(std::make_pair("host", host));
        headers.push_back(std::make_pair("x-amz-content-sha256", UNSIGNED_PAYLOAD));
        headers.push_back(std::make_pair("x-amz-date", std::string(amzDate)));
        if (used.sessionToken.empty() == false) {
            headers.push_back(std::make_pair("x-amz-security-token", used.sessionToken));
        }
        struct curl_slist *list = NULL;
        for (size_t i = 0; i < headers.size(); i++) {
            list = curl_slist_append(list, (headers[i].first + ": " + headers[i].second).c_str());
        }
        list = curl_slist_append(list, ("Authorization: " + getAuthorization(request.method, path, request.query, headers, used, amzDate)).c_str());
        list = curl_slist_append(list, "Expect:");

        S3Transfer transfer = { curl, &request, std::string(), 0, 0, false, 0, 0 };
        curl_easy_reset(curl);
        curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
        curl_easy_setopt(curl, CURLOPT_HTTPHEADER, list);
        curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(curl, CURLOPT_PATH_AS_IS, 1L);
        curl_easy_setopt(curl, CURLOPT_TCP_KEEPALIVE, 1L);
        curl_easy_setopt(curl, CURLOPT_DNS_SHUFFLE_ADDRESSES, 1L);
        curl_easy_setopt(curl, CURLOPT_MAXCONNECTS, 1L);
        // AWS advises a new connection and address after a slow or failed request
        if (attempts > 0 && throttledSince == 0) {
            curl_easy_setopt(curl, CURLOPT_FRESH_CONNECT, 1L);
            curl_easy_setopt(curl, CURLOPT_DNS_CACHE_TIMEOUT, 0L);
        }
        curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 10L);
        curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1024L);
        curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 60L);
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, onBody);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &transfer);
        if (caCertificates != NULL) {
            curl_easy_setopt(curl, CURLOPT_CAINFO, NULL);
            curl_easy_setopt(curl, CURLOPT_CAPATH, NULL);
            curl_easy_setopt(curl, CURLOPT_SSL_CTX_FUNCTION, onSslContext);
        }
        if (strcmp(request.method, "PUT") == 0) {
            curl_easy_setopt(curl, CURLOPT_UPLOAD, 1L);
            curl_easy_setopt(curl, CURLOPT_READFUNCTION, onUpload);
            curl_easy_setopt(curl, CURLOPT_READDATA, &transfer);
            curl_easy_setopt(curl, CURLOPT_SEEKFUNCTION, onSeek);
            curl_easy_setopt(curl, CURLOPT_SEEKDATA, &transfer);
            curl_easy_setopt(curl, CURLOPT_INFILESIZE_LARGE, (curl_off_t) request.uploadSize);
        } else if (strcmp(request.method, "DELETE") == 0) {
            curl_easy_setopt(curl, CURLOPT_CUSTOMREQUEST, request.method);
        }
        CURLcode code = curl_easy_perform(curl);
        curl_slist_free_all(list);
        long status = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
        std::string errorCode = getXmlValue(transfer.body, "Code");
        std::string error;
        bool isThrottled = code == CURLE_OK && (status == 503 || status == 429 || errorCode == "SlowDown");
        isExpired = code == CURLE_OK && (status == 400 || status == 403) && (errorCode == "ExpiredToken" || errorCode == "TokenRefreshRequired");
        bool isFatal = isExpired && isInstanceRole == false;
        if (transfer.readError != 0) {
            error = "cannot read " + request.uploadName + " at " + SSTR(transfer.readErrorOffset) + ": " + (transfer.readError > 0 ? strerror(transfer.readError) : "unexpected end of file");
            isFatal = true;
        } else if (transfer.isTooLong) {
            error = "received more than " + SSTR(request.downloadSize) + " bytes";
            isFatal = true;
        } else if (code != CURLE_OK) {
            error = curl_easy_strerror(code);
        } else if (isThrottled || isExpired || status == 408 || status == 500 || status == 502 || status == 504 || errorCode == "RequestTimeout" || errorCode == "InternalError") {
            error = "HTTP " + SSTR(status) + " " + errorCode;
        } else if (status / 100 == 2 && request.download != NULL && transfer.received != request.downloadSize) {
            error = "received " + SSTR(transfer.received) + " of " + SSTR(request.downloadSize) + " bytes";
            isFatal = true;
        }
        if (error.empty()) {
            releaseHandle(curl, handleType);
            if (status / 100 != 2 && mayFail == false) {
                std::string message = getXmlValue(transfer.body, "Message");
                Debug(Debug::ERROR) << "Cannot " << request.method << " " << getObjectUri(request.objectKey) << ": HTTP " << status << (errorCode.empty() ? "" : " " + errorCode)
                                    << (message.empty() ? "" : ": " + message)
                                    << ((status == 301 || errorCode == "AuthorizationHeaderMalformed") ? ". Please set AWS_REGION to the region of the bucket\n" : "\n");
                EXIT(EXIT_FAILURE);
            }
            body.swap(transfer.body);
            return status;
        }
        attempts++;
        now = time(NULL);
        throttledSince = isThrottled ? (throttledSince == 0 ? now : throttledSince) : 0;
        if (isFatal || (mayFail && __atomic_load_n(&isRemovingStopped, __ATOMIC_RELAXED)) || (isThrottled && now - throttledSince >= 3600) || (isThrottled == false && (FileUtil::hasFailedTooLong(failedSince, failedAttempts) || (mayFail && failedAttempts >= 5)))) {
            releaseHandle(curl, handleType);
            if (mayFail) {
                body = error;
                return 0;
            }
            Debug(Debug::ERROR) << "Cannot " << request.method << " " << getObjectUri(request.objectKey) << ": " << error << "\n"
                                << (isFatal ? "" : "Run the same command again\n");
            EXIT(EXIT_FAILURE);
        }
        if (attempts == 10 || (warnedAt != 0 && now - warnedAt >= 600)) {
            warnedAt = now;
            Debug(Debug::WARNING) << "Retrying " << request.method << " " << getObjectUri(request.objectKey) << " after " << attempts << " attempts: " << error << "\n";
        }
        unsigned long maxMilliseconds = std::min(20000UL, (isThrottled ? 1000UL : 50UL) << std::min(attempts - 1, 10u));
        usleep((rand_r(&seed) % (maxMilliseconds + 1)) * 1000);
    }
}

void S3Client::init(const Parameters &par, bool needLocalTmp) {
    if (par.s3Tmp.empty()) {
        return;
    }
    const std::string &uri = par.s3Tmp;
    if (needLocalTmp && par.localTmp.empty()) {
        Debug(Debug::ERROR) << "--s3-tmp needs --local-tmp\n";
        EXIT(EXIT_FAILURE);
    }
    std::string reason = needLocalTmp ? LinfinityUtil::checkLocalTmp(par.localTmp, "") : "";
    if (reason.empty() == false) {
        Debug(Debug::ERROR) << "Cannot use --local-tmp " << par.localTmp << " with --s3-tmp: " << reason << "\n";
        EXIT(EXIT_FAILURE);
    }
    size_t slash = uri.find('/', 5);
    bucket = Util::startWith("s3://", uri) ? uri.substr(5, slash - 5) : "";
    if (bucket.empty()) {
        Debug(Debug::ERROR) << "--s3-tmp " << uri << " is not s3://bucket or s3://bucket/prefix\n";
        EXIT(EXIT_FAILURE);
    }
    std::string prefix = (slash == std::string::npos) ? "" : uri.substr(slash + 1);
    prefix.erase(prefix.find_last_not_of('/') + 1);
    keyPrefix = prefix.empty() ? "" : prefix + "/";
    stagingDirectory = par.localTmp;
    maxThreads = std::max(1, par.threads);
    // all nodes share 32 delete connections
    maxCleanupHandles = std::max(1u, 32 / MMseqsNode::nodeCount);
    // OpenSSL cleanup at exit races with ending threads
    if (OPENSSL_init_crypto(OPENSSL_INIT_NO_ATEXIT, NULL) != 1 || curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) {
        Debug(Debug::ERROR) << "Cannot initialize libcurl\n";
        EXIT(EXIT_FAILURE);
    }
    // share CA certificates, OpenSSL 3 loads them serially
    const curl_version_info_data *curlInfo = curl_version_info(CURLVERSION_NOW);
    if (curlInfo->ssl_version != NULL && Util::startWith("OpenSSL/", curlInfo->ssl_version)) {
        caCertificates = X509_STORE_new();
        if (caCertificates != NULL && X509_STORE_load_locations(caCertificates, curlInfo->cainfo, curlInfo->capath) != 1) {
            X509_STORE_free(caCertificates);
            caCertificates = NULL;
        }
    }
    // CURLOPT_NOSIGNAL does not block SIGPIPE
    signal(SIGPIPE, SIG_IGN);
    const char *accessKey = getenv("AWS_ACCESS_KEY_ID");
    const char *secretKey = getenv("AWS_SECRET_ACCESS_KEY");
    const char *sessionToken = getenv("AWS_SESSION_TOKEN");
    isInstanceRole = accessKey == NULL || *accessKey == '\0' || secretKey == NULL || *secretKey == '\0';
    if (isInstanceRole == false) {
        credentials.accessKey = accessKey;
        credentials.secretKey = secretKey;
        credentials.sessionToken = (sessionToken != NULL) ? sessionToken : "";
        credentials.expiration = 0;
    } else if (loadInstanceCredentials(credentials) == false) {
        Debug(Debug::ERROR) << "--s3-tmp needs credentials in AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY or an instance role\n";
        EXIT(EXIT_FAILURE);
    }
    const char *regionName = getenv("AWS_REGION");
    regionName = (regionName != NULL && *regionName != '\0') ? regionName : getenv("AWS_DEFAULT_REGION");
    if (regionName != NULL && *regionName != '\0') {
        region = regionName;
    } else if (getInstanceMetadata("placement/region", region) == false || region.empty()) {
        Debug(Debug::ERROR) << "--s3-tmp needs the region in AWS_REGION or AWS_DEFAULT_REGION\n";
        EXIT(EXIT_FAILURE);
    }
    const char *endpointUrl = getenv("AWS_ENDPOINT_URL_S3");
    endpointUrl = (endpointUrl != NULL && *endpointUrl != '\0') ? endpointUrl : getenv("AWS_ENDPOINT_URL");
    if (endpointUrl != NULL && *endpointUrl != '\0') {
        endpoint = endpointUrl;
        endpoint.erase(endpoint.find_last_not_of('/') + 1);
        size_t hostBegin = endpoint.find("://");
        if (hostBegin == std::string::npos || endpoint.find('/', hostBegin + 3) != std::string::npos) {
            Debug(Debug::ERROR) << "The S3 endpoint " << endpointUrl << " is not http(s)://host[:port]\n";
            EXIT(EXIT_FAILURE);
        }
        host = endpoint.substr(hostBegin + 3);
        isPathStyle = true;
    } else {
        isPathStyle = bucket.find('.') != std::string::npos;
        host = isPathStyle ? "s3." + region + ".amazonaws.com" : bucket + ".s3." + region + ".amazonaws.com";
        endpoint = "https://" + host;
    }
    enabled = true;
    char hostName[256] = "";
    gethostname(hostName, sizeof(hostName) - 1);
    S3Request check("PUT", keyPrefix + "access_check/" + hostName + "." + SSTR(getpid()));
    std::string body;
    sendRequest(check, body, false);
    removeObjects(std::vector<std::string>(1, check.objectKey));
}
#else
static long sendRequest(const S3Request &, std::string &, bool) {
    return 0;
}

void S3Client::init(const Parameters &par, bool) {
    if (par.s3Tmp.empty()) {
        return;
    }
    Debug(Debug::ERROR) << "MMseqs2 was not compiled with S3 support. Cannot use --s3-tmp\n";
    EXIT(EXIT_FAILURE);
}
#endif

static void putSegment(int fd, const std::string &stagingName, const std::string &objectPath, size_t segment, size_t size, size_t dataSize) {
    S3Request request("PUT", getSegmentObjectKey(objectPath, segment));
    request.uploadFd = fd;
    request.uploadName = stagingName;
    request.uploadSize = size;
    request.uploadDataSize = dataSize;
    std::string body;
    sendRequest(request, body, false);
}

static std::string getSegmentStagingName(const std::string &stagingName, size_t segment) {
    return (segment == 0) ? stagingName : stagingName + "." + SSTR(segment);
}

FILE *S3Client::createTmpFile(const std::string &fileName) {
    if (enabled == false) {
        return FileUtil::openAndDelete(fileName.c_str(), "w");
    }
    std::string stagingName = stagingDirectory + "/" + FileUtil::baseName(fileName) + ".upload";
    int fd = FileUtil::createTmpFd(stagingName);
    FILE *file = fdopen(fd, "w+");
    if (file == NULL) {
        Debug(Debug::ERROR) << "Cannot open " << stagingName << "\n";
        EXIT(EXIT_FAILURE);
    }
    S3Upload *upload = new S3Upload();
    upload->objectPath = getObjectPath(fileName);
    upload->stagingName = stagingName;
    upload->segments.resize(1);
    upload->segments[0].fd = fd;
    std::lock_guard<std::mutex> lock(uploadMutex);
    uploads.resize(std::max(uploads.size(), static_cast<size_t>(fd) + 1), NULL);
    uploads[fd] = upload;
    return file;
}

bool S3Client::isUpload(int fd) {
    if (enabled == false) {
        return false;
    }
    std::lock_guard<std::mutex> lock(uploadMutex);
    return findUpload(fd) != NULL;
}

size_t S3Client::getMaxStagingSize() {
    if (enabled == false) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(uploadMutex);
    size_t uploadCount = uploads.size() - std::count(uploads.begin(), uploads.end(), static_cast<S3Upload *>(NULL));
    return (2 * uploadCount + 3 * maxThreads) * SEGMENT_SIZE;
}

static void addWrittenRange(int fd, size_t offset, size_t size, bool isHole) {
    if (S3Client::isEnabled() == false || size == 0) {
        return;
    }
    const size_t segmentSize = S3Client::SEGMENT_SIZE;
    std::vector<std::pair<size_t, S3Segment> > fullSegments;
    S3Upload *upload;
    {
        std::lock_guard<std::mutex> lock(uploadMutex);
        upload = findUpload(fd);
        if (upload == NULL) {
            return;
        }
        size_t lastSegment = (offset + size - 1) / segmentSize;
        upload->segments.resize(std::max(upload->segments.size(), lastSegment + 1));
        for (size_t i = offset / segmentSize; i <= lastSegment; i++) {
            S3Segment &segment = upload->segments[i];
            size_t segmentStart = i * segmentSize;
            size_t end = std::min(offset + size, segmentStart + segmentSize) - segmentStart;
            size_t bytes = end - (std::max(offset, segmentStart) - segmentStart);
            segment.coveredBytes += bytes;
            segment.holeBytes += isHole ? bytes : 0;
            segment.writtenEnd = isHole ? segment.writtenEnd : std::max(segment.writtenEnd, end);
            // keep the header segment writable
            if (i > 0 && segment.coveredBytes == segmentSize && segment.holeBytes < segmentSize && segment.isUploaded == false) {
                segment.isUploaded = true;
                fullSegments.push_back(std::make_pair(i, segment));
                segment.fd = -1;
            }
        }
    }
    for (size_t i = 0; i < fullSegments.size(); i++) {
        const S3Segment &segment = fullSegments[i].second;
        putSegment(segment.fd, getSegmentStagingName(upload->stagingName, fullSegments[i].first), upload->objectPath, fullSegments[i].first, segmentSize, segment.writtenEnd);
        close(segment.fd);
    }
}

void S3Client::write(int fd, const char *fileName, const char *data, size_t size, size_t offset) {
    if (fd == OBJECT_FD) {
        writeSegment(fileName, data, size, offset / SEGMENT_SIZE);
        return;
    }
    std::vector<int> segmentFds;
    S3Upload *upload = NULL;
    if (enabled && size > 0) {
        std::lock_guard<std::mutex> lock(uploadMutex);
        upload = findUpload(fd);
        if (upload != NULL) {
            size_t lastSegment = (offset + size - 1) / SEGMENT_SIZE;
            upload->segments.resize(std::max(upload->segments.size(), lastSegment + 1));
            for (size_t segment = offset / SEGMENT_SIZE; segment <= lastSegment; segment++) {
                if (upload->segments[segment].fd < 0) {
                    upload->segments[segment].fd = FileUtil::createTmpFd(getSegmentStagingName(upload->stagingName, segment));
                }
                segmentFds.push_back(upload->segments[segment].fd);
            }
        }
    }
    if (upload == NULL) {
        FileUtil::pwriteAll(fd, fileName, data, size, offset);
        return;
    }
    for (size_t done = 0, i = 0; done < size; i++) {
        size_t segment = (offset + done) / SEGMENT_SIZE;
        size_t segmentOffset = offset + done - segment * SEGMENT_SIZE;
        size_t bytes = std::min(size - done, SEGMENT_SIZE - segmentOffset);
        FileUtil::pwriteAll(segmentFds[i], getSegmentStagingName(upload->stagingName, segment).c_str(), data + done, bytes, segmentOffset);
        done += bytes;
    }
    addWrittenRange(fd, offset, size, false);
}

void S3Client::addHole(int fd, size_t offset, size_t size) {
    addWrittenRange(fd, offset, size, true);
}

size_t S3Client::closeTmpFile(FILE *file, const std::string &fileName) {
    int fd = fileno(file);
    if (isUpload(fd) == false) {
        FileUtil::closeSharedFile(file, fileName);
        return 0;
    }
    S3Upload upload;
    {
        std::lock_guard<std::mutex> lock(uploadMutex);
        std::swap(upload, *uploads[fd]);
        delete uploads[fd];
        uploads[fd] = NULL;
    }
    struct stat st;
    if (fflush(file) != 0 || fstat(fd, &st) != 0) {
        Debug(Debug::ERROR) << "Cannot write " << upload.stagingName << ": " << strerror(errno) << "\n";
        EXIT(EXIT_FAILURE);
    }
    size_t fileSize = st.st_size;
    for (size_t segment = 1; segment < upload.segments.size(); segment++) {
        if (upload.segments[segment].writtenEnd > 0) {
            fileSize = std::max(fileSize, segment * SEGMENT_SIZE + upload.segments[segment].writtenEnd);
        }
    }
    size_t segmentCount = (fileSize + SEGMENT_SIZE - 1) / SEGMENT_SIZE;
    upload.segments.resize(std::max(upload.segments.size(), segmentCount));
    // use fstat for the first segment
    upload.segments[0].writtenEnd = st.st_size;
    std::vector<size_t> segments;
    for (size_t segment = 0; segment < segmentCount; segment++) {
        if (upload.segments[segment].isUploaded == false && upload.segments[segment].holeBytes < std::min(SEGMENT_SIZE, fileSize - segment * SEGMENT_SIZE)) {
            segments.push_back(segment);
        }
    }
    int MAYBE_UNUSED(threads) = static_cast<int>(std::max((size_t) 1, std::min(segments.size(), maxThreads)));
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (size_t i = 0; i < segments.size(); i++) {
        size_t size = std::min(SEGMENT_SIZE, fileSize - segments[i] * SEGMENT_SIZE);
        putSegment(upload.segments[segments[i]].fd, getSegmentStagingName(upload.stagingName, segments[i]), upload.objectPath, segments[i], size, upload.segments[segments[i]].writtenEnd);
    }
    for (size_t segment = 1; segment < upload.segments.size(); segment++) {
        if (upload.segments[segment].fd >= 0) {
            close(upload.segments[segment].fd);
        }
    }
    if (fclose(file) != 0) {
        Debug(Debug::ERROR) << "Cannot close " << upload.stagingName << ": " << strerror(errno) << "\n";
        EXIT(EXIT_FAILURE);
    }
    return fileSize;
}

void S3Client::writeSegment(const std::string &fileName, const char *data, size_t size, size_t segment) {
    S3Request request("PUT", getSegmentObjectKey(getCachedObjectPath(fileName), segment));
    request.uploadData = data;
    request.uploadSize = size;
    std::string body;
    sendRequest(request, body, false);
}

void S3Client::read(const std::string &fileName, char *destination, size_t offset, size_t size) {
    const std::string objectPath = getCachedObjectPath(fileName);
    for (size_t done = 0; done < size;) {
        size_t segment = (offset + done) / SEGMENT_SIZE;
        size_t begin = offset + done - segment * SEGMENT_SIZE;
        size_t bytes = std::min(size - done, SEGMENT_SIZE - begin);
        S3Request request("GET", getSegmentObjectKey(objectPath, segment));
        request.headers.push_back(std::make_pair("range", "bytes=" + SSTR(begin) + "-" + SSTR(begin + bytes - 1)));
        request.download = destination + done;
        request.downloadSize = bytes;
        std::string body;
        sendRequest(request, body, false);
        done += bytes;
    }
}

void S3Client::addSegmentObjectKeys(std::vector<std::string> &objectKeys, const std::string &fileName, size_t size) {
    std::string objectPath = getObjectPath(fileName);
    for (size_t segment = 0; segment * SEGMENT_SIZE < size; segment++) {
        objectKeys.push_back(getSegmentObjectKey(objectPath, segment));
    }
}

static void warnRemoveFailure(long status, const std::string &body) {
    static int warned = 0;
    if (__sync_bool_compare_and_swap(&warned, 0, 1)) {
        std::string code = getXmlValue(body, "Code");
        Debug(Debug::WARNING) << "Cannot delete temporary objects in s3://" << bucket << "/" << keyPrefix << " ("
                              << ((status == 0) ? body : "HTTP " + SSTR(status) + (code.empty() ? "" : " " + code)) << "). Please delete them after the run\n";
    }
}

void S3Client::removeObjects(const std::vector<std::string> &objectKeys) {
    int MAYBE_UNUSED(threads) = static_cast<int>(std::max((size_t) 1, std::min(objectKeys.size(), maxCleanupHandles)));
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (size_t i = 0; i < objectKeys.size(); i++) {
        if (__atomic_load_n(&isRemovingStopped, __ATOMIC_RELAXED)) {
            continue;
        }
        std::string body;
        long status = sendRequest(S3Request("DELETE", objectKeys[i]), body, true);
        if (status / 100 != 2 && __atomic_load_n(&isRemovingStopped, __ATOMIC_RELAXED) == false) {
            warnRemoveFailure(status, body);
        }
    }
}

size_t S3Client::getMaxCleanupHandles() {
    return maxCleanupHandles;
}

void S3Client::stopRemoving() {
    __atomic_store_n(&isRemovingStopped, true, __ATOMIC_RELAXED);
}

// list each of the 256 hash partitions
void S3Client::removeFiles(const std::string &fileNamePrefix) {
    const std::string objectPathPrefix = getObjectPath(fileNamePrefix);
    std::vector<std::string> objectKeys;
    int MAYBE_UNUSED(threads) = static_cast<int>(maxCleanupHandles);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (size_t hash = 0; hash < 256; hash++) {
        char hashName[3];
        snprintf(hashName, sizeof(hashName), "%02x", static_cast<unsigned int>(hash));
        const std::string prefix = keyPrefix + hashName + "/" + objectPathPrefix;
        std::string token;
        do {
            S3Request request("GET", "");
            request.query = (token.empty() ? "" : "continuation-token=" + uriEncode(token, true) + "&") + "list-type=2&prefix=" + uriEncode(prefix, true);
            std::string body;
            long status = sendRequest(request, body, true);
            if (status != 200) {
                warnRemoveFailure(status, body);
                break;
            }
            for (size_t begin = body.find("<Key>"); begin != std::string::npos; begin = body.find("<Key>", begin)) {
                begin += strlen("<Key>");
#pragma omp critical
                objectKeys.push_back(unescapeXml(body.substr(begin, body.find("</Key>", begin) - begin)));
            }
            token = (getXmlValue(body, "IsTruncated") == "true") ? getXmlValue(body, "NextContinuationToken") : "";
        } while (token.empty() == false);
    }
    removeObjects(objectKeys);
}
