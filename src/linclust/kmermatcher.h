#ifndef MMSEQS_KMERMATCHER_H
#define MMSEQS_KMERMATCHER_H
#include "DBReader.h"
#include "DBWriter.h"
#include "Parameters.h"
#include "BaseMatrix.h"
#include "MathUtil.h"
#include "BatchReader.h"
#include "FileUtil.h"
#include "Util.h"

#include <climits>
#include <queue>
#include <type_traits>
#ifndef SIZE_T_MAX
#define SIZE_T_MAX ((size_t) -1)
#endif

using AssignGroupMask = uint32_t;

struct AssignGroupFeature {
    static constexpr AssignGroupMask Default        = 0;
    static constexpr AssignGroupMask AdjacentSeq = 1u << 0;
    static constexpr AssignGroupMask CountTable  = 1u << 1;
};

enum class ComputationPhase {
    Main,
    SetupCountTable
};

inline bool hasFeature(AssignGroupMask mask, AssignGroupMask feature) {
    return (mask & feature) != 0;
}

struct SequencePosition{
    size_t kmer;
    unsigned int pos;
    unsigned short score;
    static bool compareByScore(const SequencePosition &first, const SequencePosition &second){
        if(first.score < second.score)
            return true;
        if(second.score < first.score)
            return false;
        if(first.kmer < second.kmer)
            return true;
        if(second.kmer < first.kmer)
            return false;
        if(first.pos < second.pos)
            return true;
        if(second.pos < first.pos)
            return false;
        return false;
    }
    static bool compareByScoreReverse(const SequencePosition &first, const SequencePosition &second){
        if(first.score < second.score)
            return true;
        if(second.score < first.score)
            return false;

        size_t firstKmer  = BIT_SET(first.kmer, 63);
        size_t secondKmer = BIT_SET(second.kmer, 63);
        if(firstKmer < secondKmer)
            return true;
        if(secondKmer < firstKmer)
            return false;
        if(first.pos < second.pos)
            return true;
        if(second.pos < first.pos)
            return false;
        return false;
    }
};

template <bool Include>
struct AdjacentData {
    unsigned char data[6];
    void set(int i, unsigned char v) { data[i] = v; }
    unsigned char get(int i) const { return data[i]; }
};

template <>
struct __attribute__((__packed__)) AdjacentData<false> {
    void set(int, unsigned char) { }
    unsigned char get(int) const { return '\0'; }
};

// nucleotide strand bits
static const unsigned int STRAND_BITS = 2;
static const unsigned int FORWARD_STRAND = 1;
static const unsigned int REVERSE_STRAND = 2;
// minimum diagonal width of nucleotide pairs
static const unsigned int DIAGONAL_BITS = 16;

// forward on a shared strand, reverse on opposite ones
static inline unsigned int getStrandMask(unsigned int repStrands, unsigned int memberStrands) {
    unsigned int oppositeStrands = ((memberStrands << 1) | (memberStrands >> 1)) & (FORWARD_STRAND | REVERSE_STRAND);
    return ((repStrands & memberStrands) ? FORWARD_STRAND : 0) | ((repStrands & oppositeStrands) ? REVERSE_STRAND : 0);
}

__extension__ typedef unsigned __int128 uint128;

// [ isWholeSequence | k-mer | adjKey | maxSeqLen - seqLen | id | strands | pos ]
struct __attribute__((__packed__)) PackedKmerPosition {
    static const unsigned int WHOLE_SEQUENCE_SHIFT = 127;
    static const unsigned int RESIDUE_BITS = 5;
    static unsigned int kmerShift;
    static unsigned int adjKeyShift;
    static unsigned int seqLenShift;
    static unsigned int idShift;
    // 0 for amino acids
    static unsigned int strandBits;
    // low k-mer bits left out of the record
    static unsigned int kmerLowBits;
    static size_t unknownPos;
    static size_t maxSeqLen;
    uint128 value;

    void set(size_t kmer, unsigned int adjKey, size_t seqLen, DBKeyType id, size_t pos, unsigned int strands, bool isWholeSequence) {
        value = (static_cast<uint128>(isWholeSequence) << WHOLE_SEQUENCE_SHIFT)
                | (static_cast<uint128>(id) << idShift);
        // linfinity records have no length and position
        if (adjKeyShift > seqLenShift) {
            value |= static_cast<uint128>(maxSeqLen - seqLen) << seqLenShift;
        }
        if (isWholeSequence) {
            value |= static_cast<uint128>(kmer) << adjKeyShift;
        } else {
            value |= (static_cast<uint128>(kmer >> kmerLowBits) << kmerShift) | (static_cast<uint128>(adjKey) << adjKeyShift);
        }
        value |= (pos & unknownPos) | (static_cast<size_t>(strands) << (idShift - strandBits));
    }

    bool isWholeSequence() const { return (value >> WHOLE_SEQUENCE_SHIFT) != 0; }
    uint128 getKmer() const { return isWholeSequence() ? value >> adjKeyShift : (value >> kmerShift) << kmerLowBits; }
    unsigned int getAdjKey() const { return getBits(adjKeyShift, kmerShift); }
    static unsigned char getAdjacentSeq(unsigned int adjKey, int index) { return (adjKey >> (RESIDUE_BITS * index)) & ((1u << RESIDUE_BITS) - 1); }
    unsigned char getAdjacentSeq(int index) const { return getAdjacentSeq(getAdjKey(), index); }
    size_t getSeqLen() const { return maxSeqLen - getBits(seqLenShift, adjKeyShift); }
    DBKeyType getId() const { return getBits(idShift, seqLenShift); }
    size_t getPos() const { return static_cast<size_t>(value) & unknownPos; }
    bool hasPos() const { return getPos() != unknownPos; }
    unsigned int getStrands() const { return (static_cast<size_t>(value) >> (idShift - strandBits)) & ((1u << strandBits) - 1); }
    // id with the strands below it
    size_t getIdAndStrands() const { return getBits(idShift - strandBits, seqLenShift); }
    // id with the strands and the position below it
    size_t getIdStrandsAndPos() const { return getBits(0, seqLenShift); }

    bool operator<(const PackedKmerPosition &other) const {
        uint64_t upper = static_cast<uint64_t>(value >> 64);
        uint64_t otherUpper = static_cast<uint64_t>(other.value >> 64);
        return (upper != otherUpper) ? upper < otherUpper : static_cast<uint64_t>(value) < static_cast<uint64_t>(other.value);
    }

private:
    size_t getBits(unsigned int shift, unsigned int nextShift) const {
        return static_cast<size_t>(value >> shift) & ((static_cast<size_t>(1) << (nextShift - shift)) - 1);
    }
};

// [ PackedKmerPosition without pos ] [ pos + 1, 0 if unknown ]
struct __attribute__((__packed__)) WidePackedKmerPosition : public PackedKmerPosition {
    uint32_t pos;

    void set(size_t kmer, unsigned int adjKey, size_t seqLen, DBKeyType id, size_t pos, unsigned int strands, bool isWholeSequence) {
        PackedKmerPosition::set(kmer, adjKey, seqLen, id, 0, strands, isWholeSequence);
        this->pos = static_cast<uint32_t>(pos + 1);
    }

    // whole sequence groups get as many reps as with KmerPosition
    bool isWholeSequence() const { return false; }
    unsigned int getAdjKey() const { return PackedKmerPosition::isWholeSequence() ? 0 : PackedKmerPosition::getAdjKey(); }
    size_t getPos() const { return static_cast<size_t>(pos) - 1; }
    bool hasPos() const { return pos != 0; }

    bool operator<(const WidePackedKmerPosition &other) const {
        return (value != other.value) ? PackedKmerPosition::operator<(other) : pos < other.pos;
    }
};

// [ 0 | k-mer | maxSeqLen - seqLen | id | pos | adjKey | used as rep ]
// whole sequence: [ 1 | key | maxSeqLen - seqLen | id | used as rep ]
struct PackedDiagonalKmerPosition {
    static const unsigned int WHOLE_SEQUENCE_SHIFT = 127;
    static const unsigned int ADJ_KEY_SHIFT = 1;
    static unsigned int posShift;
    static unsigned int idShift;
    static unsigned int seqLenShift;
    static unsigned int kmerShift;
    static size_t maxSeqLen;
    static unsigned char xIndex;
    uint128 value;

    void set(size_t kmer, unsigned int adjKey, size_t seqLen, DBKeyType id, size_t pos, unsigned int, bool) {
        bool isWholeSequence = (static_cast<uint128>(kmer) >> (WHOLE_SEQUENCE_SHIFT - kmerShift)) != 0;
        unsigned int shift = isWholeSequence ? idShift - 1 : 0;
        value = (static_cast<uint128>(isWholeSequence) << WHOLE_SEQUENCE_SHIFT)
                | (static_cast<uint128>(kmer) << (kmerShift - shift))
                | (static_cast<uint128>(maxSeqLen - seqLen) << (seqLenShift - shift))
                | (static_cast<uint128>(id) << (idShift - shift));
        if (isWholeSequence == false) {
            value |= (static_cast<uint128>(pos) << posShift) | (static_cast<uint128>(adjKey) << ADJ_KEY_SHIFT);
        }
    }

    bool isWholeSequence() const { return (value >> WHOLE_SEQUENCE_SHIFT) != 0; }
    size_t getKmer() const { return getBits(kmerShift - getWholeSequenceShift(), WHOLE_SEQUENCE_SHIFT); }
    size_t getSeqLen() const { return maxSeqLen - getBits(seqLenShift - getWholeSequenceShift(), kmerShift - getWholeSequenceShift()); }
    DBKeyType getId() const { return getBits(idShift - getWholeSequenceShift(), seqLenShift - getWholeSequenceShift()); }
    size_t getPos() const { return isWholeSequence() ? 0 : getBits(posShift, idShift); }
    unsigned char getAdjacentSeq(int index) const {
        if (index == 0 && (value & 1)) {
            return UCHAR_MAX;
        }
        return isWholeSequence() ? xIndex : getBits(ADJ_KEY_SHIFT + PackedKmerPosition::RESIDUE_BITS * index, ADJ_KEY_SHIFT + PackedKmerPosition::RESIDUE_BITS * (index + 1));
    }
    // only marks a used rep
    void setAdjacentSeq(int, unsigned char) { value |= 1; }

    bool operator<(const PackedDiagonalKmerPosition &other) const {
        uint64_t upper = static_cast<uint64_t>(value >> 64);
        uint64_t otherUpper = static_cast<uint64_t>(other.value >> 64);
        return (upper != otherUpper) ? upper < otherUpper : static_cast<uint64_t>(value) < static_cast<uint64_t>(other.value);
    }

private:
    unsigned int getWholeSequenceShift() const { return isWholeSequence() ? idShift - 1 : 0; }
    size_t getBits(unsigned int shift, unsigned int nextShift) const {
        return (value >> shift) & ((static_cast<uint128>(1) << (nextShift - shift)) - 1);
    }
};

// [ rep id | id | diagonal + 2^(bits of T - 1) ]
// sign-extended rep id, the 0xFF end marker reads as SIZE_T_MAX
template <typename T, typename Upper>
struct __attribute__((__packed__)) PackedSeqPair {
    typedef typename std::make_unsigned<T>::type UnsignedT;
    static const unsigned int ID_SHIFT = 8 * sizeof(T);
    static const unsigned int BITS = 64 + 8 * sizeof(Upper);
    static const UnsignedT DIAGONAL_OFFSET = static_cast<UnsignedT>(1) << (ID_SHIFT - 1);
    static unsigned int repShift;
    __extension__ typedef __int128 int128;
    uint64_t lower;
    Upper upper;

    void setRepSequenceAndIdAndDiag(size_t repSeqId, DBKeyType id, T diagonal) {
        const uint128 value = (static_cast<uint128>(repSeqId) << repShift) | (static_cast<uint128>(id) << ID_SHIFT)
                              | static_cast<UnsignedT>(static_cast<UnsignedT>(diagonal) ^ DIAGONAL_OFFSET);
        lower = static_cast<uint64_t>(value);
        upper = static_cast<Upper>(value >> 64);
    }

    size_t getKmer() const { return static_cast<int128>(getValue() << (128 - BITS)) >> (128 - BITS + repShift); }
    DBKeyType getId() const { return (getValue() >> ID_SHIFT) & ((static_cast<uint128>(1) << (repShift - ID_SHIFT)) - 1); }
    size_t getPos() const { return static_cast<T>(static_cast<UnsignedT>(lower) ^ DIAGONAL_OFFSET); }

    bool operator<(const PackedSeqPair &other) const {
        return (upper != other.upper) ? upper < other.upper : lower < other.lower;
    }

private:
    uint128 getValue() const { return (static_cast<uint128>(upper) << 64) | lower; }
};

template <typename T, typename Upper>
unsigned int PackedSeqPair<T, Upper>::repShift = 0;

template <typename T, bool includeAdjacency = false, typename L = T>
struct __attribute__((__packed__)) KmerPosition {
    size_t kmer;
    DBKeyType id;
    T pos;
    L seqLen;
    AdjacentData<includeAdjacency> adj;

    void setAdjacentSeq(int index, unsigned char val) {
        adj.set(index, val);
    }
    unsigned char getAdjacentSeq(int index) {
        return adj.get(index);
    }

    bool isWholeSequence() const { return false; }
    size_t getKmer() const { return kmer; }
    size_t getAdjKey() const {
        size_t adjKey = 0;
        for (int i = 5; i >= 0; i--) {
            adjKey = (adjKey << PackedKmerPosition::RESIDUE_BITS) | adj.get(i);
        }
        return adjKey;
    }
    size_t getSeqLen() const { return seqLen; }
    DBKeyType getId() const { return id; }
    size_t getPos() const { return pos; }
    bool hasPos() const { return pos >= 0; }
    unsigned int getStrands() const { return 0; }
    void setRepSequenceAndIdAndDiag(size_t repSeqId, DBKeyType id, T diagonal) {
        kmer = repSeqId;
        this->id = id;
        pos = diagonal;
    }

    static bool compareKmer(const KmerPosition &first, const KmerPosition &second) {
        return first.kmer < second.kmer;
    }

    static bool compareKmerAndAdjKeyAndSeqLenAndIdAndPos(const KmerPosition &first, const KmerPosition &second) {
        if(first.kmer < second.kmer) return true;
        if(second.kmer < first.kmer) return false;
        if(first.getAdjKey() < second.getAdjKey()) return true;
        if(second.getAdjKey() < first.getAdjKey()) return false;
        if(first.seqLen > second.seqLen) return true;
        if(second.seqLen > first.seqLen) return false;
        if(first.id < second.id) return true;
        if(second.id < first.id) return false;
        if(first.pos < second.pos) return true;
        if(second.pos < first.pos) return false;
        return false;
    }

    static bool compareRepSequenceAndIdAndPos(
            const KmerPosition &first, const KmerPosition &second) {
        if(first.kmer < second.kmer) return true;
        if(second.kmer < first.kmer) return false;
        if(first.id != DB_KEY_INVALID && second.id != DB_KEY_INVALID) {
            L len1 = first.seqLen;
            L len2 = second.seqLen;
            if(len1 > len2) return true;
            if(len2 > len1) return false;
        }
        if(first.id < second.id) return true;
        if(second.id < first.id) return false;
        if(first.pos < second.pos) return true;
        if(second.pos < first.pos) return false;
        return false;
    }

    static bool compareRepSequenceAndIdAndPosReverse(
            const KmerPosition &first, const KmerPosition &second) {
        size_t firstKmer  = BIT_SET(first.kmer, 63);
        size_t secondKmer = BIT_SET(second.kmer, 63);
        if(firstKmer < secondKmer) return true;
        if(secondKmer < firstKmer) return false;
        if(first.id != DB_KEY_INVALID && second.id != DB_KEY_INVALID) {
            L len1 = first.seqLen;
            L len2 = second.seqLen;
            if(len1 > len2) return true;
            if(len2 > len1) return false;
        }
        if(first.id < second.id) return true;
        if(second.id < first.id) return false;
        if(first.pos < second.pos) return true;
        if(second.pos < first.pos) return false;
        // both strands can share the position
        return first.kmer < second.kmer;
    }

    static bool compareRepSequenceAndIdAndDiagReverse(
            const KmerPosition &first, const KmerPosition &second) {
        size_t firstKmer  = BIT_SET(first.kmer, 63);
        size_t secondKmer = BIT_SET(second.kmer, 63);
        if(firstKmer < secondKmer) return true;
        if(secondKmer < firstKmer) return false;
        if(first.id < second.id) return true;
        if(second.id < first.id) return false;
        if(first.pos < second.pos) return true;
        if(second.pos < first.pos) return false;
        // both strands can share the position
        return first.kmer < second.kmer;
    }

    static bool compareRepSequenceAndIdAndDiag(
            const KmerPosition &first, const KmerPosition &second) {
        if(first.kmer < second.kmer) return true;
        if(second.kmer < first.kmer) return false;
        if(first.id < second.id) return true;
        if(second.id < first.id) return false;
        if(first.pos < second.pos) return true;
        if(second.pos < first.pos) return false;
        return false;
    }
};

// bit 63 of the k-mer marks the forward strand
template <typename T, bool includeAdjacency = false, typename L = T>
struct __attribute__((__packed__)) KmerPositionRev : public KmerPosition<T, includeAdjacency, L> {
    size_t getKmer() const { return BIT_CLEAR(this->kmer, 63); }
    unsigned int getStrands() const {
        if (this->hasPos() == false) {
            return FORWARD_STRAND | REVERSE_STRAND;
        }
        return BIT_CHECK(this->kmer, 63) ? FORWARD_STRAND : REVERSE_STRAND;
    }

    static bool compareKmer(const KmerPositionRev &first, const KmerPositionRev &second) {
        return first.getKmer() < second.getKmer();
    }

    static bool compareKmerAndAdjKeyAndSeqLenAndIdAndPos(const KmerPositionRev &first, const KmerPositionRev &second) {
        if(first.getKmer() != second.getKmer()) return first.getKmer() < second.getKmer();
        if(first.getAdjKey() != second.getAdjKey()) return first.getAdjKey() < second.getAdjKey();
        if(first.seqLen != second.seqLen) return first.seqLen > second.seqLen;
        if(first.id != second.id) return first.id < second.id;
        if(first.getStrands() != second.getStrands()) return first.getStrands() < second.getStrands();
        return first.pos < second.pos;
    }
};

template <typename T>
struct __attribute__((__packed__)) KmerEntry {
    DBKeyType seqId;
    T diagonal;
    unsigned char score;
    void setReverse(unsigned char ){
        ;
    }
    unsigned char getRev(){
        return 0;
    }
};

template <typename T>
struct __attribute__((__packed__)) KmerEntryRev {
    DBKeyType seqId;
    T diagonal;
    unsigned char score;
    // reverse flag or strand mask
    unsigned char rev;
    void setReverse(unsigned char rev){
        this->rev = rev;
    }
    unsigned char getRev(){
        return this->rev;
    }
};

template <typename T>
struct FileKmerPosition {
    DBKeyType repSeq;
    DBKeyType id;
    T pos;
    unsigned char score;
    unsigned int file;
    char reverse;
    FileKmerPosition(){}
    FileKmerPosition(DBKeyType repSeq, DBKeyType id, T pos, unsigned char score, unsigned int file):
            repSeq(repSeq), id(id), pos(pos), score(score), file(file), reverse(0) {}
    FileKmerPosition(DBKeyType repSeq, DBKeyType id, T pos, unsigned char score, char reverse, unsigned int file):
            repSeq(repSeq), id(id), pos(pos), score(score), file(file), reverse(reverse) {}
};

template <typename T>
class CompareResultBySeqId {
public:
    bool operator() (FileKmerPosition<T> & first, FileKmerPosition<T> & second) const {
        //return (first.eval < second.eval);
        if(first.repSeq > second.repSeq )
            return true;
        if(second.repSeq > first.repSeq )
            return false;
        if(first.id > second.id )
            return true;
        if(second.id > first.id )
            return false;
        if(first.pos > second.pos )
            return true;
        if(second.pos > first.pos )
            return false;
        return false;
    }
};

template <int TYPE, typename T, typename posType, bool includeAdjacency = false>
void mergeKmerFilesAndOutput(DBWriter & dbw, std::vector<std::string> tmpFiles, std::vector<char> &repSequence, int numThreads = 1, int maxIter = 1, bool isStrandMask = false);

template <typename T>
using KmerPositionQueue = std::priority_queue<FileKmerPosition<T>, std::vector<FileKmerPosition<T>>, CompareResultBySeqId<T>>;

template <int TYPE, typename T, typename posType>
size_t queueNextEntry(KmerPositionQueue<posType> &queue, int file, size_t offsetPos, T *entries, size_t entrySize);

void setKmerLengthAndAlphabet(Parameters &parameters, size_t aaDbSize, int seqType);

template <int TYPE, typename T, typename posType, typename KmerPositionType>
void writeKmersToDisk(std::string tmpFile, KmerPositionType *kmers, size_t totalKmers, int numThreads = 1, std::vector<size_t> *threadQueryOffsets = NULL, int iteration = 0);

template <int TYPE, typename T, typename KmerPositionType>
void writeKmerMatcherResult(DBWriter & dbw, KmerPositionType *hashSeqPair, size_t totalKmers,
                            std::vector<char> &repSequence, size_t threads);


template <typename T, bool includeAdjacency = false, typename L = T>
KmerPosition<T, includeAdjacency, L> *initKmerPositionMemory(size_t size);

template <int TYPE, typename T, bool includeAdjacency = false, typename L = T, typename KmerPositionType>
std::pair<size_t, size_t> fillKmerPositionArray(KmerPositionType * kmerArray, size_t kmerArraySize, DBReader<DBKeyType> &seqDbr,
                                                 Parameters & par, BaseMatrix * subMat, bool hashWholeSequence,
                                                 size_t hashStartRange, size_t hashEndRange, size_t * hashDistribution, bool onlyCountTableKmers = false,
                                                 KmerPositionType *countTableKmerArray = NULL, size_t countTableKmers = 0, size_t countTableEndRange = 0);


void maskSequence(int maskMode, int maskLowerCase,
                  Sequence &seq, int maskLetter, ProbabilityMatrix * probMatrix);

template <typename T, bool includeAdjacency = false, typename L = T>
size_t computeMemoryNeededLinearfilter(size_t totalKmer);

template <typename T, bool includeAdjacency = false, typename L = T>
std::vector<std::pair<size_t, size_t>> setupKmerSplits(Parameters &par, BaseMatrix * subMat, DBReader<DBKeyType> &seqDbr, size_t totalKmers, size_t splits,
                                                       size_t kmerMemory = sizeof(KmerPosition<T, includeAdjacency, L>), size_t *filledHashDist = NULL);
size_t computeKmerCount(DBReader<DBKeyType> &reader, size_t KMER_SIZE, size_t chooseTopKmer,
                        float chooseTopKmerScale = 0.0);

void setLinearFilterDefault(Parameters *p);

size_t computeMemoryNeededLinearfilter(size_t totalKmer);

extern BaseMatrix *adjSubMat;
// cluster members that add k-mers for their rep
struct SeedMember {
    size_t memberId;
    DBKeyType repKey;
    size_t repLen;
    const char *seqData;
    size_t seqLen;
};
extern std::vector<SeedMember> seedMembers;
// linfinity
extern size_t sendSplitFirstKey;
extern uint64_t *representativeBits;
extern std::vector<int> sequenceCopyFds;
extern int sequenceCopyError;

static inline bool isRepresentative(size_t id) {
    return representativeBits == NULL || ((representativeBits[(id - sendSplitFirstKey) / 64] >> ((id - sendSplitFirstKey) % 64)) & 1);
}

static inline unsigned int getBitWidth(uint64_t value) {
    return (value == 0) ? 0 : 64 - __builtin_clzll(value);
}

static inline unsigned int getDiagonalBits(size_t maxSeqLen) {
    return std::max(DIAGONAL_BITS, getBitWidth(maxSeqLen) + 1);
}

static const unsigned int KMER_FILE_STEP_BITS = 64 - CHAR_BIT;

struct KmerCodeWriter {
    KmerCodeWriter() : updateChecksum(NULL), checksum(NULL) {}
    KmerCodeWriter(int fd, const char *fileName, char *buffer, size_t bufferSize, size_t writePos, BatchWriter *batchWriter)
        : fd(fd), fileName(fileName), buffer(buffer), bufferSize(bufferSize), bufferPos(0), writePos(writePos), bitBuffer(0), bitCount(0), batchWriter(batchWriter), updateChecksum(NULL), checksum(NULL) {}
    KmerCodeWriter(char *data, size_t end, size_t writePos)
        : fd(-1), fileName(NULL), buffer(data + writePos), bufferSize(end - writePos), bufferPos(0), writePos(writePos), bitBuffer(0), bitCount(0), batchWriter(NULL), updateChecksum(NULL), checksum(NULL) {}

    int fd;
    const char *fileName;
    char *buffer;
    size_t bufferSize;
    size_t bufferPos;
    size_t writePos;
    uint64_t bitBuffer;
    unsigned int bitCount;
    BatchWriter *batchWriter;
    // sees every flushed buffer
    void (*updateChecksum)(void *checksum, const char *data, size_t size);
    void *checksum;
};

struct KmerCodeReader {
    char *buffer;
    size_t bufferPos;
    uint64_t bitBuffer;
    unsigned int bitCount;
    int fd;
    const char *fileName;
    size_t bufferSize;
    size_t fileOffset;
    size_t fileEnd;
};

static void writeKmerCodeBuffer(KmerCodeWriter &writer) {
    if (writer.checksum != NULL) {
        writer.updateChecksum(writer.checksum, writer.buffer, writer.bufferPos);
    }
    writer.batchWriter->write(writer.fd, writer.fileName, writer.buffer, writer.bufferPos, writer.writePos);
    writer.writePos += writer.bufferPos;
    writer.bufferPos = 0;
}

static void refillKmerCodeBuffer(KmerCodeReader &reader, size_t fileOffset) {
    FileUtil::preadAll(reader.fd, reader.fileName, reader.buffer, std::min(reader.bufferSize, reader.fileEnd - fileOffset), fileOffset);
    reader.fileOffset = fileOffset;
    reader.bufferPos = 0;
}

// bytes past bufferPos are rewritten later
static inline void putStepBits(KmerCodeWriter &writer, uint64_t value, unsigned int bits) {
    uint64_t bitBuffer = writer.bitBuffer | ((value & ((1ULL << bits) - 1)) << writer.bitCount);
    unsigned int bitCount = writer.bitCount + bits;
    size_t bufferPos = writer.bufferPos;
    if (writer.bufferSize - bufferPos >= sizeof(uint64_t)) {
        char *out = writer.buffer + bufferPos;
        for (unsigned int i = 0; i < sizeof(uint64_t); i++) {
            out[i] = static_cast<char>(bitBuffer >> (CHAR_BIT * i));
        }
        unsigned int byteCount = bitCount / CHAR_BIT;
        writer.bufferPos = bufferPos + byteCount;
        writer.bitBuffer = bitBuffer >> (CHAR_BIT * byteCount);
        writer.bitCount = bitCount - CHAR_BIT * byteCount;
        return;
    }
    writer.bitBuffer = bitBuffer;
    writer.bitCount = bitCount;
    for (; writer.bitCount >= CHAR_BIT; writer.bitCount -= CHAR_BIT) {
        if (writer.bufferPos == writer.bufferSize) {
            writeKmerCodeBuffer(writer);
        }
        writer.buffer[writer.bufferPos++] = static_cast<char>(writer.bitBuffer);
        writer.bitBuffer >>= CHAR_BIT;
    }
}

static inline void putBits(KmerCodeWriter &writer, uint64_t value, unsigned int width) {
    for (; width > KMER_FILE_STEP_BITS; width -= KMER_FILE_STEP_BITS) {
        putStepBits(writer, value, KMER_FILE_STEP_BITS);
        value >>= KMER_FILE_STEP_BITS;
    }
    putStepBits(writer, value, width);
}

// the writer is at a byte boundary
static void putBytes(KmerCodeWriter &writer, const char *data, size_t count) {
    for (size_t done = 0; done < count;) {
        if (writer.bufferPos == writer.bufferSize) {
            writeKmerCodeBuffer(writer);
        }
        size_t copySize = std::min(count - done, writer.bufferSize - writer.bufferPos);
        memcpy(writer.buffer + writer.bufferPos, data + done, copySize);
        writer.bufferPos += copySize;
        done += copySize;
    }
}

static inline void putVarint(KmerCodeWriter &writer, uint64_t value) {
    char buffer[10];
    putBytes(writer, buffer, Util::putVarint(buffer, value));
}

static inline void putVarint(std::vector<char> &data, uint64_t value) {
    char buffer[10];
    data.insert(data.end(), buffer, buffer + Util::putVarint(buffer, value));
}

static inline size_t getVarintSize(uint64_t value) {
    return (std::max(1u, getBitWidth(value)) + 6) / 7;
}

static inline void loadKmerCodeBytes(KmerCodeReader &reader) {
    uint64_t word = 0;
    for (unsigned int i = 0; i < sizeof(uint64_t); i++) {
        word |= static_cast<uint64_t>(static_cast<unsigned char>(reader.buffer[reader.bufferPos + i])) << (CHAR_BIT * i);
    }
    unsigned int byteCount = (63 - reader.bitCount) / CHAR_BIT;
    reader.bitBuffer |= (word & ((1ULL << (CHAR_BIT * byteCount)) - 1)) << reader.bitCount;
    reader.bufferPos += byteCount;
    reader.bitCount += CHAR_BIT * byteCount;
}

static inline uint64_t getBits(KmerCodeReader &reader, unsigned int width) {
    uint64_t value = 0;
    for (unsigned int done = 0; done < width; done += KMER_FILE_STEP_BITS) {
        unsigned int bits = std::min(width - done, KMER_FILE_STEP_BITS);
        if (reader.bitCount < bits && reader.bufferSize - reader.bufferPos >= sizeof(uint64_t)) {
            loadKmerCodeBytes(reader);
        }
        for (; reader.bitCount < bits; reader.bitCount += CHAR_BIT) {
            if (reader.bufferPos == reader.bufferSize) {
                refillKmerCodeBuffer(reader, reader.fileOffset + reader.bufferSize);
            }
            reader.bitBuffer |= static_cast<uint64_t>(static_cast<unsigned char>(reader.buffer[reader.bufferPos++])) << reader.bitCount;
        }
        value |= (reader.bitBuffer & ((1ULL << bits) - 1)) << done;
        reader.bitBuffer >>= bits;
        reader.bitCount -= bits;
    }
    return value;
}

static inline uint64_t getUnary(KmerCodeReader &reader) {
    uint64_t zeros = 0;
    while (reader.bitBuffer == 0) {
        zeros += reader.bitCount;
        if (reader.bufferSize - reader.bufferPos >= sizeof(uint64_t)) {
            reader.bitCount = 0;
            loadKmerCodeBytes(reader);
            continue;
        }
        if (reader.bufferPos == reader.bufferSize) {
            refillKmerCodeBuffer(reader, reader.fileOffset + reader.bufferSize);
        }
        reader.bitBuffer = static_cast<unsigned char>(reader.buffer[reader.bufferPos++]);
        reader.bitCount = CHAR_BIT;
    }
    unsigned int bit = __builtin_ctzll(reader.bitBuffer);
    reader.bitBuffer >>= bit + 1;
    reader.bitCount -= bit + 1;
    return zeros + bit;
}

// value >= 1
static inline void putEliasGamma(KmerCodeWriter &writer, size_t value) {
    unsigned int valueBits = getBitWidth(value) - 1;
    if (valueBits < 32) {
        putBits(writer, ((value ^ (1ULL << valueBits)) << (valueBits + 1)) | (1ULL << valueBits), 2 * valueBits + 1);
        return;
    }
    putBits(writer, 0, valueBits);
    putBits(writer, 1, 1);
    putBits(writer, value ^ (1ULL << valueBits), valueBits);
}

static inline size_t getEliasGamma(KmerCodeReader &reader) {
    unsigned int valueBits = getUnary(reader);
    return (1ULL << valueBits) | getBits(reader, valueBits);
}

// value >> bits in unary, then the low bits
static inline void putRice(KmerCodeWriter &writer, uint64_t value, unsigned int bits) {
    uint64_t quotient = value >> bits;
    if (quotient < 64 - bits) {
        putBits(writer, ((value & ((1ULL << bits) - 1)) << quotient << 1) | (1ULL << quotient), quotient + 1 + bits);
        return;
    }
    while (quotient > 0) {
        unsigned int zeros = std::min(quotient, (uint64_t) KMER_FILE_STEP_BITS);
        putBits(writer, 0, zeros);
        quotient -= zeros;
    }
    putBits(writer, 1, 1);
    putBits(writer, value, bits);
}

static inline uint64_t getRice(KmerCodeReader &reader, unsigned int bits) {
    uint64_t quotient = getUnary(reader);
    return (quotient << bits) | getBits(reader, bits);
}

static inline unsigned int getKmerBits(const BaseMatrix *subMat, int kmerSize) {
    return (kmerSize * MathUtil::log2(subMat->alphabetSize - 1) >= 64) ? 64 : getBitWidth(MathUtil::ipow<size_t>(subMat->alphabetSize - 1, kmerSize) - 1);
}

static inline int getAdjustedKmerSize(const Parameters &par, int seqType) {
    return (par.adjustKmerLength && Parameters::isEqualDbtype(seqType, Parameters::DBTYPE_NUCLEOTIDES)) ? std::min(par.kmerSize + 5, 23) : par.kmerSize;
}

static inline size_t computeSeqKmerCount(int seqLen, size_t kmerSize, size_t chooseTopKmer, float chooseTopKmerScale) {
    int kmerAdjustedSeqLen = std::max(1, seqLen - static_cast<int>(kmerSize) + 2);
    return std::min(kmerAdjustedSeqLen, static_cast<int>(chooseTopKmer + (chooseTopKmerScale * seqLen)));
}

// pick the adjKey scoring lowest against the previous rep
template <typename Candidate, typename ForEachRepCandidate, typename IsBefore>
static inline void selectGroupRepSeqs(std::vector<Candidate> &reps, size_t maxRepSeqCount, ForEachRepCandidate forEachRepCandidate, IsBefore isBefore) {
    short *subMatPos[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    unsigned int repAdjKey = 0;
    while (reps.size() < maxRepSeqCount) {
        if (reps.empty() == false) {
            for (int j = 0; j < 6; j++) {
                subMatPos[j] = adjSubMat->subMatrix[PackedKmerPosition::getAdjacentSeq(repAdjKey, j)];
            }
        }
        bool hasBest = false;
        Candidate bestCandidate = Candidate();
        unsigned int bestAdjKey = 0;
        int bestScore = INT_MAX;
        bool isFirst = true;
        unsigned int prevAdjKey = 0;
        forEachRepCandidate([&](unsigned int adjKey, const Candidate &candidate) {
            bool isOtherAdjKey = isFirst || adjKey != prevAdjKey;
            isFirst = false;
            prevAdjKey = adjKey;
            if (isOtherAdjKey == false) {
                return;
            }
            for (size_t rep = 0; rep < reps.size(); rep++) {
                if (isBefore(candidate, reps[rep]) == false && isBefore(reps[rep], candidate) == false) {
                    return;
                }
            }
            int score = 0;
            for (int j = 0; reps.empty() == false && j < 6; j++) {
                score += subMatPos[j][PackedKmerPosition::getAdjacentSeq(adjKey, j)];
            }
            if (hasBest == false || score < bestScore || (score == bestScore && isBefore(candidate, bestCandidate))) {
                hasBest = true;
                bestScore = score;
                bestCandidate = candidate;
                bestAdjKey = adjKey;
            }
        });
        if (hasBest == false) {
            break;
        }
        reps.push_back(bestCandidate);
        repAdjKey = bestAdjKey;
    }
}

template <int TYPE, typename T, bool includeAdjacency, typename L, typename KmerPositionType>
std::pair<size_t, size_t> fillKmerPositionArray(KmerPositionType * kmerArray, size_t kmerArraySize, DBReader<DBKeyType> &seqDbr,
                                                Parameters & par, BaseMatrix * subMat, bool hashWholeSequence,
                                                size_t hashStartRange, size_t hashEndRange, size_t * hashDistribution,
                                                const std::vector<size_t> &readChunkOffsets, bool onlyCountTableKmers = false,
                                                KmerPositionType *countTableKmerArray = NULL, size_t countTableKmers = 0, size_t countTableEndRange = 0);

template <typename T, bool includeAdjacency, typename L>
void kmermatcherLinfinity(Parameters &par, DBReader<DBKeyType> &seqDbr, BaseMatrix *subMat, size_t memoryLimit, float kmersPerSequenceScale);

#undef SIZE_T_MAX


#endif
