#ifndef MMSEQS_KMERMATCHER_H
#define MMSEQS_KMERMATCHER_H
#include "DBReader.h"
#include "DBWriter.h"
#include "Parameters.h"
#include "BaseMatrix.h"
#include "MathUtil.h"
#include "Util.h"

#include <climits>
#include <queue>
#include <type_traits>
#ifndef SIZE_T_MAX
#define SIZE_T_MAX ((size_t) -1)
#endif

enum class ComputationPhase {
    Main,
    SetupCountTable
};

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
    static size_t posMask;
    static size_t maxSeqLen;
    typedef uint128 KmerType;
    uint128 value;

    static void setFieldBits(unsigned int posBits, unsigned int strandBits, unsigned int idBits, unsigned int seqLenBits, unsigned int adjKeyBits, unsigned int kmerLowBits,
                             size_t maxSeqLen) {
        PackedKmerPosition::strandBits = strandBits;
        PackedKmerPosition::kmerLowBits = kmerLowBits;
        PackedKmerPosition::posMask = (static_cast<size_t>(1) << posBits) - 1;
        PackedKmerPosition::idShift = posBits + strandBits;
        PackedKmerPosition::seqLenShift = PackedKmerPosition::idShift + idBits;
        PackedKmerPosition::adjKeyShift = PackedKmerPosition::seqLenShift + seqLenBits;
        PackedKmerPosition::kmerShift = PackedKmerPosition::adjKeyShift + adjKeyBits;
        PackedKmerPosition::maxSeqLen = maxSeqLen;
    }

    void set(size_t kmer, unsigned int adjKey, size_t seqLen, DBKeyType id, size_t pos, unsigned int strands, bool isWholeSequence) {
        value = (static_cast<uint128>(isWholeSequence) << WHOLE_SEQUENCE_SHIFT)
                | (static_cast<uint128>(id) << idShift);
        // linfinity records have no length
        if (adjKeyShift > seqLenShift) {
            value |= static_cast<uint128>(maxSeqLen - seqLen) << seqLenShift;
        }
        if (isWholeSequence) {
            value |= static_cast<uint128>(kmer) << adjKeyShift;
        } else {
            value |= (static_cast<uint128>(kmer >> kmerLowBits) << kmerShift) | (static_cast<uint128>(adjKey) << adjKeyShift);
        }
        value |= (pos & posMask) | (static_cast<size_t>(strands) << (idShift - strandBits));
    }

    bool isWholeSequence() const { return (value >> WHOLE_SEQUENCE_SHIFT) != 0; }
    KmerType getKmer() const { return isWholeSequence() ? value >> adjKeyShift : (value >> kmerShift) << kmerLowBits; }
    unsigned int getAdjKey() const { return getBits(adjKeyShift, kmerShift); }
    static unsigned char getAdjacentSeq(unsigned int adjKey, int index) { return (adjKey >> (RESIDUE_BITS * index)) & ((1u << RESIDUE_BITS) - 1); }
    size_t getSeqLen() const { return maxSeqLen - getBits(seqLenShift, adjKeyShift); }
    DBKeyType getId() const { return getBits(idShift, seqLenShift); }
    size_t getPos() const { return static_cast<size_t>(value) & posMask; }
    bool hasPos() const { return getPos() != posMask; }
    unsigned int getStrands() const { return (static_cast<size_t>(value) >> (idShift - strandBits)) & ((1u << strandBits) - 1); }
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

// pos outside the packed record, 0 if unknown
struct __attribute__((__packed__)) WidePackedKmerPosition {
    typedef PackedKmerPosition::KmerType KmerType;
    PackedKmerPosition record;
    uint32_t pos;

    void set(size_t kmer, unsigned int adjKey, size_t seqLen, DBKeyType id, size_t pos, unsigned int strands, bool isWholeSequence) {
        record.set(kmer, adjKey, seqLen, id, 0, strands, isWholeSequence);
        this->pos = static_cast<uint32_t>(pos + 1);
    }

    // same rep count as KmerPosition
    bool isWholeSequence() const { return false; }
    KmerType getKmer() const { return record.getKmer(); }
    unsigned int getAdjKey() const { return record.isWholeSequence() ? 0 : record.getAdjKey(); }
    size_t getSeqLen() const { return record.getSeqLen(); }
    DBKeyType getId() const { return record.getId(); }
    size_t getPos() const { return static_cast<size_t>(pos) - 1; }
    bool hasPos() const { return pos != 0; }
    unsigned int getStrands() const { return record.getStrands(); }

    bool operator<(const WidePackedKmerPosition &other) const {
        return (record.value != other.record.value) ? record < other.record : pos < other.pos;
    }
};

// [ 0 | k-mer | maxSeqLen - seqLen | id | pos | adjKey | 0 ]
// whole sequence: [ 1 | key | maxSeqLen - seqLen | id | 0 ]
struct PackedDiagonalKmerPosition {
    static const unsigned int WHOLE_SEQUENCE_SHIFT = 127;
    static const unsigned int ADJ_KEY_SHIFT = 1;
    static unsigned int posShift;
    static unsigned int idShift;
    static unsigned int seqLenShift;
    static unsigned int kmerShift;
    static size_t maxSeqLen;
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
    unsigned int getAdjKey() const { return isWholeSequence() ? 0 : getBits(ADJ_KEY_SHIFT, posShift); }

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

// [ rep id | id | diagonal + DIAGONAL_OFFSET ]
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

    // sign-extend the 0xFF end marker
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
    typedef size_t KmerType;
    size_t kmer;
    DBKeyType id;
    T pos;
    L seqLen;
    AdjacentData<includeAdjacency> adj;

    void setAdjacentSeq(int index, unsigned char val) {
        adj.set(index, val);
    }

    bool isWholeSequence() const { return false; }
    KmerType getKmer() const { return kmer; }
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

    bool operator<(const KmerPosition &other) const {
        return kmer < other.kmer;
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

// forward strand in bit 63
template <typename T, bool includeAdjacency = false, typename L = T>
struct __attribute__((__packed__)) KmerPositionRev {
    typedef size_t KmerType;
    KmerPosition<T, includeAdjacency, L> record;

    bool isWholeSequence() const { return false; }
    size_t getKmer() const { return BIT_CLEAR(record.kmer, 63); }
    size_t getAdjKey() const { return record.getAdjKey(); }
    size_t getSeqLen() const { return record.getSeqLen(); }
    DBKeyType getId() const { return record.getId(); }
    size_t getPos() const { return record.getPos(); }
    bool hasPos() const { return record.hasPos(); }
    unsigned int getStrands() const {
        if (record.hasPos() == false) {
            return FORWARD_STRAND | REVERSE_STRAND;
        }
        return BIT_CHECK(record.kmer, 63) ? FORWARD_STRAND : REVERSE_STRAND;
    }

    bool operator<(const KmerPositionRev &other) const {
        return getKmer() < other.getKmer();
    }
};

template <typename T>
struct __attribute__((__packed__)) KmerEntry {
    DBKeyType seqId;
    T diagonal;
    unsigned char score;
    void setReverse(bool ){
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
    unsigned char rev;
    void setReverse(bool rev){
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

template <int TYPE, typename T, typename posType>
void mergeKmerFilesAndOutput(DBWriter & dbw, std::vector<std::string> tmpFiles, std::vector<char> &repSequence, int numThreads = 1, int maxIter = 1, bool withoutDiagonal = false);

template <typename T>
using KmerPositionQueue = std::priority_queue<FileKmerPosition<T>, std::vector<FileKmerPosition<T>>, CompareResultBySeqId<T>>;

void setKmerLengthAndAlphabet(Parameters &parameters, size_t aaDbSize, int seqType);

template <int TYPE, typename T, typename posType, typename KmerPositionType>
void writeKmersToDisk(std::string tmpFile, KmerPositionType *kmers, size_t totalKmers, int numThreads = 1, std::vector<size_t> *threadQueryOffsets = NULL, int iteration = 0);

template <int TYPE, typename T, typename KmerPositionType>
void writeKmerMatcherResult(DBWriter & dbw, KmerPositionType *hashSeqPair, size_t totalKmers,
                            std::vector<char> &repSequence, size_t threads);


template <typename KmerPositionType>
KmerPositionType *initKmerPositionMemory(size_t size);

template <int TYPE, typename T, bool includeAdjacency = false, typename L = T, typename KmerPositionType>
std::pair<size_t, size_t> fillKmerPositionArray(KmerPositionType * kmerArray, size_t kmerArraySize, DBReader<DBKeyType> &seqDbr,
                                                 Parameters & par, BaseMatrix * subMat, bool hashWholeSequence,
                                                 size_t hashStartRange, size_t hashEndRange, size_t * hashDistribution, bool onlyCountTableKmers = false);

template <typename T, bool includeAdjacency = false, typename L = T>
std::vector<std::pair<size_t, size_t>> setupKmerSplits(Parameters &par, BaseMatrix * subMat, DBReader<DBKeyType> &seqDbr, size_t totalKmers, size_t splits,
                                                       size_t kmerMemory = sizeof(KmerPosition<T, includeAdjacency, L>), size_t *filledHashDist = NULL);
size_t computeKmerCount(DBReader<DBKeyType> &reader, size_t KMER_SIZE, size_t chooseTopKmer,
                        float chooseTopKmerScale = 0.0);

void setLinearFilterDefault(Parameters *p);

extern BaseMatrix *adjSubMat;
struct SeedMember {
    size_t memberId;
    DBKeyType repKey;
    size_t repLen;
    const char *seqData;
    size_t seqLen;

    static bool compareByMemberId(const SeedMember &first, const SeedMember &second) {
        return first.memberId < second.memberId;
    }

    static bool compareByRep(const SeedMember &first, const SeedMember &second) {
        return first.repKey < second.repKey;
    }
};

struct KmerSource {
    // representatives from firstKey on, NULL for all sequences
    const uint64_t *representativeBits;
    size_t firstKey;
    const SeedMember *seedMembers;
    size_t seedMemberCount;
    // sequences read during the last chunk
    size_t nextBegin;
    size_t nextEnd;
};

static inline unsigned int getDiagonalBits(size_t maxSeqLen) {
    // at least 16 bits for nucleotide pairs
    return std::max(16u, MathUtil::getBitWidth(maxSeqLen) + 1);
}

static inline unsigned int getKmerBits(const BaseMatrix *subMat, const Parameters &par, int seqType) {
    const int kmerSize = (par.adjustKmerLength && Parameters::isEqualDbtype(seqType, Parameters::DBTYPE_NUCLEOTIDES)) ? std::min(par.kmerSize + 5, 23) : par.kmerSize;
    return (kmerSize * MathUtil::log2(subMat->alphabetSize - 1) >= 64) ? 64 : MathUtil::getBitWidth(MathUtil::ipow<size_t>(subMat->alphabetSize - 1, kmerSize) - 1);
}

static inline size_t computeSeqKmerCount(int seqLen, size_t kmerSize, size_t chooseTopKmer, float chooseTopKmerScale) {
    int kmerAdjustedSeqLen = std::max(1, seqLen - static_cast<int>(kmerSize) + 2);
    return std::min(kmerAdjustedSeqLen, static_cast<int>(chooseTopKmer + (chooseTopKmerScale * seqLen)));
}

// sorted by adjKey, the first of each counts
template <typename Candidates>
static inline void selectGroupRepSeqs(std::vector<size_t> &reps, size_t maxRepSeqCount, const Candidates &candidates) {
    short *subMatPos[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    unsigned int repAdjKey = 0;
    while (reps.size() < maxRepSeqCount) {
        for (int j = 0; reps.empty() == false && j < 6; j++) {
            subMatPos[j] = adjSubMat->subMatrix[PackedKmerPosition::getAdjacentSeq(repAdjKey, j)];
        }
        bool hasBest = false;
        size_t bestCandidate = 0;
        unsigned int bestAdjKey = 0;
        int bestScore = INT_MAX;
        unsigned int prevAdjKey = 0;
        for (size_t i = 0; i < candidates.size(); i++) {
            const unsigned int adjKey = candidates.getAdjKey(i);
            if (i > 0 && adjKey == prevAdjKey) {
                continue;
            }
            prevAdjKey = adjKey;
            const size_t candidate = candidates.getPosition(i);
            size_t rep = 0;
            while (rep < reps.size() && (candidates.isBefore(candidate, reps[rep]) || candidates.isBefore(reps[rep], candidate))) {
                rep++;
            }
            if (rep < reps.size()) {
                continue;
            }
            int score = 0;
            for (int j = 0; reps.empty() == false && j < 6; j++) {
                score += subMatPos[j][PackedKmerPosition::getAdjacentSeq(adjKey, j)];
            }
            if (hasBest == false || score < bestScore || (score == bestScore && candidates.isBefore(candidate, bestCandidate))) {
                hasBest = true;
                bestScore = score;
                bestCandidate = candidate;
                bestAdjKey = adjKey;
            }
        }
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
                                                const std::vector<size_t> &readChunkOffsets, const KmerSource &source, bool onlyCountTableKmers);

template <bool includeAdjacency>
void kmermatcherLinfinity(Parameters &par, DBReader<DBKeyType> &seqDbr, BaseMatrix *subMat, size_t memoryLimit, float kmersPerSequenceScale);

#undef SIZE_T_MAX


#endif
