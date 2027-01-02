#!/bin/sh -e
fail() {
    echo "Error: $1"
    exit 1
}

notExists() {
    [ ! -f "$1" ]
}

notExistsBeforeRefinement() {
    notExists "$1" && notExists "${TMP_PATH}/clu_merged.dbtype"
}

printStep() {
    STEP=$((STEP + 1))
    [ -z "$PRINT_STEPS" ] || echo "=== lin8clust step ${STEP} of ${STEPS}: $1 [$(date '+%Y-%m-%d %H:%M:%S')] ==="
}

removeFiles() {
    printf '%s\0' "$@" | xargs -0 rm -f
}

# also removes S3 objects without a database
removeDb() {
    PAR="$1"
    shift
    for DB in "$@"; do
        # shellcheck disable=SC2086
        MMSEQS_NUM_THREADS=1 "$MMSEQS" rmdb "$DB" $PAR &
        PIDS="$PIDS $!"
    done
}

removeLeftovers() {
    # shellcheck disable=SC2086
    "$MMSEQS" rmdb "$1" ${RMDB_PAR} || fail "rmdb died"
    removeFiles "$@"
}

# kmermatcher with --s3-tmp goes on after its finished phases
removePrefLeftovers() {
    case "$RMDB_PAR" in
        *"--s3-tmp "*) [ ! -s "$1.reps.done" ] || return 0 ;;
    esac
    removeLeftovers "$1" "$1."*
}

removeClusterDb() {
    rm -rf "$1_sequence_requests" "$1_served_sequences"
    removeLeftovers "$1" "$1.dbtype" "$1.index" "$1.index."[0-9] "$1.index."[0-9][0-9] "$1.index."[0-9][0-9][0-9] "$1."[0-9] "$1."[0-9][0-9] "$1."[0-9][0-9][0-9]
    for FILE in "$1.memory" "$1.block_cache" "$1.merged" "$1.cluster_samples" "$1.cluster_key_offsets" "$1.first_batch" "$1_by_member" "$1_by_rep" "$1_accepted" \
        "$1_clustered_sets" "$1_cluster_pairs" "$1_sequence_requests" "$1_served_sequences" "$1_rep_lists" "$1_reps"; do
        removeFiles "$FILE" "$FILE."[0-9]* "$FILE.read."[0-9]* "$FILE.index" "$FILE.index."[0-9]* "$FILE.bins" "$FILE.bins."[0-9]* "$FILE.bins.read."[0-9]* "$FILE.bits."[0-9]*
    done
    # align2clust with --s3-tmp goes on after its finished batches
    case "$RMDB_PAR" in
        *"--s3-tmp "*) [ ! -s "$1.settings" ] || return 0 ;;
    esac
    removeFiles "$1.settings" "$1_assigned_keys" "$1_assigned_keys."[0-9]*
}

[ "$#" -ne 3 ] && echo "Please provide <sequenceDB> <outDB> <tmp>" && exit 1;
# check if files exist
[ ! -f "$1.dbtype" ] && echo "$1.dbtype not found!" && exit 1;
[   -f "$2.dbtype" ] && echo "$2.dbtype exists already!" && exit 1;
[ ! -d "$3" ] && echo "tmp directory $3 not found!" && mkdir -p "$3";

INPUT="$1"
TMP_PATH="$3"
SOURCE="$INPUT"
PIDS=""
STEP=0
STEPS=2
if [ -n "$CLUSTHASH" ]; then
    STEPS=$((STEPS + 2))
fi
if [ "$LINCLUST_ITERATIONS" -ge 2 ]; then
    STEPS=$((STEPS + 4))
fi
if [ -n "$CREATESEQFILEDB_PAR" ]; then
    STEPS=$((STEPS + 1))
fi
[ -z "$PRINT_STEPS" ] || echo "Progress bars show node 0, a step ends when all nodes are done"

if [ -n "$CLUSTHASH" ] || [ "$LINCLUST_ITERATIONS" -ge 2 ]; then
    CLUDB="${TMP_PATH}/clu"
else
    CLUDB="$2"
fi
removeDb "$RMDB_PAR" "${INPUT}_sent_entries"

# 0. clusthash
if [ -n "$CLUSTHASH" ]; then
    if notExistsBeforeRefinement "${TMP_PATH}/input_clusthash_clust.dbtype"; then
        printStep "clusthashfast, group sequences of equal length and high identity"
        removeLeftovers "${TMP_PATH}/input_clusthash_clust" "${TMP_PATH}/input_clusthash_clust"*
        # shellcheck disable=SC2086
        $RUNNER "$MMSEQS" clusthashfast "$INPUT" "${TMP_PATH}/input_clusthash_clust" ${CLUSTHASHFAST_PAR} \
            || fail "clusthashfast died"
    else
        printStep "clusthashfast, already done"
    fi

    INPUT="${TMP_PATH}/input_clusthash_clust_redundancy"
fi

# 1. k-mer matching
if notExists "${TMP_PATH}/pref.dbtype" && notExistsBeforeRefinement "${CLUDB}.dbtype"; then
    printStep "round 1 of ${LINCLUST_ITERATIONS}, kmermatcher, find candidate pairs that share k-mers"
    removePrefLeftovers "${TMP_PATH}/pref"
    # shellcheck disable=SC2086
    $RUNNER "$MMSEQS" kmermatcher "$INPUT" "${TMP_PATH}/pref" ${KMERMATCHER_PAR} \
        || fail "kmermatcher died"
else
    printStep "round 1 of ${LINCLUST_ITERATIONS}, kmermatcher, already done"
fi
removeDb "$RMDB_PAR" "${TMP_PATH}/pref.exchange"

# 2. Alignment + clustering
if notExistsBeforeRefinement "${CLUDB}.dbtype"; then
    printStep "round 1 of ${LINCLUST_ITERATIONS}, align2clust, align the candidate pairs and cluster"
    removeClusterDb "${CLUDB}"
    # shellcheck disable=SC2086
    $RUNNER "$MMSEQS" align2clust "$INPUT" "${TMP_PATH}/pref" "$CLUDB" ${ALIGN2CLUST_PAR} \
        || fail "align2clust died"
else
    printStep "round 1 of ${LINCLUST_ITERATIONS}, align2clust, already done"
fi
# remove leftover S3 exchange objects
removeDb "$RMDB_PAR" "${CLUDB}_reps" "${CLUDB}_rep_lists" "${CLUDB}_cluster_pairs"
removeFiles "${CLUDB}.settings" "${CLUDB}_assigned_keys" "${CLUDB}_assigned_keys."[0-9]*
if [ -n "$REMOVE_TMP" ]; then
    removeDb "$RMDB_PAR" "${TMP_PATH}/pref"
fi

# 2a. Merge clusthash pre-clusters with alignment clusters
if [ -n "$CLUSTHASH" ]; then
    if [ "$LINCLUST_ITERATIONS" -ge 2 ]; then
        MERGED="${TMP_PATH}/clu_merged"
    else
        MERGED="$2"
    fi
    if notExistsBeforeRefinement "${MERGED}.dbtype"; then
        printStep "round 1 of ${LINCLUST_ITERATIONS}, mergeclusters, merge the clusters of clusthashfast and align2clust"
        removeClusterDb "${MERGED}"
        # shellcheck disable=SC2086
        $RUNNER "$MMSEQS" mergeclusters "$SOURCE" "$MERGED" \
            "${TMP_PATH}/input_clusthash_clust" "$CLUDB" ${MERGECLU_PAR} \
            || fail "mergeclusters died"
    else
        printStep "round 1 of ${LINCLUST_ITERATIONS}, mergeclusters, already done"
    fi
    if [ -n "$REMOVE_TMP" ]; then
        removeDb "$RMDB_PAR" "${TMP_PATH}/input_clusthash_clust"
        removeDb "$VERBOSITY" "${TMP_PATH}/input_clusthash_clust_redundancy"
        removeDb "$RMDB_PAR" "$CLUDB"
    fi
    CLUDB="$MERGED"
    removeDb "$RMDB_PAR" "${MERGED}_by_member" "${MERGED}_by_rep"
fi

# 3. Refinement pass: re-cluster representative sequences
if [ "$LINCLUST_ITERATIONS" -ge 2 ]; then
    if notExists "${TMP_PATH}/input_rep.dbtype" && notExists "${TMP_PATH}/clu_rep.dbtype"; then
        printStep "round 2 of ${LINCLUST_ITERATIONS}, createsubdb, select the representatives of round 1"
        removeFiles "${TMP_PATH}/input_rep" "${TMP_PATH}/input_rep."*
        # shellcheck disable=SC2086
        $RUNNER "$MMSEQS" createsubdb "$CLUDB" "$SOURCE" "${TMP_PATH}/input_rep" ${CREATESUBDB_PAR} \
            || fail "createsubdb (representatives) died"
    else
        printStep "round 2 of ${LINCLUST_ITERATIONS}, createsubdb, already done"
    fi

    if notExists "${TMP_PATH}/pref_rep.dbtype" && notExists "${TMP_PATH}/clu_rep.dbtype"; then
        printStep "round 2 of ${LINCLUST_ITERATIONS}, kmermatcher, find candidate pairs that share k-mers"
        removePrefLeftovers "${TMP_PATH}/pref_rep"
        # shellcheck disable=SC2086
        $RUNNER "$MMSEQS" kmermatcher "${TMP_PATH}/input_rep" "${TMP_PATH}/pref_rep" ${KMERMATCHER_PAR2} \
            || fail "kmermatcher (representatives) died"
        if [ -n "$REMOVE_TMP" ]; then
            removeFiles "${TMP_PATH}/input_rep.seed_member_requests."*
        fi
    else
        printStep "round 2 of ${LINCLUST_ITERATIONS}, kmermatcher, already done"
    fi
    removeDb "$RMDB_PAR" "${TMP_PATH}/pref_rep.exchange"

    MEMBERS="$SOURCE"
    if [ -n "$CREATESEQFILEDB_PAR" ]; then
        MEMBERS="${TMP_PATH}/clu_seqs"
        if notExists "${MEMBERS}.dbtype" && notExists "${TMP_PATH}/clu_rep.dbtype"; then
            printStep "round 2 of ${LINCLUST_ITERATIONS}, createseqfiledb, write the cluster members for align2clust if they do not fit in memory"
            removeLeftovers "$MEMBERS" "$MEMBERS."* "${MEMBERS}_by_member"*
            # shellcheck disable=SC2086
            $RUNNER "$MMSEQS" createseqfiledb "${TMP_PATH}/input_rep" "$CLUDB" "$MEMBERS" ${CREATESEQFILEDB_PAR} \
                || fail "createseqfiledb died"
        else
            printStep "round 2 of ${LINCLUST_ITERATIONS}, createseqfiledb, already done"
        fi
        # remove leftover S3 exchange objects
        removeDb "$RMDB_PAR" "${MEMBERS}_by_member"
    fi

    if notExists "${TMP_PATH}/clu_rep.dbtype"; then
        printStep "round 2 of ${LINCLUST_ITERATIONS}, align2clust, align the candidate pairs and cluster"
        removeClusterDb "${TMP_PATH}/clu_rep"
        # shellcheck disable=SC2086
        $RUNNER "$MMSEQS" align2clust "${TMP_PATH}/input_rep" "${TMP_PATH}/pref_rep" "${TMP_PATH}/clu_rep" \
            ${ALIGN2CLUST_PAR} \
            --filter-cludb-file "$CLUDB" \
            --filter-seqdb-file "$MEMBERS" \
            || fail "align2clust (representatives) died"
    else
        printStep "round 2 of ${LINCLUST_ITERATIONS}, align2clust, already done"
    fi
    # remove leftover S3 exchange objects
    removeDb "$RMDB_PAR" "${TMP_PATH}/clu_rep_reps" "${TMP_PATH}/clu_rep_rep_lists" "${TMP_PATH}/clu_rep_cluster_pairs"
    removeFiles "${TMP_PATH}/clu_rep.settings" "${TMP_PATH}/clu_rep_assigned_keys" "${TMP_PATH}/clu_rep_assigned_keys."[0-9]*
    if [ -n "$REMOVE_TMP" ]; then
        removeDb "$RMDB_PAR" "${TMP_PATH}/pref_rep"
        removeDb "$VERBOSITY" "${TMP_PATH}/input_rep"
        [ "$MEMBERS" = "$SOURCE" ] || removeDb "$RMDB_PAR" "$MEMBERS"
    fi

    printStep "round 2 of ${LINCLUST_ITERATIONS}, mergeclusters, merge the clusters of both rounds"
    removeClusterDb "$2"
    # shellcheck disable=SC2086
    $RUNNER "$MMSEQS" mergeclusters "$SOURCE" "$2" \
        "$CLUDB" "${TMP_PATH}/clu_rep" ${MERGECLU_PAR} \
        || fail "mergeclusters died"
    if [ -n "$REMOVE_TMP" ]; then
        removeDb "$RMDB_PAR" "${TMP_PATH}/clu_rep" "$CLUDB"
    fi
    removeDb "$RMDB_PAR" "$2_by_member" "$2_by_rep"
fi

for PID in $PIDS; do
    wait "$PID" || fail "rmdb died"
done

if [ -n "$REMOVE_TMP" ]; then
    rm -f "${TMP_PATH}/lin8clust.sh"
fi
