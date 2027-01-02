#!/bin/sh -e
fail() {
    echo "Error: $1"
    exit 1
}

notExists() {
   [ ! -f "$1" ]
}

printStep() {
    STEP=$((STEP + 1))
    [ -z "$PRINT_STEPS" ] || echo "=== easy-lin8clust step ${STEP} of ${STEPS}: $1 [$(date '+%Y-%m-%d %H:%M:%S')] ==="
}

removeFiles() {
    printf '%s\0' "$@" | xargs -0 rm -f
}

# results for S3 are in --local-tmp of every node
removeResults() {
    # shellcheck disable=SC2016,SC2086
    ${S3_RESULTS:+$RUNNER} sh -c 'rm -f "$1".[0-9] "$1".[0-9][0-9] "$1".[0-9][0-9][0-9]' sh "${RESULTS}$1"
}

moveResults() {
    # shellcheck disable=SC2016,SC2086
    [ -z "$S3_RESULTS" ] || $RUNNER sh -c 'for FILE in "$1".[0-9]*; do aws s3 mv --only-show-errors "$FILE" "$2.${FILE##*.}" || exit 1; done' \
        sh "${RESULTS}$1" "${S3_RESULTS}$1"
}

[ -z "$S3_RESULTS" ] || command -v aws > /dev/null || fail "The AWS CLI is needed for results in S3"

START=$(date +%s)
STEP=0
STEPS=4
# the clean-up after result2flat removes the databases
if notExists "${TMP_PATH}/result2flat.done" && notExists "${TMP_PATH}/input.dbtype"; then
    printStep "createdb, read the sequences"
    removeFiles "${TMP_PATH}/input" "${TMP_PATH}/input."* "${TMP_PATH}/input_h"* "${TMP_PATH}/input_sent_"*
    # shellcheck disable=SC2086
    $RUNNER "$MMSEQS" createdb "$@" "${TMP_PATH}/input" ${CREATEDB_PAR} \
        || fail "createdb died"
else
    printStep "createdb, already done"
fi

if notExists "${TMP_PATH}/result2flat.done" && notExists "${TMP_PATH}/clu.dbtype"; then
    printStep "lin8clust, cluster the sequences, its own steps follow"
    # shellcheck disable=SC2086
    "$MMSEQS" lin8clust "${TMP_PATH}/input" "${TMP_PATH}/clu" "${TMP_PATH}/clu_tmp" ${CLUSTER_PAR} \
        || fail "lin8clust died"
else
    printStep "lin8clust, already done"
    # remove leftover S3 exchange objects
    for DB in input_sent_entries clu_by_member clu_by_rep clu_tmp/latest/clu_reps clu_tmp/latest/clu_merged_by_member \
        clu_tmp/latest/clu_merged_by_rep clu_tmp/latest/clu_seqs_by_member clu_tmp/latest/clu_rep_reps clu_tmp/latest/clu_rep_lists \
        clu_tmp/latest/clu_cluster_pairs clu_tmp/latest/clu_rep_rep_lists clu_tmp/latest/clu_rep_cluster_pairs; do
        # shellcheck disable=SC2086
        "$MMSEQS" rmdb "${TMP_PATH}/${DB}" ${RMDB_PAR} &
    done
fi

# mark finished steps
if notExists "${TMP_PATH}/createtsv.done"; then
    printStep "createtsv, write the cluster table"
    removeResults "_cluster.tsv"
    removeFiles "${TMP_PATH}/clu_tsv"*
    # shellcheck disable=SC2086
    $RUNNER "$MMSEQS" createtsv "${TMP_PATH}/input" "${TMP_PATH}/input" "${TMP_PATH}/clu" "${RESULTS}_cluster.tsv" ${CREATETSV_PAR} \
        || fail "createtsv died"
    # both results may not fit in --local-tmp
    moveResults "_cluster.tsv" || fail "aws s3 mv died"
    touch "${TMP_PATH}/createtsv.done"
else
    printStep "createtsv, already done"
fi
# remove leftover S3 exchange objects
# shellcheck disable=SC2086
"$MMSEQS" rmdb "${TMP_PATH}/clu_tsv_by_member" ${RMDB_PAR} &
# shellcheck disable=SC2086
"$MMSEQS" rmdb "${TMP_PATH}/clu_tsv_by_rep" ${RMDB_PAR} &

if notExists "${TMP_PATH}/result2flat.done"; then
    printStep "result2flat, write the representative sequences"
    removeResults "_rep_seq.fasta"
    removeFiles "${TMP_PATH}/clu_fasta"*
    # shellcheck disable=SC2086
    $RUNNER "$MMSEQS" result2flat "${TMP_PATH}/input" "${TMP_PATH}/input" "${TMP_PATH}/clu" "${RESULTS}_rep_seq.fasta" ${RESULT2FLAT_PAR} \
        || fail "result2flat died"
    moveResults "_rep_seq.fasta" || fail "aws s3 mv died"
    touch "${TMP_PATH}/result2flat.done"
else
    printStep "result2flat, already done"
fi

wait

if [ -n "${REMOVE_TMP}" ]; then
    for DB in input input_h clu clu_tmp/latest/pref clu_tmp/latest/pref_rep \
        clu_tmp/latest/input_clusthash_clust clu_tmp/latest/clu clu_tmp/latest/clu_rep clu_tmp/latest/clu_merged clu_tmp/latest/clu_seqs; do
        # shellcheck disable=SC2086
        "$MMSEQS" rmdb "${TMP_PATH}/${DB}" ${RMDB_PAR}
    done
    rm -rf "${TMP_PATH}/clu_tmp"
    rm -f "${TMP_PATH}/easylin8clust.sh"
fi
rm -f "${TMP_PATH}/result2flat.done" "${TMP_PATH}/createtsv.done"

if [ -n "$PRINT_STEPS" ]; then
    SECONDS_TOTAL=$(($(date +%s) - START))
    echo "=== easy-lin8clust finished in $((SECONDS_TOTAL / 3600))h $((SECONDS_TOTAL % 3600 / 60))m $((SECONDS_TOTAL % 60))s ==="
    echo "Cluster table:            ${S3_RESULTS:-$RESULTS}_cluster.tsv.<node>, one file per node"
    echo "Representative sequences: ${S3_RESULTS:-$RESULTS}_rep_seq.fasta.<node>, one file per node"
fi
