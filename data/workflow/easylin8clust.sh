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
fi

# mark finished steps
if notExists "${TMP_PATH}/createtsv.done"; then
    printStep "createtsv, write the cluster table"
    removeFiles "${RESULTS}_cluster.tsv".[0-9] "${RESULTS}_cluster.tsv".[0-9][0-9] "${RESULTS}_cluster.tsv".[0-9][0-9][0-9] "${TMP_PATH}/clu_tsv"*
    # shellcheck disable=SC2086
    $RUNNER "$MMSEQS" createtsv "${TMP_PATH}/input" "${TMP_PATH}/input" "${TMP_PATH}/clu" "${RESULTS}_cluster.tsv" ${CREATETSV_PAR} \
        || fail "createtsv died"
    touch "${TMP_PATH}/createtsv.done"
else
    printStep "createtsv, already done"
fi

if notExists "${TMP_PATH}/result2flat.done"; then
    printStep "result2flat, write the representative sequences"
    removeFiles "${RESULTS}_rep_seq.fasta".[0-9] "${RESULTS}_rep_seq.fasta".[0-9][0-9] "${RESULTS}_rep_seq.fasta".[0-9][0-9][0-9] "${TMP_PATH}/clu_fasta"*
    # shellcheck disable=SC2086
    $RUNNER "$MMSEQS" result2flat "${TMP_PATH}/input" "${TMP_PATH}/input" "${TMP_PATH}/clu" "${RESULTS}_rep_seq.fasta" ${RESULT2FLAT_PAR} \
        || fail "result2flat died"
    touch "${TMP_PATH}/result2flat.done"
else
    printStep "result2flat, already done"
fi

if [ -n "${REMOVE_TMP}" ]; then
    for DB in input input_h clu; do
        # shellcheck disable=SC2086
        "$MMSEQS" rmdb "${TMP_PATH}/${DB}" ${VERBOSITY}
    done
    rm -rf "${TMP_PATH}/clu_tmp"
    rm -f "${TMP_PATH}/easylin8clust.sh"
fi
rm -f "${TMP_PATH}/result2flat.done" "${TMP_PATH}/createtsv.done"

if [ -n "$PRINT_STEPS" ]; then
    SECONDS_TOTAL=$(($(date +%s) - START))
    echo "=== easy-lin8clust finished in $((SECONDS_TOTAL / 3600))h $((SECONDS_TOTAL % 3600 / 60))m $((SECONDS_TOTAL % 60))s ==="
    echo "Cluster table:            ${RESULTS}_cluster.tsv.<node>, one file per node"
    echo "Representative sequences: ${RESULTS}_rep_seq.fasta.<node>, one file per node"
fi
