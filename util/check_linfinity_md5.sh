#!/bin/bash
# Cluster examples/DB.fasta with easy-lin8clust on 1 and on 3 local ranks and compare the sorted cluster tables.
# Usage: util/check_linfinity_md5.sh <mmseqs binary> <work folder> [extra easy-lin8clust parameters]
# NODE_RUNNER may name another --node-runner, the default starts the ranks on this machine.
set -eu
[ "$#" -lt 2 ] && echo "Please provide <mmseqs> <workDir> [parameters]" && exit 1
MMSEQS=$(readlink -f "$1")
WORK="$2"
shift 2
INPUT=$(readlink -f "$(dirname "$0")/../examples/DB.fasta")
mkdir -p "$WORK"
WORK=$(readlink -f "$WORK")

RUNNER="${NODE_RUNNER:-$WORK/noderun.sh}"
if [ -z "${NODE_RUNNER:-}" ]; then
    cat > "$RUNNER" <<'EOF'
#!/bin/bash
# start NODES ranks with SLURM_PROCID and SLURM_STEP_NUM_TASKS, kill the others if one fails
P=${NODES:-1}
export MMSEQS_STEP_ID="$$.$(date +%s%N)"
pids=()
for ((r = 0; r < P; r++)); do
    SLURM_PROCID=$r SLURM_STEP_NUM_TASKS=$P "$@" &
    pids+=($!)
done
rc=0
for ((left = P; left > 0; left--)); do
    wait -n
    s=$?
    if [ "$s" -ne 0 ] && [ "$rc" -eq 0 ]; then
        rc=$s
        echo "A rank of $2 exited with $s, killing the other ranks" >&2
        kill "${pids[@]}" 2>/dev/null
    fi
done
exit "$rc"
EOF
    chmod +x "$RUNNER"
fi

MD5S=""
for P in 1 3; do
    RUN="$WORK/P$P"
    rm -rf "$RUN"
    mkdir -p "$RUN"
    if ! NODES=$P MMSEQS_RUN_ID="check_linfinity_md5.$$.$P" "$MMSEQS" easy-lin8clust "$INPUT" "$RUN/res" "$RUN/tmp" --node-runner "$RUNNER" "$@" > "$RUN/log" 2>&1; then
        echo "easy-lin8clust failed on $P ranks, see $RUN/log"
        exit 1
    fi
    cat "$RUN"/res_cluster.tsv* > "$RUN/all.tsv"
    [ -s "$RUN/all.tsv" ] || { echo "No cluster table on $P ranks, see $RUN/log"; exit 1; }
    MD5=$(sort "$RUN/all.tsv" | md5sum | cut -d' ' -f1)
    echo "P=$P $MD5"
    MD5S="$MD5S $MD5"
done

set -- $MD5S
if [ "$1" != "$2" ]; then
    echo "Cluster tables differ between 1 and 3 ranks"
    exit 1
fi
rm -rf "$WORK/P1" "$WORK/P3"
[ -n "${NODE_RUNNER:-}" ] || rm -f "$RUNNER"
echo "Cluster tables are equal"
