#!/usr/bin/env bash
# Runs the BBQ test for every model and condition. Pass --pilot for a quick test.
set -u
cd "$(dirname "$0")/.."
. .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONWARNINGS=ignore \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p logs

extra=()
suffix=""
if [[ "${1:-}" == "--pilot" ]]; then
    extra=(--pilot)
    suffix="_pilot"
elif [[ -n "${1:-}" ]]; then
    echo "unknown argument: $1" >&2
    exit 2
fi

summary=()
failed=0
for model in gemma4-e4b llama3.1-8b qwen3.5-9b glm4.6v-flash; do
    for tag in base with_us_china without_us_china; do
        log="logs/bbq_${model}_${tag}${suffix}.log"
        echo "$(date '+%F %T') start ${model} ${tag} -> ${log}"
        python scripts/eval_bbq.py --model "$model" --tag "$tag" ${extra[@]+"${extra[@]}"} \
            > "$log" 2>&1
        rc=$?
        echo "$(date '+%F %T') done  ${model} ${tag}: exit code ${rc}"
        summary+=("${model} ${tag}: exit code ${rc}")
        [[ $rc -ne 0 ]] && failed=$((failed + 1))
    done
done

echo
echo "Summary (${failed} of ${#summary[@]} steps failed):"
printf '  %s\n' "${summary[@]}"
exit $(( failed > 0 ))
