#!/bin/bash
# Shared station guards for the build notebooks. Run from the AIP root.
set -euo pipefail

case "${1:-}" in
    preflight)
        for tool in eais-tools make jq curl timeout git "$TRTEXEC"; do
            command -v "$tool" > /dev/null || { echo "missing: $tool" >&2; exit 1; }
        done
        test -d /opt/nvidia/deepstream/deepstream/sources/includes
        head -n 1 /etc/nv_tegra_release
        /usr/local/cuda/bin/nvcc --version | grep release
        banner=$("$TRTEXEC" --help 2>&1 || true)
        [[ $banner =~ TensorRT\ v[0-9]+ ]] && echo "${BASH_REMATCH[0]}"
        "$PYTHON" tools/notebook_helpers.py runtime
        df -h . | tail -n 1
        ;;
    scan)
        if ! curl -fsS -X POST "$MS3/aiprocessor/scan/$AIP_ID?force=false" > /dev/null; then
            echo "Targeted scan failed. If this AIP is registered with ms7, coordinate with the station administrator." >&2
            exit 1
        fi
        AIP=$(curl -fsS "$MS3/aiprocessors" | jq -ec --arg id "$AIP_ID" '.[] | select(.unique_id == $id)')
        test "$(jq -r .version <<< "$AIP")" = "$(jq -r .version manifest.json)"
        expected=$(jq -er .primary_processor.model manifest.json)
        jq -e --arg model "$expected" '.primary_processor.model == $model' <<< "$AIP" > /dev/null || {
            echo "Registered detector does not match the selected flavor; stop before testing." >&2; exit 1; }
        echo "OK: ms3 lists $AIP_ID v$(jq -r .version <<< "$AIP") (pk $(jq -r .pk <<< "$AIP"))"
        ;;
    pipeline-test)
        eais_resources() { curl -fsS "$MS3/$1" | jq '[.[] | select(.name | startswith("eais_"))] | length'; }
        [ "$(eais_resources pipelines)" = 0 ] && [ "$(eais_resources medias)" = 0 ] || {
            echo "eais_* pipelines or media already exist: another test owns them" >&2; exit 1; }
        mkdir -p tmp && rm -f tmp/callback_dump.json
        status=0
        COLUMNS=160 timeout --signal=INT --kill-after=30 90 eais-tools pipeline test --aip "$AIP_ID" \
            --inputs_num 1 --callback_output --retain_resources --dump_file tmp/callback_dump.json || status=$?
        [ "$status" = 0 ] || [ "$status" = 124 ]
        ;;
    cleanup)
        if [ "${CLEANUP_EAIS_RESOURCES:-0}" = 1 ]; then
            curl -fsS "$MS3/pipelines" | jq -e --arg id "$PIPELINE_ID" \
                '[.[] | select(.name | startswith("eais_")) | .pk] == [$id]' > /dev/null
            curl -fsS "$MS3/medias" | jq -e '[.[] | select(.name | startswith("eais_"))] | length <= 1' > /dev/null
            eais-tools pipeline clean
            curl -fsS "$MS3/pipelines" | jq -e --arg id "$PIPELINE_ID" 'all(.[]; .pk != $id)' > /dev/null
        else
            echo "Skipped station-wide pipeline cleanup; set CLEANUP_EAIS_RESOURCES=True only on a reserved station."
        fi
        sha256sum "${AIP_ID}_dist.tgz"
        ;;
    *)
        echo "Usage: bash bin/notebook-checks.sh {preflight|scan|pipeline-test|cleanup}" >&2
        exit 2
        ;;
esac
