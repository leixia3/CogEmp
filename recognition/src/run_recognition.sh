#!/bin/bash
eval "$(conda shell.bash hook)"

INPUT_FILE="./input.txt"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input-file)
            INPUT_FILE="$2"
            shift
            ;;
        *)
            echo "错误：未知参数 $1" >&2
            exit 1
            ;;
    esac
    shift
done

conda activate aog || {
    echo "环境激活失败"
    exit 1
}
python recognition.py --input-file "$INPUT_FILE"

conda deactivate