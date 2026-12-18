set -eo pipefail
source env.sh
for i in 0 1 2 3; do
 python matched.py "$i" &
 pids+=($!)
done
for pid in "${pids[@]}";do wait "$pid";done
python matched.py |tee outputs/r20/matched.txt
