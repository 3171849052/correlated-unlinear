set -e
pids=()
for i in 0 1 2 3;do
 python -u replay.py "$i" "$1" >"gpu${i}_$1.log" 2>&1 &
 pids+=($!)
done
for pid in "${pids[@]}";do wait "$pid";done
