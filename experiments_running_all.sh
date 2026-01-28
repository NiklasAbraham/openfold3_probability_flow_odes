for json in nele_selected_data_run/json_output/*.json; do
    query_name=$(basename "$json" .json)
    ./run_mini_benchmark.sh "$json" "./benchmark_${query_name}"
done