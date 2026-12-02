# Explicit Example --- Single Composition

This example runs the full workflow (00--07) for one explicit co-doped composition using oxide reference

## Run

```bash
dopingflow run-all -c input.toml
```

Results will be written to: 
- random_structures/ 
- results_database.csv

For DPA4 or DPA4C calculator settings, see [the DeePMD configuration examples](../dpa_backends/README.md). Use a matching local checkpoint and preserve consistent energy references.
