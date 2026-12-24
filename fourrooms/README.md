# FourRooms ledgers and analysis

This directory archives the recorded FourRooms protocols, episode/value ledgers,
and analysis scripts used by the paper and `supplement/supplement.pdf`.

Included studies:

- `unified_fourrooms/` — gate × failure × fallback factorial and confirmation records
- `occupancy_plugin_fourrooms/` — occupancy-plugin diagnostic
- `joint_selection_fourrooms/` — joint selection records
- `frtc_large_library/` — large-library selection and sealed-audit ledgers
- `frtc_strong_baselines/` — strong-baseline confirmation ledgers
- `frtc_library_compression_audit/` — library-compression audit
- `frtc_engineering/` and `frtc_engineering_v2/` — engineering timing records

The historical runners import FourRooms simulator sources that were not
redistributed with the original artifact (`<FOURROOMS_SOURCE_ROOT>`). The packed
CSV/JSON ledgers are sufficient to rerun the aggregate analyses. From this
directory, after installing `requirements-analysis.txt`:

```text
python unified_fourrooms/analyze_factorial.py --split confirmation
python frtc_large_library/analyze_frtc.py --stage final
python frtc_strong_baselines/analyze_strong_baselines.py --stage final
```
