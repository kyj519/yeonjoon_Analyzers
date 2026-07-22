# yeonjoon_Analyzers

Analysis modules for the SKNano NanoAODv15 backend. Vcb, CalibrationTree, and
Hadron are independent libraries and ROOT dictionaries. The backend is added
as a parent build:

```bash
./scripts/build.sh --analysis-module-dir /path/to/yeonjoon_Analyzers
```

CustomBPH input schema and views are owned by the Hadron module. The canonical
NanoAOD schema remains in SKNanoAnalyzer.

Targets are enabled by default and may be disabled independently with
`-DYEONJOON_BUILD_VCB=OFF`, `-DYEONJOON_BUILD_CALIBRATION_TREE=OFF`, or
`-DYEONJOON_BUILD_HADRON=OFF`. CalibrationTree shares only analysis-neutral
configuration from `CommonInput`; Hadron links directly to AnalyzerFramework.
