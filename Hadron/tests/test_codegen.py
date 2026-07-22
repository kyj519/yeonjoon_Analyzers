#!/usr/bin/env python3
import importlib.util
import json
import sys
from pathlib import Path

schema_path = Path(sys.argv[1])
generator_path = Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("custom_bph_codegen", generator_path)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)

generated = module.generate(json.loads(schema_path.read_text(encoding="utf-8")))
required = (
    "const LambdaCToPKPiViewCollection &lambdaC() const",
    "HadronTrackView proton() const",
    "Snapshot snapshot() const",
    "void validateRequired() const",
    "[CustomBPHInput] stale row view",
    "[CustomBPHInput] missing LambdaCToPKPi_pt",
    "[CustomBPHInput] length mismatch for LambdaCToPKPi_pt",
)
for token in required:
    if token not in generated:
        raise AssertionError(f"generated CustomBPH API is missing: {token}")

if "GetAllLambdaCToPKPiViews" in generated:
    raise AssertionError("generated API leaked the removed flat-loader interface")
