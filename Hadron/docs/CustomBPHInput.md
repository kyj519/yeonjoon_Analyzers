# Custom BPH NanoAOD input

[Documentation index](README.md)

The 2024 `TTLJ_powheg_CustomBPH` sample points to the site-local custom
production through one recursive `path_glob`.  Submit it like any other sample:

```bash
SKNano.py -a AnalyzerName -i TTLJ_powheg_CustomBPH -e 2024 -n 10
```

The schema is isolated in `Hadron/schema/CustomBPHBranches.json`; it never
modifies the backend's canonical NanoAOD schema. Hadron codegen creates
module-local, event-scoped lazy views and registers their typed columns at
runtime through `BranchManager`.

An analyzer reads only the fields it touches:

```cpp
const auto &candidates = customBPH_->lambdaC();
for (const auto candidate : candidates) {
    const float pt = candidate.pt();
    const float storedMass = candidate.mass();
    const auto proton = candidate.proton(); // canonical assignment 0
    const float protonPt = proton.pt();
}
```

`available()` is false on ordinary NanoAOD. Hadron requires the complete
CustomBPH schema and therefore fails analyzer initialization on ordinary input.
A partially present collection, type conflict, count mismatch, or vector-length
mismatch is a configuration error. Rows are zero-copy and reject use after the
loader advances to the next event. Call `snapshot()` only in a consumer that
explicitly needs owned values.

Fields listed in `optional_fields` are schema-evolution fields. Missing
floating or signed values read as `-999`, missing unsigned values read as zero,
and missing booleans read as false. Required fields still fail during
collection binding.

The compact production stores daughter kinematics and quality once in
`HadronTrack`. Candidate `trk*Idx`, `softPiIdx`, `protonIdx`, and `pionIdx`
values are event-local foreign keys into that collection. To add or change a
custom branch, edit only `CustomBPHBranches.json` and rebuild.
The generator updates registration and typed row accessors together. LambdaC
`proton()`, `kaon()`, and `pion()` follow canonical assignment 0
(`trk1/trk2/trk3`); hypothesis-expanded training must use the documented mask
ordering instead of assuming those roles for every assignment.
