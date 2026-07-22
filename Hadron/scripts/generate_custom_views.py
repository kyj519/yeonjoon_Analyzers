#!/usr/bin/env python3
"""Generate module-local, event-scoped RNTuple row views."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CPP_TYPES = {
    "Float_t": "float",
    "Double_t": "double",
    "Int_t": "int",
    "UInt_t": "unsigned int",
    "Bool_t": "bool",
    "Short_t": "short",
    "UShort_t": "unsigned short",
    "UChar_t": "unsigned char",
    "ULong64_t": "ULong64_t",
}


def sentinel(cpp_type: str) -> str:
    if cpp_type in {"float", "double"}:
        return "-999"
    if cpp_type in {"int", "short"}:
        return "-999"
    if cpp_type == "bool":
        return "false"
    return "0"


def emit_collection(collection_name: str, config: dict) -> list[str]:
    view_name = config["view_name"]
    class_name = f"{view_name}ViewCollection"
    row_name = f"{view_name}View"
    count_name = config["count"]["name"]
    count_type = CPP_TYPES[config["count"]["type"]]
    optional_fields = set(config.get("optional_fields", []))
    fields = list(config["fields"].items())
    prefix = f"{collection_name}_"
    has_track_relations = view_name in {"Lambda", "LambdaCToPKPi"}

    lines = [
        f"class {class_name} {{",
        "public:",
        f"  class {row_name} {{",
        "  public:",
        "    struct Snapshot {",
        "      std::size_t index = 0;",
    ]
    for branch, leaf_type in fields:
        cpp_type = CPP_TYPES[leaf_type]
        method = branch[len(prefix):] if branch.startswith(prefix) else branch
        lines.append(f"      {cpp_type} {method} = {sentinel(cpp_type)};")
    lines.extend([
        "    };",
        f"    {row_name}(const {class_name} *owner, std::size_t index,",
        "             std::uint64_t epoch)",
        "        : owner_(owner), index_(index), epoch_(epoch) {}",
        "    std::size_t index() const { CheckEpoch(); return index_; }",
    ])
    for branch, leaf_type in fields:
        cpp_type = CPP_TYPES[leaf_type]
        method = branch[len(prefix):] if branch.startswith(prefix) else branch
        lines.extend([
            f"    {cpp_type} {method}() const {{",
            "      CheckEpoch();",
            f"      return owner_->{method}(index_);",
            "    }",
        ])
    if view_name == "Lambda":
        lines.extend([
            "    HadronTrackView proton() const { CheckEpoch(); return owner_->proton(index_); }",
            "    HadronTrackView pion() const { CheckEpoch(); return owner_->pion(index_); }",
        ])
    elif view_name == "LambdaCToPKPi":
        lines.extend([
            "    // Canonical assignment 0 is p/K/pi = trk1/trk2/trk3.",
            "    HadronTrackView proton() const { CheckEpoch(); return owner_->proton(index_); }",
            "    HadronTrackView kaon() const { CheckEpoch(); return owner_->kaon(index_); }",
            "    HadronTrackView pion() const { CheckEpoch(); return owner_->pion(index_); }",
        ])
    snapshot_values = ["index_"]
    snapshot_values.extend(
        (branch[len(prefix):] if branch.startswith(prefix) else branch) + "()"
        for branch, _ in fields
    )
    lines.append("    Snapshot snapshot() const {")
    lines.append("      CheckEpoch();")
    lines.append("      return {" + ", ".join(snapshot_values) + "};")
    lines.append("    }")
    lines.extend([
        "  private:",
        "    void CheckEpoch() const {",
        "      if (owner_->epoch() != epoch_)",
        "        throw SKNano::LogicError(\"[CustomBPHInput] stale row view\");",
        "    }",
        f"    const {class_name} *owner_ = nullptr;",
        "    std::size_t index_ = 0;",
        "    std::uint64_t epoch_ = 0;",
        "  };",
        "",
        "  class Iterator {",
        "  public:",
        f"    Iterator(const {class_name} *owner, std::size_t index)",
        "        : owner_(owner), index_(index) {}",
        f"    {row_name} operator*() const {{ return (*owner_)[index_]; }}",
        "    Iterator &operator++() { ++index_; return *this; }",
        "    bool operator!=(const Iterator &other) const {",
        "      return owner_ != other.owner_ || index_ != other.index_;",
        "    }",
        "  private:",
        f"    const {class_name} *owner_ = nullptr;",
        "    std::size_t index_ = 0;",
        "  };",
        "",
        f"  explicit {class_name}(AnalyzerCore &analyzer" +
        (", const HadronTrackViewCollection *tracks" if has_track_relations else "") + ")",
        f"      : analyzer_(&analyzer), count_(analyzer.GetScalarHandle<{count_type}>(",
        f"            \"{count_name}\", ColumnRequirement::Optional))",
    ])
    for branch, leaf_type in fields:
        cpp_type = CPP_TYPES[leaf_type]
        method = branch[len(prefix):] if branch.startswith(prefix) else branch
        lines[-1] += "," if branch == fields[0][0] else ""
        if branch != fields[0][0]:
            lines[-1] += ","
        lines.append(
            f"        {method}_(analyzer.GetColumnHandle<{cpp_type}>("
            f"\"{branch}\", ColumnRequirement::Optional))")
    if has_track_relations:
        lines[-1] += ","
        lines.append("        tracks_(tracks) {}")
    else:
        lines[-1] += " {}"
    lines.extend([
        "",
        "  bool available() const { return count_.available(); }",
        "  void validateConfiguration() const {",
        "    if (!available())",
        f"      throw SKNano::ConfigError(\"[CustomBPHInput] missing {count_name}\");",
    ])
    for branch, _ in fields:
        if branch in optional_fields:
            continue
        method = branch[len(prefix):] if branch.startswith(prefix) else branch
        lines.extend([
            f"    if (!{method}_.available())",
            f"      throw SKNano::ConfigError(\"[CustomBPHInput] missing {branch}\");",
        ])
    lines.extend([
        "  }",
        "  std::uint64_t epoch() const { return analyzer_->eventEpoch; }",
        "  std::size_t size() const {",
        "    Validate();",
        "    return validatedSize_;",
        "  }",
        "  bool empty() const { return size() == 0; }",
        f"  {row_name} operator[](std::size_t index) const {{",
        "    const auto collectionSize = size();",
        "    if (index >= collectionSize)",
        "      throw std::out_of_range(\"[CustomBPHInput] row index out of range\");",
        f"    return {row_name}(this, index, epoch());",
        "  }",
        "  Iterator begin() const { return Iterator(this, 0); }",
        "  Iterator end() const { return Iterator(this, size()); }",
        "",
    ])
    for branch, leaf_type in fields:
        cpp_type = CPP_TYPES[leaf_type]
        method = branch[len(prefix):] if branch.startswith(prefix) else branch
        optional = branch in optional_fields
        lines.extend([
            f"  {cpp_type} {method}(std::size_t index) const {{",
        ])
        if optional:
            lines.extend([
                f"    if (!{method}_.available()) return {sentinel(cpp_type)};",
            ])
        lines.extend([
            f"    return {method}_[index];",
            "  }",
        ])
    if view_name == "Lambda":
        lines.extend([
            "  HadronTrackView proton(std::size_t index) const { return Track(protonIdx(index)); }",
            "  HadronTrackView pion(std::size_t index) const { return Track(pionIdx(index)); }",
        ])
    elif view_name == "LambdaCToPKPi":
        lines.extend([
            "  HadronTrackView proton(std::size_t index) const { return Track(trk1Idx(index)); }",
            "  HadronTrackView kaon(std::size_t index) const { return Track(trk2Idx(index)); }",
            "  HadronTrackView pion(std::size_t index) const { return Track(trk3Idx(index)); }",
        ])
    lines.extend([
        "",
        "private:",
    ])
    if has_track_relations:
        lines.extend([
            "  HadronTrackView Track(int index) const {",
            "    if (!tracks_ || index < 0)",
            "      throw SKNano::ConfigError(\"[CustomBPHInput] invalid HadronTrack relation\");",
            "    return (*tracks_)[static_cast<std::size_t>(index)];",
            "  }",
        ])
    lines.extend([
        "  void Validate() const {",
        "    if (!available()) { validatedSize_ = 0; validatedEpoch_ = epoch(); return; }",
        "    if (validatedEpoch_ == epoch()) return;",
        "    const auto count = count_.get();",
        "    if (count < 0)",
        f"      throw SKNano::ConfigError(\"[CustomBPHInput] negative {count_name}\");",
        "    const auto expected = static_cast<std::size_t>(count);",
    ])
    for branch, _ in fields:
        method = branch[len(prefix):] if branch.startswith(prefix) else branch
        if branch in optional_fields:
            lines.append(f"    if ({method}_.available() && {method}_.size() != expected)")
        else:
            lines.extend([
                f"    if (!{method}_.available())",
                f"      throw SKNano::ConfigError(\"[CustomBPHInput] missing {branch}\");",
                f"    if ({method}_.size() != expected)",
            ])
        lines.append(
            f"      throw SKNano::ConfigError(\"[CustomBPHInput] length mismatch for {branch}\");")
    lines.extend([
        "    validatedSize_ = expected;",
        "    validatedEpoch_ = epoch();",
        "  }",
        "",
        "  AnalyzerCore *analyzer_ = nullptr;",
        f"  ScalarHandle<{count_type}> count_;",
    ])
    if has_track_relations:
        lines.append("  const HadronTrackViewCollection *tracks_ = nullptr;")
    for branch, leaf_type in fields:
        cpp_type = CPP_TYPES[leaf_type]
        method = branch[len(prefix):] if branch.startswith(prefix) else branch
        lines.append(f"  ColumnHandle<{cpp_type}> {method}_;")
    lines.extend([
        "  mutable std::uint64_t validatedEpoch_ =",
        "      std::numeric_limits<std::uint64_t>::max();",
        "  mutable std::size_t validatedSize_ = 0;",
        "};",
        f"using {row_name} = {class_name}::{row_name};",
        "",
    ])
    return lines


def generate(schema: dict) -> str:
    collections = schema["collections"]
    lines = [
        "#ifndef Hadron_CustomBPHInput_h",
        "#define Hadron_CustomBPHInput_h",
        "",
        "#include <AnalyzerFramework/AnalyzerCore.h>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <limits>",
        "#include <stdexcept>",
        "",
        "namespace HadronInput {",
        "",
    ]
    for name, config in collections.items():
        lines.extend(emit_collection(name, config))
    lines.extend([
        "class CustomBPHInput {",
        "public:",
        "  explicit CustomBPHInput(AnalyzerCore &analyzer)",
    ])
    initializers = []
    for _, config in collections.items():
        view = config["view_name"]
        member = view[0].lower() + view[1:] + "_"
        if view in {"Lambda", "LambdaCToPKPi"}:
            initializers.append(f"{member}(analyzer, &hadronTrack_)")
        else:
            initializers.append(f"{member}(analyzer)")
    lines.append("      : " + ", ".join(initializers) + " {}")
    for _, config in collections.items():
        view = config["view_name"]
        member = view[0].lower() + view[1:] + "_"
        method = view[0].lower() + view[1:]
        lines.extend([
            f"  const {view}ViewCollection &{method}() const {{ return {member}; }}",
        ])
    lines.append(
        "  const LambdaCToPKPiViewCollection &lambdaC() const { return lambdaCToPKPi_; }")
    lines.append("  void validateRequired() const {")
    for _, config in collections.items():
        view = config["view_name"]
        member = view[0].lower() + view[1:] + "_"
        lines.append(f"    {member}.validateConfiguration();")
    lines.append("  }")
    lines.append("private:")
    for _, config in collections.items():
        view = config["view_name"]
        member = view[0].lower() + view[1:] + "_"
        lines.append(f"  {view}ViewCollection {member};")
    lines.extend(["};", "", "} // namespace HadronInput", "", "#endif", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--schema", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = json.loads(args.schema.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generate(payload))


if __name__ == "__main__":
    main()
