# Manifest schema documentation

Version 1 manifests live in `verification/manifest/` and are validated by
`verification/scripts/validate_contracts.py`.

## `api.yaml` (`kind: public-api-manifest`)

Required top-level keys: `schema_version` (1), `kind`, `phase`, `owner`,
`status_vocabulary`, `configuration_macros`, `headers`, `public_macros`, `symbols`.

- `status_vocabulary`: `tested`, `precondition_only`, `excluded_unsupported`,
  `known_gap`.
- Every header entry has `path`, `status`, `owner`, and `evidence`; `path` must exist.
- Every macro entry has unique `name`, `header`, `lines`, `status`, `owner`, and
  `evidence`.
- Every symbol entry has unique `symbol`, `kind`, non-empty `headers`,
  `primary_line`, `declaration_count`, `declarations`, `status`, `owner`, and
  `evidence`. `headers` must reference listed public headers.
- `excluded_unsupported` entries require `owner` and `reason`.
- `known_gap` entries require `owner`, `issue` (URL or issue reference), and
  `expiry` (`YYYY-MM-DD`); expired entries fail validation and active gaps block release.

## `contracts.yaml` (`kind: behavioral-contracts-manifest`)

Required top-level keys: `schema_version` (1), `kind`, `phase`, `owner`,
`status_vocabulary`, `sweep_mode_vocabulary`, `supported_modes_vocabulary`,
`gate_tier_vocabulary`, `known_gap_policy`, `contracts`. Optional
`infrastructure_tests` lists explicit `Suite.Test` exemptions from the
contract-ID linkage requirement.

Each contract requires:

- unique `id`
- `owner`
- non-empty `symbols` referencing entries in `api.yaml` (or config/public macros)
- non-empty `validation_semantics`
- non-empty `supported_modes`, all from `supported_modes_vocabulary`
- `sweep_mode` in `sweep_mode_vocabulary` (`exhaustive`, `boundary`, `seeded_property`)
- `required_gate` in `gate_tier_vocabulary` (`fast`, `full`, `nightly`, `release`)
- non-empty `test_mapping_expectation`
- non-empty `legacy_tests` referencing case IDs in `migration-status.yaml`
  (until Phase 4 retirement replaces them with migrated GoogleTest mappings)
- `status` and optional `known_gap` with owner, issue, and unexpired expiry date

## Cross-file invariants

- `verification/baseline/api-inventory.yaml` headers, public macros, and symbols
  must all be covered by `api.yaml`.
- Every target contract ID in `migration-status.yaml` must exist in `contracts.yaml`.
- `check_api_inventory.py` performs a conservative Clang AST scan of
  `include/keisan/*.hpp` and fails if a new public header, namespace-scope
  symbol, or `KEISAN_*` macro is absent from `api.yaml`, or if a symbol's
  scanned header is not covered by its `headers` list.

## Contract-ID linkage

GoogleTest targets built with `keisan_add_gtest` write JSON reports to
`${CMAKE_BINARY_DIR}/gtest-json/<target>.json`. `KEISAN_CONTRACT("id")` records
a `contract_ids` property; pass multiple comma-separated IDs in one call when a
test covers several contracts.

`check_contract_linkage.py --gate <tier> <json>...` enforces:

- every referenced ID exists in `contracts.yaml`;
- every test carries at least one contract ID unless it is listed in
  `infrastructure_tests`;
- every contract whose `required_gate` is at or below the selected tier has an
  executed (passed) GoogleTest, except contracts still covered by a `pending`
  legacy case. The `release` gate never accepts legacy coverage and therefore
  requires the migration to be complete.
