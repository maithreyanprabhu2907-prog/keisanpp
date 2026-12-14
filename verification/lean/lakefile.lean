import Lake
open Lake DSL

package keisanProofs where
  leanOptions := #[
    ⟨`pp.unicode.fun, true⟩
  ]

@[default_target]
lean_lib KeisanProofs where
  roots := #[`KeisanProofs]
