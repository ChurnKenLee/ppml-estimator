{ pkgs, ... }:

{
  # Devenv owns Elan; lean-toolchain owns the Lean/Lake version; Lake owns
  # project dependencies and builds.
  languages.lean4 = {
    enable = true;
    package = pkgs.elan;
  };
}
