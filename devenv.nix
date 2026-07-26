{ lib, pkgs, ... }:

let
  project = import ./nix/project.nix;
in
{
  # Secrets stay in direnv's process environment; do not enable devenv.dotenv,
  # which copies the .env file into the Nix store.
  dotenv.disableHint = true;
  languages.rust.enable = true;

  packages = [
    pkgs.maturin
    pkgs.mesa
    pkgs.vulkan-loader
    pkgs.vulkan-tools
  ];

  env.LD_LIBRARY_PATH = lib.mkForce (
    lib.makeLibraryPath [ pkgs.vulkan-loader pkgs.mesa ]
    + ":/run/opengl-driver/lib"
  );

  scripts.ppml-software-gpu = {
    description = "Run ppml-estimator with Mesa's software Vulkan adapter";
    exec = ''
      export LIBGL_ALWAYS_SOFTWARE=1
      export WGPU_BACKEND=''${WGPU_BACKEND:-vulkan}
      if [ -f "${pkgs.mesa}/share/vulkan/icd.d/lvp_icd.x86_64.json" ]; then
        export VK_DRIVER_FILES="${pkgs.mesa}/share/vulkan/icd.d/lvp_icd.x86_64.json"
        export VK_ICD_FILENAMES="${pkgs.mesa}/share/vulkan/icd.d/lvp_icd.x86_64.json"
      fi
      exec "$@"
    '';
  };

  imports = [
    ./nix/modules/base.nix
  ]
  ++ lib.optionals project.python [ ./nix/modules/python-uv.nix ]
  ++ lib.optionals project.lean [ ./nix/modules/lean4.nix ]
  ++ lib.optionals project.gpu [ ./nix/modules/gpu-runtime.nix ]
  ++ lib.optionals project.cudaDev [ ./nix/modules/cuda-dev.nix ]
  ++ lib.optionals (project.r == "renv") [ ./nix/modules/r-positron-renv.nix ]
  ++ lib.optionals (project.r == "nix") [ ./nix/modules/r-positron-nix.nix ];
}
