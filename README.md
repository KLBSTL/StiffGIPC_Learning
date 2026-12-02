# StiffGIPC

Build the CUDA solver with CMake, a C++17 compiler, CUDA, Eigen3, GLEW,
GLUT, OpenGL and nlohmann_json. On Windows, use Visual Studio 2022 with
CUDA integration. Point CMake at a StiffGIPC asset directory containing
`scene/parameterSetting.txt`, `scene/abd_system_config.json`, the
selected scene definition and its meshes.

```sh
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86 -DGIPC_ASSET_ROOT=/path/to/Assets
cmake --build build --config Release --target gipc
```

For a bounded run, set `GIPC_SCENE` to a scene ID, `GIPC_STEPS` to the
step count, `GIPC_OUTPUT_PATH` to a writable directory and
`GIPC_CONTACT_BACKEND=ipc`, then launch `gipc`. For benchmarking, use the
same mesh, scene settings and GPU for both arms.

| Control | Configuration |
| --- | --- |
| Outer stopping | `GIPC_IPC_TERMINATION=movement_only` for MOV, `legacy` for native cumulative TOI, `gated` for the residual gate. The movement exit remains available with the latter two rules. |
| Linear execution | `GIPC_PCG_EXECUTION=host` or `conditional_graph`. Use `GIPC_PCG_GRAPH_CHUNK=1` for the single-iteration graph. |
| Movement-veto ablation | With gated stopping, set `GIPC_AD_REQUIRE_RESIDUAL=1` to require a valid audited relative residual before a movement exit. |
| Fixed PCG | `GIPC_PCG_TOL=0.0001` for native precision, or `0.001` for the fixed intermediate tolerance. |
| FirstNative | `GIPC_FRAME_TAIL=first_native` with `GIPC_PCG_TOL=0.01`. The first direction uses 0.0001. Later directions use `GIPC_SCHEDULE_RHO_CAP` (default 0.01). |
| EW | Set `GIPC_EW2_NATIVE=1` and `GIPC_PCG_TOL=0.0001`. The squared forcing term sets the PCG tolerance. The cap has the same units as the PCG tolerance. |
| First-direction control | Set `GIPC_PCG_TOL=0.0001`, `GIPC_SEGMENT_FRAME=0` and `GIPC_SEGMENT_TOL=0.01` (FirstLoose) or `0.001` (FirstMid). A positive frame number limits the change to that frame. |

Use one PCG schedule per process with native outer stopping. Unset its
environment variables when switching arms. The mesh-processing libraries
and project license are included in the source tree.
