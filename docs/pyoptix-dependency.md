# Maintaining the PyOptiX dependency

`pyproject.toml` pins `pyoptix==9.1.5`, which wraps OptiX SDK 9.1.0 and
publishes stable ABI (`cp312-abi3`) manylinux_2_28 and Windows wheels built with
nanobind. PyOptiX owns the standard native types, contexts, geometry, pipelines,
launches, and denoisers. The warp-optix extension supplies supplemental
bindings. Like PyOptiX, it is a nanobind `STABLE_ABI NB_STATIC` module built for
the stable ABI of Python 3.12, so one wheel per platform serves Python 3.12 and
every newer version.

CMake downloads the OptiX headers as an archive of the immutable
`NVIDIA/optix-dev` commit behind the `v9.1.0` tag and verifies its SHA512. It then
checks the actual `OPTIX_VERSION` in `optix.h` and a digest of every header file
before compiling, including when a local copy is supplied through
`FETCHCONTENT_SOURCE_DIR_OPTIX_HEADERS`, which must therefore be unmodified. A
pin change to a new SDK must update the SDK version, commit, archive hash, and
header digest in `CMakeLists.txt` together; CMake rejects a pin whose
major.minor differs from the pinned headers. A compiler assertion
also protects the OptiX 9.1.0 wrapper bridge against unexpected include paths or a
pin change without updating the bridge. At import, the versions compiled into
PyOptiX (`optix.version()`) and our extension (`_ext.optix_version()`) must both
be 9.1.0. Mismatches raise `ImportError` before upstream objects are used.
An isolated build does not inspect the user's installed PyOptiX binary; the
import check catches dependency binaries built with different headers.

`src/extension.cpp` registers only additional cooperative-vector types
and operations. `_src/backend.py` composes these with the dependency without
replacing anything in the `optix` module. Upstream 9.1.5 gaps are handled locally:
`native.moduleCreate`/`native.builtinISModuleGet` forward the module compile
metadata that upstream `ModuleCompileOptions.sync()` drops, the pipeline sets
`ProgramGroupDesc.callablesModuleCC` after construction, the OptiX denoiser
uses private extension helpers for the unbound temporal denoiser fields, and
cooperative-vector operations are module functions that take the context.

PyOptiX's enums declare only part of each OptiX 9.1 enumeration, and nanobind,
unlike pybind11, refuses to convert a value its enum does not declare. At import,
`_ext.add_missing_enum_values` therefore declares the values warp-optix passes to
PyOptiX (the Catmull-Rom, Bézier, flat quadratic, ROCAPS and sphere primitive
types, the primitive type flags of the non-ROCAPS ones,
`GEOMETRY_FLAG_DISABLE_TRIANGLE_FACE_CULLING`, the
`FLOAT2` and internal-guide-layer pixel formats, and the temporal and upscaling
denoiser models) as members of PyOptiX's own enum types. This is the only
change importing warp-optix makes to the `optix` module. Members use their full C
names, such as `OPTIX_PIXEL_FORMAT_FLOAT2`, because PyOptiX 9.1.5 already declares
`DENOISER_MODEL_KIND_TEMPORAL` and `DENOISER_MODEL_KIND_TEMPORAL_AOV` with the
value of the AOV model. Values PyOptiX already declares are skipped, so a future
PyOptiX that declares them makes the step a no-op.

The dependency does not expose native handles or a C interface.
`src/pyoptix_compat.h` mirrors the layout of five upstream wrapper types for
cross-module nanobind casts. These are private ABI, not a general plugin
interface. nanobind shares registered types only between modules built with
compatible nanobind versions, so the `nanobind` build requirement is pinned and
must stay compatible with the nanobind that built the pinned PyOptiX wheels. The
package checks the dependency version and the extension checks registered type
identities and sizes and a field layout before accessing objects; an
incompatible nanobind or C++ ABI fails with an import error. A public
borrowed-handle/capsule API upstream would allow the private wrapper bridge to be
removed, and complete enums upstream would allow the enum step to be removed.

When updating PyOptiX:

1. Compare the mirrored wrapper definitions with the released dependency and
   align the pinned version, OptiX headers, and the nanobind build requirement.
2. Remove supplemental operations, enum values, or repairs that upstream now provides.
3. Run `python -m pytest warp_optix/tests`, build the wheel, and test
   clean wheel and editable installs.
4. Verify both import orders, upstream type identity, module metadata,
   continuation callables, temporal denoising, cooperative-vector conversion,
   and an OptiX-denoised frame on a supported GPU.
5. Inspect wheels: `warp_optix/_ext` and `warp_optix/_dlss` are expected; `warp_optix/_bindings`,
   `optix/_optix`, and a top-level replacement `optix` package are not.

Runnable samples live in `examples/`; dependency and supplemental-binding regressions live
in `warp_optix/tests`. Licenses for extracted binding code are retained.
OptiX SDK 9.1.0 headers are fetched for compilation and installed unmodified
under `warp_optix/include`, together with the upstream SDK license, in every
wheel. Runtime lookup uses the package directory or, for editable
installs, the native extension's directory. No separate SDK install is required.
Redistribution of these unmodified headers in the public warp-optix pip package
has been approved. The SDK terms remain separate from the Apache-2.0 and
BSD-3-Clause source licenses.
