from triton.backends.compiler import BaseBackend, GPUTarget, CPUFallbackException
from triton._C.libtriton import ir, passes, llvm, triton_shared
from dataclasses import dataclass
from typing import Any, Dict, Tuple, Optional
from types import ModuleType
import hashlib
import tempfile
import os
import re
import shutil
import subprocess
import functools
import textwrap
import time
import warnings
from pathlib import Path
from mlir.ir import *
from mlir.dialects import transform
from mlir.dialects import pdl
from mlir.dialects.transform import pdl as transform_pdl
from mlir.dialects.transform import structured, loop, vector, bufferization, tensor

ENABLE_FALLBACK = False


def _acl_opt_enabled() -> bool:
    """Return whether the ACL optimization bundle is enabled."""
    return os.environ.get("TRITON_SHARED_ENABLE_ACL_OPT", "1") != "0"


def _enable_linalg_tiling_pipeline() -> bool:
    """Return whether the experimental linalg tiling pipeline is enabled."""
    return os.getenv("TRITON_SHARED_ENABLE_LINALG_TILING_PIPELINE", "0") == "1"

def _armpl_is_available() -> bool:
    """Return True if ArmPL is available on this system."""
    try:
        import ctypes
        candidates = ["libarmpl_lp64.so", "libarmpl.so", "libarmpl_lp64_mp.so"]
        # Look in triton/_C/ where libarmpl_lp64.so is shipped at build time
        # (see copy_armpl_to_extdir in setup.py).
        try:
            import triton
            import importlib.resources
            triton_c_dir = str(importlib.resources.files(triton).joinpath("_C"))
            candidates = [os.path.join(triton_c_dir, n) for n in candidates] + candidates
        except Exception:
            pass
        for name in candidates:
            try:
                ctypes.CDLL(name)
                return True
            except OSError:
                continue
    except Exception:
        pass
    return False

@functools.lru_cache(maxsize=None)
def _kunpeng_llm_is_available() -> bool:
    """Return True if kernels may be lowered to libkunpeng_llm.so calls.

    Like libarmpl_lp64.so, the library is built into triton/_C (from
    third_party/kunpeng/llm).  Its SME kernels need 512-bit streaming vectors,
    i.e. the default SME vector length new threads get must be 64 bytes.
    """
    try:
        import triton
        import importlib.resources
        lib = os.path.join(str(importlib.resources.files(triton).joinpath("_C")),
                           "libkunpeng_llm.so")
        if not os.path.exists(lib):
            return False
        with open("/proc/sys/abi/sme_default_vector_length") as f:
            return int(f.read().strip()) == 64
    except Exception:
        return False


def _get_triton_shared_opt_path() -> str:
    path = os.getenv("TRITON_SHARED_OPT_PATH", "")
    if path == "":
        raise Exception("TRITON_SHARED_OPT_PATH is not set.")
    return path


def _get_llvm_bin_path(bin_name: str) -> str:
    path = os.getenv("LLVM_BINARY_DIR", "")
    if path == "":
        raise Exception("LLVM_BINARY_DIR is not set.")
    return os.path.join(path, bin_name)


def _dump_ir_if_needed(path, files):
    if not path:
        return
    for f in files:
        shutil.copy(f, os.path.join(path, os.path.basename(f)))


def _sanitize_dump_component(value: str) -> str:
    safe = re.sub(r"[^0-9A-Za-z_.-]+", "_", value or "")
    return safe.strip("._")[:80] or "unknown"


def _extract_kernel_tag_from_ir(ir_text: str) -> str:
    # Prefer transform sequence symbol if present, fall back to function symbol.
    m = re.search(r'sym_name\s*=\s*"([^"]+)"', ir_text)
    if m:
        return _sanitize_dump_component(m.group(1))
    m = re.search(r'@([A-Za-z_.$][A-Za-z0-9_.$]*kernel[A-Za-z0-9_.$]*)\s*\(', ir_text)
    if m:
        return _sanitize_dump_component(m.group(1))
    return "unknown"

# Create a unique directory for dumping IR, to prevent overwrite.
def _new_debug_dump_dir(ir_text: str) -> str:
    _debug_dump_dir = os.getenv("TRITON_SHARED_DUMP_PATH", "")
    if not _debug_dump_dir:
        return ""

    kernel_tag = _extract_kernel_tag_from_ir(ir_text)
    out_dir = os.path.join(_debug_dump_dir, kernel_tag)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


# Per-buffer ceiling, in bytes, for turning a bufferization scratch allocation
# into a stack slot.  A tile of BLOCK_SIZE=4096 f32 is 16 KiB, so 16 KiB covers
# the 1-D tiles kernels normally work on while leaving the large 2-D tiles
# (128x128 f32 = 64 KiB and up) on the heap, where a deep kernel cannot blow an
# OpenMP worker's stack.  Tunable for kernels that want to trade one for the
# other.
_STACK_PROMOTE_LIMIT = int(
    os.environ.get("TRITON_SHARED_STACK_PROMOTE_LIMIT", str(16 * 1024))
)

_OUTER_REDUCTION_WIDTH_THRESHOLD = 256
_OUTER_REDUCTION_TILE_SIZE = 64


def _outer_reduction_tiling_enabled(src: str, options) -> bool:
    """Keep tiling enabled unless a public kernel name is explicitly excluded."""
    excluded = options.disable_outer_reduction_tiling_kernels
    if not excluded:
        return True
    kernel_names = re.findall(
        r'^\s*func\.func\s+(?:public\s+)?@([\w.$-]+)\s*\(',
        src,
        re.MULTILINE,
    )
    return not any(name in excluded for name in kernel_names)


def _add_outer_reduction_tiling_schedule(enable_tiling=True):
    """Add a schedule that tiles statically large dimension-zero reductions."""
    any_op = transform.AnyOpType.get()
    i64_type = IntegerType.get_signless(64)
    param_i64_type = transform.ParamType.get(i64_type)

    matcher_name = "large_outer_reduction_matcher"
    matcher = transform.NamedSequenceOp(
        matcher_name,
        [any_op],
        [any_op],
        arg_attrs=[{"transform.readonly": UnitAttr.get()}],
    )
    with InsertionPoint(matcher.body):
        candidate = matcher.body.arguments[0]
        match_op = Operation.create(
            "transform.match.structured",
            results=[any_op],
            operands=[candidate],
            attributes={
                "failure_propagation_mode": IntegerAttr.get(
                    IntegerType.get_signless(32),
                    int(transform.FailurePropagationMode.Propagate),
                ),
            },
            regions=1,
        )
        body = match_op.regions[0].blocks.append(any_op)
        struct = body.arguments[0]
        with InsertionPoint(body):
            transform.match_operation_name(struct, ["linalg.reduce"])
            # Partial reduction tiling requires each result to have a single
            # recognized combiner. Exclude tuple reductions such as argmax and
            # Welford before applying the transform.
            one = transform.ParamConstantOp(
                param_i64_type,
                IntegerAttr.get(i64_type, 1),
            ).param
            num_inputs = Operation.create(
                "transform.match.structured.num_inputs",
                results=[param_i64_type],
                operands=[struct],
            ).results[0]
            transform.MatchParamCmpIOp(
                num_inputs,
                one,
                transform.MatchCmpIPredicate.eq,
            )
            num_inits = Operation.create(
                "transform.match.structured.num_inits",
                results=[param_i64_type],
                operands=[struct],
            ).results[0]
            transform.MatchParamCmpIOp(
                num_inits,
                one,
                transform.MatchCmpIPredicate.eq,
            )
            Operation.create(
                "transform.match.structured.body",
                operands=[struct],
                attributes={
                    "reduction_position": IntegerAttr.get(i64_type, 0),
                },
            )
            reduction_width = Operation.create(
                "transform.match.structured.dim",
                results=[param_i64_type],
                operands=[struct],
                attributes={"raw_dim_list": DenseI64ArrayAttr.get([0])},
            ).results[0]
            threshold = transform.ParamConstantOp(
                param_i64_type,
                IntegerAttr.get(i64_type, _OUTER_REDUCTION_WIDTH_THRESHOLD),
            ).param
            transform.MatchParamCmpIOp(
                reduction_width,
                threshold,
                transform.MatchCmpIPredicate.gt,
            )
            Operation.create(
                "transform.match.structured.yield",
                operands=[struct],
            )
        transform.YieldOp([match_op.results[0]])

    schedule = transform.NamedSequenceOp(
        "reduction_tiling_schedule",
        [any_op],
        [any_op],
        arg_attrs=[{"transform.readonly": UnitAttr.get()}],
    )
    with InsertionPoint(schedule.body):
        if enable_tiling:
            reductions = transform.CollectMatchingOp(
                [any_op],
                schedule.bodyTarget,
                FlatSymbolRefAttr.get(matcher_name),
            )
            structured.TileReductionUsingForOp(
                [any_op],
                any_op,
                any_op,
                any_op,
                reductions.results[0],
                tile_sizes=[_OUTER_REDUCTION_TILE_SIZE],
            )
        transform.YieldOp([schedule.bodyTarget])


def _promote_buffers_to_stack(funcs):
    """memref.alloc -> memref.alloca for the small per-tile scratch buffers.

    Bufferization hands every masked tt.load a private tile buffer and every
    unfused linalg op its own destination.  As memref.alloc each of those is a
    malloc/free pair *inside the kernel body*, so a grid of M programs pays M
    times that, and LLVM has to treat the buffer as escaping memory: it cannot
    forward a store to a later load, and it cannot sink a reduction's store out
    of the loop.  As memref.alloca they are ordinary stack slots that SROA and
    the vectorizer can see through.

    buffer-loop-hoisting runs first so an allocation inside an scf.for is moved
    out of the loop where that is legal; promoting a per-iteration allocation
    would otherwise grow the frame on every trip.  Returns the new handle.
    """
    any_op = transform.AnyOpType.get()
    hoisted = transform.ApplyRegisteredPassOp(any_op, funcs, "buffer-hoisting")
    hoisted = transform.ApplyRegisteredPassOp(
        any_op, hoisted.result, "buffer-loop-hoisting"
    )
    promoted = transform.ApplyRegisteredPassOp(
        any_op,
        hoisted.result,
        "promote-buffers-to-stack",
        options=f"max-alloc-size-in-bytes={_STACK_PROMOTE_LIMIT}",
    )
    return promoted.result


_FAST_MATH_ATTRS = (
    '"unsafe-fp-math"="true" "no-nans-fp-math"="true" '
    '"no-infs-fp-math"="true" "no-signed-zeros-fp-math"="true" '
    '"approx-func-fp-math"="true"'
)

_KERNEL_ATTR_GROUP_RE = re.compile(r"^define\s+.*?@[\w.$]+\s*\(.*\)\s*#(\d+)\s*\{",
                                   re.MULTILINE)


def _add_fast_math_attrs(llir: str) -> str:
    groups = set(_KERNEL_ATTR_GROUP_RE.findall(llir))
    #FIXME: handle the case where a function define does not have an attribute
    if not groups:
        return llir

    def patch(m):
        if m.group(1) not in groups or "unsafe-fp-math" in m.group(2):
            return m.group(0)
        return f"attributes #{m.group(1)} = {{ {_FAST_MATH_ATTRS} {m.group(2)}"

    return re.sub(r"^attributes #(\d+) = \{ (.*)$", patch, llir,
                  flags=re.MULTILINE)


def timer(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if os.getenv("TRITON_PRINT_COMPILE_TIME", "0") == "1":
            start_time = time.perf_counter()
            result = func(*args, **kwargs)
            end_time = time.perf_counter()
            duration = end_time - start_time
            print(f"{func.__name__}: {duration:.3f} seconds.")
        else:
            result = func(*args, **kwargs)
        return result
    return wrapper


@dataclass(frozen=True)
class CPUOptions:
    debug: bool = False
    arch: str = None
    num_warps: int = 0
    num_threads: int = 0
    num_ctas: int = 0
    num_stages: int = 1
    num_buffers_warp_spec: int = 0
    num_consumer_groups: int = 0
    reg_dec_producer: int = 0
    reg_inc_consumer: int = 0
    enable_warp_specialization: bool = False
    extern_libs = None
    cluster_dims: tuple = (1, 1, 1)
    shared: bool = False
    # Disable FP8 here since this is a sample CPU backend.
    # Target specific backends can eanble it with supported types.
    allowed_dot_input_precisions: Tuple[str] = ("ieee", "tf32", "tf32x3")
    supported_fp8_dtypes: Tuple[str] = ("fp8e5", "fp8e5b16", "fp8e4nv")
    deprecated_fp8_dtypes: Tuple[str] = ()
    allow_fp8e4nv: bool = True
    allow_fp8e4b15: bool = True
    enable_fp_fusion: bool = True
    max_num_imprecise_acc_default: int = 0
    enable_fast_math: bool = False
    disable_machine_scheduler: bool = False
    # Environment-selected kernels; part of the compilation cache identity.
    disable_outer_reduction_tiling_kernels: Tuple[str, ...] = ()
    # Keep tl.dot on the linalg (SME/SVE) matmul lowering instead of turning
    # it into ArmPL BLAS calls.
    disable_armpl: bool = False
    # Keep recognised kernels (flash-attention forward, flash-MLA decode) as
    # Triton code instead of replacing them by libkunpeng_llm.so calls.
    disable_kunpeng_llm: bool = False
    sme_matmul_k_tile : int = 32
    enable_sme_streaming_autovec: bool = False
    enable_opt_o3: bool = False
    # Opt-in SVE FEXPA exp2 lowering (triton-shared ExpandExp2Fexpa).  Only
    # useful for kernels that use tl.exp2 and cannot call libm; set it as a
    # launch kwarg on such kernels.
    enable_fexpa_exp2: bool = False
    # Opt-in unroll schedule at the legalize->loops boundary: pass
    # unroll_size=N as a launch kwarg and the kernel's loops get
    # LoopUnrollOp(factor=N) inside pipeline_schedule().  Kernels that do
    # not pass it keep the None default -- the schedule is simply not
    # emitted and their object bytes are unchanged.  (Guarded software
    # pipelining via the loop-pipeline-guard pass is held back from this
    # change for now.)
    unroll_size: Optional[int] = None
    sanitize_overflow: bool = True
    vec_lib: Optional[str] = 'libsleef'

    def __post_init__(self):
        pass

    def hash(self):
        key = '_'.join([f'{name}-{val}' for name, val in self.__dict__.items()])
        return hashlib.md5(key.encode("utf-8")).hexdigest()


class CPUBackend(BaseBackend):
    binary_ext = 'obj'

    # Class-level caches so expensive LLVM introspection and subprocess SVE
    # detection only run once per process, not on every kernel invocation.
    _cpu_features_cache = None
    _cpu_arch_cache = None
    _sve_vscale_cache = None
    _sve_vscale_detected = False

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == 'cpu'

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)
        # Cache get_cpu_features() - it calls into LLVM and costs ~150µs on aarch64.
        if CPUBackend._cpu_features_cache is None:
            CPUBackend._cpu_arch_cache = llvm.get_cpu_tripple().split("-")[0]
            CPUBackend._cpu_features_cache = set(llvm.get_cpu_features())
        self.cpu_features = CPUBackend._cpu_features_cache
        self.cpu_arch = CPUBackend._cpu_arch_cache
        # Only detect vscale on aarch64 with SVE; None means SVE unused
        # Use class-level cache to avoid re-running the subprocess on every call.
        if self.cpu_arch == "aarch64" and "sve" in self.cpu_features:
            # _detect_sve_vscale() is an expensive call that runs a subprocess and costs 39 ms,
            # so we only want to do it once and cache the result.
            # We also want to be able to force SVE on or off for testing purposes, even if the hardware does or doesn't support it.
            if not CPUBackend._sve_vscale_detected:
                CPUBackend._sve_vscale_cache = self._detect_sve_vscale()
                CPUBackend._sve_vscale_detected = True
            self.sve_vscale = CPUBackend._sve_vscale_cache
        else:
            self.sve_vscale = None

    def _detect_sve_vscale(self):
        """Detect the SVE vector scale factor from hardware.

        vscale = SVE_vector_length_in_bytes / 16.
        Returns 1 for 128-bit SVE, 2 for 256-bit, etc.

        Must only be called on aarch64 with SVE support.
        Raises RuntimeError if detection fails — a silent fallback
        would hide configuration errors that crash at runtime."""
        try:
            import ctypes
            import tempfile
            import subprocess
            # Use a small C program to read RDVL
            with tempfile.TemporaryDirectory() as tmpdir:
                src = os.path.join(tmpdir, "rdvl.c")
                exe = os.path.join(tmpdir, "rdvl")
                Path(src).write_text(
                    '#include <stdio.h>\n#include <stdint.h>\n'
                    'int main(){uint64_t v;asm volatile("rdvl %0, #1":"=r"(v));'
                    'printf("%lu",v/16);return 0;}\n'
                )
                subprocess.check_call(["gcc", "-march=armv8-a+sve", src, "-o", exe],
                                       stderr=subprocess.DEVNULL)
                result = subprocess.check_output([exe]).decode().strip()
                vscale = int(result)
                return max(vscale, 1)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to detect SVE vscale via rdvl: {exc}"
            ) from exc

    def parse_options(self, opts) -> Any:
        args = {'arch': self.target.arch}
        args.update({k: opts[k] for k in CPUOptions.__dataclass_fields__.keys() if k in opts})
        # Read once per compilation and include the normalized selection in
        # CPUOptions.hash(). Set this before starting the process: JIT runtime
        # caches may otherwise retain an already-loaded kernel.
        args['disable_outer_reduction_tiling_kernels'] = tuple(sorted({
            name.strip()
            for name in os.environ.get(
                "TRITON_SHARED_DISABLE_OUTER_REDUCTION_TILING_KERNELS", ""
            ).split(",")
            if name.strip()
        }))
        # CI can trade machine scheduling quality for shorter compile time. Keep
        # the choice in CPUOptions so scheduled and unscheduled objects never
        # share a compilation-cache entry.
        args['disable_machine_scheduler'] = (
            os.environ.get("TRITON_SHARED_DISABLE_MACHINE_SCHEDULER", "0") == "1"
        )
        args['enable_fast_math'] = (
            os.environ.get("TRITON_SHARED_ENABLE_FASTMATH", "0") == "1"
        )
        args['disable_armpl'] = (
            os.environ.get("TRITON_SHARED_DISABLE_ARMPL", "0") == "1"
        )
        # Availability is part of the option (and so of the cache key): a
        # cached kernel must not call into a library this machine cannot run.
        args['disable_kunpeng_llm'] = (
            os.environ.get("TRITON_SHARED_DISABLE_KUNPENG_LLM", "0") == "1"
            or not _kunpeng_llm_is_available()
        )
        args['sme_matmul_k_tile'] = int(
            os.environ.get("TRITON_SHARED_SME_MATMUL_K_TILE", "32")
        )
        args['enable_sme_streaming_autovec'] = (
            os.environ.get("TRITON_SHARED_ENABLE_SME_STREAMING_AUTOVEC", "0") == "1"
        )
        args['enable_opt_o3'] = (
            os.environ.get("TRITON_SHARED_ENABLE_OPT_O3", "0") == "1"
        )
        options = CPUOptions(**args)
        # Fail with a clear message instead of a late "Parse MLIR file
        # failed" from the transform-IR validity constraint (factor must
        # be a positive integer; factor=1 is a documented no-op).
        if options.unroll_size is not None and options.unroll_size < 1:
            raise ValueError(
                f"unroll_size must be a positive integer (1 leaves loop "
                f"bodies unchanged), got {options.unroll_size}"
            )
        return options

    def get_codegen_implementation(self):
        codegen_fns = {"min_dot_size": lambda lhsType, rhsType: (1, 1, 1)}
        return codegen_fns

    def pack_metadata(self, metadata):
        # Note: We actually don't need any of these except for the name which is
        # used in the launch function in driver.py. Putting these in so we're
        # consistent with other backends
        return (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
            metadata.cluster_dims[0],
            metadata.cluster_dims[1],
            metadata.cluster_dims[2],
            metadata.name,
            metadata.num_threads,  # index 7: read by the CPU launcher C extension
        )

    # Our compilation pipeline isn't in python like nvidia or amd, no need to load
    # dialects. See `triton_shared.cc`
    def load_dialects(self, ctx):
        return

    @staticmethod
    @timer
    def make_ttir(mod, metadata, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.common.add_inliner(pm)
        passes.ttir.add_combine(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_rewrite_tensor_pointer(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        passes.common.add_licm(pm)
        passes.common.add_symbol_dce(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        passes.common.add_canonicalizer(pm)
        pm.run(mod)
        return mod

    @timer
    def _ttir_to_ttsharedir(self, mod, options):
        # Get Triton-MLIR as string
        ttir_code = str(mod)
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = os.path.join(tmpdir, "tt.mlir")
            dst_path = os.path.join(tmpdir, "ttshared.mlir")
            Path(src_path).write_text(ttir_code)
            kernel_debug_dir = _new_debug_dump_dir(ttir_code)
            _dump_ir_if_needed(kernel_debug_dir, [src_path])
            triton_shared_opt_path = _get_triton_shared_opt_path()
            try:
                to_linalg_opts = []
                if not options.disable_armpl and _armpl_is_available():
                    to_linalg_opts.append("enable-armpl=true")
                if not options.disable_kunpeng_llm:
                    to_linalg_opts.append("enable-kunpeng-llm=true")
                to_linalg = "--triton-to-linalg-experimental"
                if to_linalg_opts:
                    to_linalg += "=" + " ".join(to_linalg_opts)
                cmd = [triton_shared_opt_path, src_path, "--triton-annotate-nontemporal-args",
                       to_linalg]
                # If mlir dump is enabled, pass option --mlir-print-ir-after-all to triton-shared
                if os.environ.get("MLIR_ENABLE_DUMP", "0") == "1":
                    cmd.append("--mlir-print-ir-after-all")
                cmd.extend(["-o", dst_path])
                subprocess.check_call(cmd)
                _dump_ir_if_needed(kernel_debug_dir, [dst_path])
                return Path(dst_path).read_text()
            except subprocess.CalledProcessError as e:
                if ENABLE_FALLBACK:
                    print("TritonShared-MLIR optimization failed, falling back to CPU backend")
                    os.environ["TRITON_USE_SHARED_BACKEND"] = "0"
                    raise CPUFallbackException
                raise

            return Path(dst_path).read_text()



    def _sve_transform(self, src: str, options) -> str:
        acl_opt_enabled = _acl_opt_enabled()
        enable_linalg_tiling_pipeline = _enable_linalg_tiling_pipeline()
        # Keep scan transfers intact until the dedicated vector post-pipeline.
        preserve_cumsum_vector_transfers = (
            _acl_opt_enabled()
            and "triton_shared.cumsum_vector_scan" in src
        )

        def linalg_opts():
            """Apply linalg-level optimizations before tiling."""
            any_op = transform.AnyOpType.get()
            seq = transform.NamedSequenceOp(
                "linalg_opts", [any_op], [],
                arg_attrs=[{"transform.readonly": UnitAttr.get()}],
            )
            with InsertionPoint(seq.body):
                funcs = structured.MatchOp.match_op_names(
                    transform.AnyOpType.get(),
                    seq.bodyTarget,
                    ["func.func"]
                )

                fusion_target = funcs.result
                if enable_linalg_tiling_pipeline:
                    # linalg-drop-unit-dims requires linalg.generics
                    generalized = transform.ApplyRegisteredPassOp(
                        transform.AnyOpType.get(),
                        funcs.result,
                        "linalg-generalize-named-ops",
                    )
                    with InsertionPoint(transform.ApplyPatternsOp(generalized).patterns):
                        structured.apply_patterns_linalg_fold_unit_extent_dims_via_slices()

                    cse = transform.ApplyRegisteredPassOp(
                        transform.AnyOpType.get(),
                        generalized.result,
                        "cse",
                    )

                    can = transform.ApplyRegisteredPassOp(
                        transform.AnyOpType.get(),
                        cse.result,
                        "canonicalize",
                    )
                    fusion_target = can.result

                # EW fusion needs to happen BEFORE `linalg_erase_unnecessary_inputs` to avoid correctness issues. e.g.
                # FlagGems/tests/test_reduction_ops.py::test_accuracy_cross_entropy_loss_indices[dtype0-True-mean-1--100-shape2]
                # TODO: Follow-up https://github.com/llvm/llvm-project/issues/154290
                fused = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    fusion_target,
                    "linalg-fuse-elementwise-ops",
                )

                # linalg_fold_add_into_dest requires specialised linalg.add but linalg-fuse-ew dont
                specialized = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    fused.result,
                    "linalg-specialize-generic-ops",
                )

                with InsertionPoint(transform.ApplyPatternsOp(specialized).patterns):
                    structured.apply_patterns_linalg_fold_add_into_dest()

                canonicalize_target = specialized.result
                if enable_linalg_tiling_pipeline:
                    linalgs = structured.MatchOp.__base__(
                        any_op,
                        seq.bodyTarget,
                        interface=structured.MatchInterfaceEnum.LinalgOp,
                    )
                    flattened = structured.FlattenElementwiseLinalgOp(any_op, linalgs.result)
                    # TODO: tile other 1D e.g. reductions
                    tiled = structured.TileUsingForOp(
                        flattened.result,
                        sizes=[64],
                    )
                    for_op_type = transform.OperationType.get("scf.for")
                    castedLoop = transform.CastOp(for_op_type, tiled.results[-1])
                    loop.LoopPeelOp(for_op_type, for_op_type, castedLoop).results


                    cse = transform.ApplyRegisteredPassOp(
                        transform.AnyOpType.get(),
                        specialized.result,
                        "cse",
                    )
                    canonicalize_target = cse.result

                transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    canonicalize_target,
                    "canonicalize",
                )
                transform.YieldOp()

        def main_type1(include, name):
            sequence = transform.NamedSequenceOp(
                "main_type1_" + name,
                [transform.AnyOpType.get()],
                [],
                arg_attrs = [{"transform.readonly": UnitAttr.get()}],
            )

            with InsertionPoint(sequence.body):
                ## get all funcs
                funcs = structured.MatchOp.match_op_names(
                    transform.AnyOpType.get(),
                    sequence.bodyTarget,
                    ["func.func"]
                )
                ## get parent op
                p = transform.get_parent_op(
                    transform.AnyOpType.get(),
                    funcs.result,
                    deduplicate=True,
                )
                ## include
                sme = transform.IncludeOp(
                    [transform.AnyOpType.get()],
                    include,
                    transform.FailurePropagationMode.Propagate,
                    [p],
                )

                ## cse
                cse = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    sme.result,
                    "cse",
                )

                with InsertionPoint(transform.ApplyPatternsOp(cse).patterns):
                    structured.apply_patterns_linalg_tiling_canonicalization()
                    loop.apply_patterns_scf_for_loop_canonicalization()

                ## match looplike
                looplike = structured.MatchOp.__base__(
                    transform.AnyOpType.get(),
                    cse.result,
                    interface=structured.MatchInterfaceEnum.LoopLikeInterface
                )
                ## apply licm
                transform.apply_licm(
                    looplike.result,
                )
                ## match func from cse
                funcs = structured.MatchOp.match_op_names(
                    transform.AnyOpType.get(),
                    cse.result,
                    ["func.func"]
                )
                ## hoist redudant vector transfers
                a = transform.structured.HoistRedundantVectorTransfersOp(
                    transform.AnyOpType.get(),
                    funcs.result,
                )

                b = transform.structured.HoistRedundantVectorCastsOp(
                    transform.AnyOpType.get(),
                    a.result,
                )

                ## hoist redundant vector broadcasts
                c = transform.structured.HoistRedundantVectorBroadcastsOp(
                    transform.AnyOpType.get(),
                    b.result,
                )
                ## canonicalize
                transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    c.result,
                    "canonicalize",
                )

                transform.YieldOp([])

        def main_type2(include, name):
            sequence = transform.NamedSequenceOp(
                "main_type2_" + name,
                [transform.AnyOpType.get()],
                [],
                arg_attrs = [{"transform.readonly": UnitAttr.get()}],
            )

            with InsertionPoint(sequence.body):
                ## get all funcs
                funcs = structured.MatchOp.match_op_names(
                    transform.AnyOpType.get(),
                    sequence.bodyTarget,
                    ["func.func"]
                )
                ## get parent op
                p = transform.get_parent_op(
                    transform.AnyOpType.get(),
                    funcs.result,
                    deduplicate=True,
                )
                ## cse
                cse = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    p,
                    "cse",
                )

                can = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    cse.result,
                    "canonicalize",
                )

                ## include
                sme = transform.IncludeOp(
                    [transform.AnyOpType.get()],
                    include,
                    transform.FailurePropagationMode.Propagate,
                    [can],
                )

                cse = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    sme.result,
                    "cse",
                )

                with InsertionPoint(transform.ApplyPatternsOp(cse).patterns):
                    structured.apply_patterns_linalg_tiling_canonicalization()
                    loop.apply_patterns_scf_for_loop_canonicalization()

                ## match looplike
                looplike = structured.MatchOp.__base__(
                    transform.AnyOpType.get(),
                    cse.result,
                    interface=structured.MatchInterfaceEnum.LoopLikeInterface
                )
                ## apply licm
                transform.apply_licm(
                    looplike.result,
                )
                ## match func from cse
                funcs = structured.MatchOp.match_op_names(
                    transform.AnyOpType.get(),
                    cse.result,
                    ["func.func"]
                )
                ## hoist redudant vector transfers
                a = transform.structured.HoistRedundantVectorTransfersOp(
                    transform.AnyOpType.get(),
                    funcs.result,
                )

                b = transform.structured.HoistRedundantVectorCastsOp(
                    transform.AnyOpType.get(),
                    a.result,
                )

                ## hoist redundant vector broadcasts
                c = transform.structured.HoistRedundantVectorBroadcastsOp(
                    transform.AnyOpType.get(),
                    b.result,
                )
                ## canonicalize
                transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    c.result,
                    "canonicalize",
                )

                transform.YieldOp([])



        def contraction_schedule():
            sequence = transform.NamedSequenceOp(
                "contraction_schedule",
                [transform.AnyOpType.get()],
                [transform.AnyOpType.get()],
                arg_attrs=[{"transform.readonly": UnitAttr.get()}],
            )

            with InsertionPoint(sequence.body):

                matmuls = structured.MatchOp.match_op_names(
                    sequence.bodyTarget,
                    ["linalg.matmul"]
                )

                tiled1 = structured.TileUsingForOp(
                    matmuls.result,
                    sizes=[2048, 256, 256],
                    interchange=Attribute.parse("[0, 2, 1]"),
                )

                _tile = 8 * self.sve_vscale
                tiled2 = structured.TileUsingForOp(
                    tiled1.results[0],
                    sizes=[_tile, _tile, 1],
                    interchange=Attribute.parse("[0, 1, 2]"),
                )

                padded_tuple = structured.PadOp(
                    tiled2.results[0],
                    copy_back_op="none",
                    pad_to_multiple_of=[1, 1, 1],
                    nofold_flags = Attribute.parse("[0, 1, 1, 0]"),
                    padding_dimensions=Attribute.parse("[0, 1, 2]"),
                    padding_values=[StringAttr.get("0x0"), StringAttr.get("0x0"), StringAttr.get("0x0"), StringAttr.get("0x0")],
                )

                fors = structured.MatchOp.match_op_names(
                    transform.AnyOpType.get(),
                    sequence.bodyTarget,
                    ["scf.for"]
                )

                transform.apply_licm(
                    fors.result,
                )

                funcs = structured.MatchOp.match_op_names(
                    transform.AnyOpType.get(),
                    sequence.bodyTarget,
                    ["func.func"]
                )

                #["func.func"] result has multiple elements for noinline cases.
                #["linalg.matmul"] MatchOp only accepts single element
                # (a module or a function). ForeachOp will iterate through
                # all functions.
                foreach = transform.ForeachOp(
                    [],
                    funcs,
                )
                foreachBody = foreach.body.blocks.append(transform.AnyOpType.get())
                f = foreachBody.arguments[0]
                with InsertionPoint(foreachBody):
                    alt = transform.AlternativesOp(
                        [],       # results_
                        2,        # number of alternatives
                        scope=f   # %funcs
                    )

                    block0 = alt.regions[0].blocks.append(transform.AnyOpType.get())
                    altf0 = block0.arguments[0]
                    with InsertionPoint(block0):
                        mm = structured.MatchOp.match_op_names(
                            altf0,
                            ["linalg.matmul"]
                        )
                        producer0 = transform.GetProducerOfOperand(transform.AnyOpType.get(), mm.results, 1)
                        producer1 = transform.GetProducerOfOperand(transform.AnyOpType.get(), mm.results, 2)
                        hoisted0 = structured.HoistPadOp(transform.AnyOpType.get(), producer0, 4, transpose=[1, 0])
                        hoisted1 = structured.HoistPadOp(transform.AnyOpType.get(), producer1, 3, transpose=[0, 1])
                        transform.YieldOp([])

                    block1 = alt.regions[1].blocks.append(transform.AnyOpType.get())
                    altf1 = block1.arguments[0]
                    with InsertionPoint(block1):
                        mm = structured.MatchOp.match_op_names(
                            altf1,
                            ["linalg.matmul"]
                        )
                        transform.YieldOp([])
                    transform.YieldOp([])
                transform.YieldOp([sequence.bodyTarget])

        def vectorize_schedule():
            sequence = transform.NamedSequenceOp(
                "vectorize_schedule",
                [transform.AnyOpType.get()],
                [transform.AnyOpType.get()],
                arg_attrs = [{"transform.consumed": UnitAttr.get()}],
            )
            with InsertionPoint(sequence.body):
                vec = structured.VectorizeChildrenAndApplyPatternsOp(sequence.bodyTarget, vectorize_padding=True, vectorize_nd_extract=True)
                transform.YieldOp([vec])

        def bufferize_schedule():
            sequence = transform.NamedSequenceOp(
                "bufferize_schedule",
                [transform.AnyOpType.get()],
                [transform.AnyOpType.get()],
                arg_attrs = [{"transform.consumed": UnitAttr.get()}],
            )
            with InsertionPoint(sequence.body):
                any_op = transform.AnyOpType.get()
                matched = structured.MatchOp.match_op_names(
                    sequence.bodyTarget,
                    ["tensor.empty"]
                )

                cast = transform.CastOp(transform.OperationType.get("tensor.empty"), matched.result)
                alloc = bufferization.EmptyTensorToAllocTensorOp(cast.result)
                oneshot = bufferization.OneShotBufferizeOp(
                    sequence.bodyTarget,
                    bufferize_function_boundaries=True,
                    allow_return_allocs_from_loops=True,
                    copy_before_write=not enable_linalg_tiling_pipeline,
                    memcpy_op="linalg.copy")

                double_buffered = transform.ApplyRegisteredPassOp(
                    any_op,
                    oneshot.result,
                    "double-buffer-loop-allocations",
                )

                funcs = structured.MatchOp.match_op_names(
                    transform.AnyOpType.get(),
                    double_buffered.result,
                    ["func.func"],
                )
                _promote_buffers_to_stack(funcs.result)

                dealloc = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    double_buffered.result,
                    "buffer-deallocation-pipeline"
                )
                memref = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    dealloc.result,
                    "convert-bufferization-to-memref"
                )

                transform.YieldOp([memref])

        def main_bufferize():
            sequence = transform.NamedSequenceOp(
                "main_bufferize",
                [transform.AnyOpType.get()],
                [],
                arg_attrs = [{"transform.readonly": UnitAttr.get()}],
            )

            with InsertionPoint(sequence.body):
                ## get all funcs
                funcs = structured.MatchOp.match_op_names(
                    transform.AnyOpType.get(),
                    sequence.bodyTarget,
                    ["func.func"]
                )
                ## get parent op
                p = transform.get_parent_op(
                    transform.AnyOpType.get(),
                    funcs.result,
                    deduplicate=True,
                )
                ## include
                sme = transform.IncludeOp(
                    [transform.AnyOpType.get()],
                    "bufferize_schedule",
                    transform.FailurePropagationMode.Propagate,
                    [p],
                )

                ## cse
                cse = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    sme.result,
                    "cse",
                )

                can = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    cse.result,
                    "canonicalize",
                )

                funcs = structured.MatchOp.match_op_names(
                    transform.AnyOpType.get(),
                    can.result,
                    ["func.func"]
                )

                a = transform.structured.HoistRedundantVectorTransfersOp(
                    transform.AnyOpType.get(),
                    funcs.result,
                )

                cse = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    a.result,
                    "cse",
                )

                with InsertionPoint(transform.ApplyPatternsOp(cse).patterns):
                    structured.apply_patterns_linalg_tiling_canonicalization()
                    loop.apply_patterns_scf_for_loop_canonicalization()
                foreach = transform.ForeachOp(
                    [],
                    cse,
                )
                foreachBody = foreach.body.blocks.append(transform.AnyOpType.get())
                f = foreachBody.arguments[0]

                with InsertionPoint(foreachBody):
                    ## match looplike
                    looplike = structured.MatchOp.__base__(
                        transform.AnyOpType.get(),
                        f,
                        interface=structured.MatchInterfaceEnum.LoopLikeInterface
                    )
                    ## apply licm
                    transform.apply_licm(
                        looplike,
                    )
                    transform.YieldOp([])

                ## hoist redudant vector transfers
                a = transform.structured.HoistRedundantVectorTransfersOp(
                    transform.AnyOpType.get(),
                    cse.result,
                )

                b = transform.structured.HoistRedundantVectorCastsOp(
                    transform.AnyOpType.get(),
                    a.result,
                )

                ## hoist redundant vector broadcasts
                c = transform.structured.HoistRedundantVectorBroadcastsOp(
                    transform.AnyOpType.get(),
                    b.result,
                )
                ## canonicalize
                transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    c.result,
                    "canonicalize",
                )

                transform.YieldOp([])


        def legalize_schedule():
            sequence = transform.NamedSequenceOp(
                "legalize_schedule",
                [transform.AnyOpType.get()],
                [transform.AnyOpType.get()],
                arg_attrs=[{"transform.readonly": UnitAttr.get()}],
            )

            with InsertionPoint(sequence.body):
                result = transform.legalize(
                    vscale=self.sve_vscale,
                )
                transform.YieldOp([sequence.bodyTarget])



        # The original pipeline_schedule below used a PDL pattern guarded
        # by the native constraint "isMicroKernel", which was never registered
        # anywhere in the C++ backend -- the schedule was therefore dead code (skipped at both call sites).
        # This replacement drops PDL entirely: it matches every scf.for reachable from the
        # payload at the legalize->loops boundary and applies LoopUnrollOp
        # directly per loop.  The whole schedule is option-gated
        # (unroll_size, a CPUOptions field set as a kernel launch kwarg) so
        # kernels that do not pass it stay bit-identical and other kernels
        # are untouched; the unroll factor is the kwarg value itself
        # (unroll_size=1 leaves loop bodies unchanged).
        def pipeline_schedule():
            sequence = transform.NamedSequenceOp(
                "pipeline_schedule",
                [transform.AnyOpType.get()],
                [transform.AnyOpType.get()],
                arg_attrs=[{"transform.readonly": UnitAttr.get()}],
            )

            with InsertionPoint(sequence.body):
                # Unroll-only schedule: match every scf.for reachable from
                # the payload and apply LoopUnrollOp per loop.  Software
                # pipelining via the loop-pipeline-guard pass is
                # deliberately NOT part of this sequence -- it is held back
                # from the submitted change for now; when it lands, apply
                # it here at the function level (the transform interpreter
                # requires IsolatedFromAbove payloads) BEFORE the scf.for
                # match below: the guard may rewrite loops, which would
                # invalidate handles matched earlier.
                fors = structured.MatchOp.match_op_names(
                    transform.AnyOpType.get(),
                    sequence.bodyTarget,
                    ["scf.for"]
                )

                foreach = transform.ForeachOp([], fors)
                foreachBody = foreach.body.blocks.append(transform.AnyOpType.get())
                with InsertionPoint(foreachBody):
                    h = foreachBody.arguments[0]
                    # Unroll this loop by the unroll_size kwarg value.
                    # (Software pipelining via the loop-pipeline-guard pass
                    # is held back from this change for now; when it lands,
                    # apply it at the function level above the scf.for
                    # match.)  This named sequence is only built when the
                    # kernel opted in (unroll_size launch kwarg), see the
                    # gated pipeline_schedule() call below.
                    loop.LoopUnrollOp(h, factor=options.unroll_size)
                    transform.YieldOp([])

                # ApplyRegisteredPassOp consumes its operand -- derive a handle
                # from the payload (never pass the raw sequence argument).
                funcs = structured.MatchOp.match_op_names(
                    transform.AnyOpType.get(),
                    sequence.bodyTarget,
                    ["func.func"]
                )
                p = transform.get_parent_op(
                    transform.AnyOpType.get(), funcs.result, deduplicate=True)
                res = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(), p, "cse")
                res = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(), res, "canonicalize")
                res = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(), res, "cse")

                transform.YieldOp([sequence.bodyTarget])

        # Retained for reference: the dead PDL variant.  It required the
        # unimplemented "isMicroKernel" PDL native constraint (see NOTE at the
        # original skip sites) and never executed.
        def pipeline_schedule_pdl_reference():
            sequence = transform.NamedSequenceOp(
                "pipeline_schedule",
                [transform.AnyOpType.get()],
                [transform.AnyOpType.get()],
                arg_attrs=[{"transform.consumed": UnitAttr.get()}],
            )

            with InsertionPoint(sequence.body):
                withPdl3 = transform_pdl.WithPDLPatternsOp(pdl.OperationType.get())
                with InsertionPoint(withPdl3.body):
                    pattern3 = pdl.PatternOp(1, "isMicroKernel")
                    with InsertionPoint(pattern3.body):
                        operands = pdl.OperandsOp()
                        ty = pdl.TypesOp()
                        loop_op = pdl.OperationOp(name="scf.for", args=[operands], types=[ty])
                        pdl.ApplyNativeConstraintOp([], "isMicroKernel", args=[loop_op])
                        pdl.RewriteOp(loop_op, name="transform.dialect")

                    pdl_seq3 = transform.SequenceOp(transform.FailurePropagationMode.Propagate, [], withPdl3.bodyTarget)
                    with InsertionPoint(pdl_seq3.body):
                        matched3 = transform_pdl.PDLMatchOp(pdl.OperationType.get(), pdl_seq3.bodyTarget, "isMicroKernel")
                        loop.LoopUnrollOp(matched3.result, factor=18)
                        transform.YieldOp([])

                res3 = transform.ApplyRegisteredPassOp(transform.AnyOpType.get(), sequence.bodyTarget, "cse")
                res4 = transform.ApplyRegisteredPassOp(transform.AnyOpType.get(), res3, "canonicalize")
                res5 = transform.ApplyRegisteredPassOp(transform.AnyOpType.get(), res4, "cse")

                withPdl4 = transform_pdl.WithPDLPatternsOp(pdl.OperationType.get())
                with InsertionPoint(withPdl4.body):
                    pattern4 = pdl.PatternOp(1, "isMicroKernel")
                    with InsertionPoint(pattern4.body):
                        operands = pdl.OperandsOp()
                        ty = pdl.TypesOp()
                        loop_op = pdl.OperationOp(name="scf.for", args=[operands], types=[ty])
                        pdl.ApplyNativeConstraintOp([], "isMicroKernel", args=[loop_op])
                        pdl.RewriteOp(loop_op, name="transform.dialect")

                    pdl_seq4 = transform.SequenceOp(transform.FailurePropagationMode.Propagate, [], withPdl4.bodyTarget)
                    with InsertionPoint(pdl_seq4.body):
                        matched4 = transform_pdl.PDLMatchOp(pdl.OperationType.get(), pdl_seq4.bodyTarget, "isMicroKernel")
                        split0, split1 = transform.SplitHandleOp([pdl.OperationType.get(), pdl.OperationType.get()], matched4.result).results  # yields two handles
                        cast_micro_for = transform.CastOp(transform.OperationType.get("scf.for"), matched4)
                        loop.LoopPipelineOp(
                            transform.OperationType.get("scf.for"),
                            cast_micro_for,
                            iteration_interval=18,
                            read_latency=1,
                        )
                        transform.YieldOp([])

                transform.YieldOp([res5])


        def loops_schedule():
            sequence = transform.NamedSequenceOp(
                "loops_schedule",
                [transform.AnyOpType.get()],
                [transform.AnyOpType.get()],
                arg_attrs=[{"transform.readonly": UnitAttr.get()}],
            )

            with InsertionPoint(sequence.body):
                # match all func.func in the input
                funcs = structured.MatchOp.match_op_names(
                    sequence.bodyTarget,
                    ["func.func"],
                )

                # 1) lower_contraction + transfer_permutation_patterns
                with InsertionPoint(transform.ApplyPatternsOp(funcs.result).patterns):
                    vector.ApplyLowerContractionPatternsOp()
                    vector.ApplyTransferPermutationPatternsOp()

                # 2) add lower_multi_reduction
                with InsertionPoint(transform.ApplyPatternsOp(funcs.result).patterns):
                    vector.ApplyLowerContractionPatternsOp()
                    vector.ApplyTransferPermutationPatternsOp()
                    # Apply vector.ApplyLowerMultiReductionPatternsOp with lowering strategy = "inner-reduction"
                    # InnerReduction and InnerParallel are the two strategies for lowering multi-reductions.
                    # InnerReduction lowers the innermost reduction first, while InnerParallel lowers all reductions in parallel.
                    # We use InnerReduction for simplicity.
                    vector.ApplyLowerMultiReductionPatternsOp(lowering_strategy=vector.VectorMultiReductionLowering.InnerReduction)

                # 3) add split_transfer_full_partial (strategy = "vector-transfer")
                with InsertionPoint(transform.ApplyPatternsOp(funcs.result).patterns):
                    vector.ApplyLowerContractionPatternsOp()
                    vector.ApplyTransferPermutationPatternsOp()
                    vector.ApplyLowerMultiReductionPatternsOp(lowering_strategy=vector.VectorMultiReductionLowering.InnerReduction)
                    # pass the split_transfer_strategy as a string attr
                    if not preserve_cumsum_vector_transfers:
                        vector.ApplySplitTransferFullPartialPatternsOp(split_transfer_strategy=vector.VectorTransferSplit.VectorTransfer)

                # 4) add lower_transfer
                with InsertionPoint(transform.ApplyPatternsOp(funcs.result).patterns):
                    vector.ApplyLowerContractionPatternsOp()
                    vector.ApplyTransferPermutationPatternsOp()
                    vector.ApplyLowerMultiReductionPatternsOp(lowering_strategy=vector.VectorMultiReductionLowering.InnerReduction)
                    if not preserve_cumsum_vector_transfers:
                        vector.ApplySplitTransferFullPartialPatternsOp(split_transfer_strategy=vector.VectorTransferSplit.VectorTransfer)
                    if not preserve_cumsum_vector_transfers:
                        vector.ApplyLowerTransferPatternsOp()

                # 5) add transfer_to_scf full_unroll = true
                with InsertionPoint(transform.ApplyPatternsOp(funcs.result).patterns):
                    vector.ApplyLowerContractionPatternsOp()
                    vector.ApplyTransferPermutationPatternsOp()
                    vector.ApplyLowerMultiReductionPatternsOp(lowering_strategy=vector.VectorMultiReductionLowering.InnerReduction)
                    if not preserve_cumsum_vector_transfers:
                        vector.ApplySplitTransferFullPartialPatternsOp(split_transfer_strategy=vector.VectorTransferSplit.VectorTransfer)
                    if not preserve_cumsum_vector_transfers:
                        vector.ApplyLowerTransferPatternsOp()
                    # full_unroll is a boolean attribute
                    if not preserve_cumsum_vector_transfers:
                        vector.ApplyTransferToScfPatternsOp(full_unroll=True)

                # 6) add lower_shape_cast
                with InsertionPoint(transform.ApplyPatternsOp(funcs.result).patterns):
                    vector.ApplyLowerContractionPatternsOp()
                    vector.ApplyTransferPermutationPatternsOp()
                    vector.ApplyLowerMultiReductionPatternsOp(lowering_strategy=vector.VectorMultiReductionLowering.InnerReduction)
                    if not preserve_cumsum_vector_transfers:
                        vector.ApplySplitTransferFullPartialPatternsOp(split_transfer_strategy=vector.VectorTransferSplit.VectorTransfer)
                    if not preserve_cumsum_vector_transfers:
                        vector.ApplyLowerTransferPatternsOp()
                    if not preserve_cumsum_vector_transfers:
                        vector.ApplyTransferToScfPatternsOp(full_unroll=True)
                    vector.ApplyLowerShapeCastPatternsOp()

                funcs = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    funcs.result,
                    "lower-outer-reduction-sve",
                    options=f"vscale={self.sve_vscale}",
                )

                # 7) add lower_transpose
                with InsertionPoint(transform.ApplyPatternsOp(funcs.result).patterns):
                    vector.ApplyLowerContractionPatternsOp()
                    vector.ApplyTransferPermutationPatternsOp()
                    vector.ApplyLowerMultiReductionPatternsOp(lowering_strategy=vector.VectorMultiReductionLowering.InnerReduction)
                    if not preserve_cumsum_vector_transfers:
                        vector.ApplySplitTransferFullPartialPatternsOp(split_transfer_strategy=vector.VectorTransferSplit.VectorTransfer)
                    if not preserve_cumsum_vector_transfers:
                        vector.ApplyLowerTransferPatternsOp()
                    if not preserve_cumsum_vector_transfers:
                        vector.ApplyTransferToScfPatternsOp(full_unroll=True)
                    vector.ApplyLowerShapeCastPatternsOp()
                    vector.ApplyLowerTransposePatternsOp()

                # match again (equivalent to %1 in MLIR) and run registered pass
                funcs2 = structured.MatchOp.match_op_names(
                    sequence.bodyTarget,
                    ["func.func"],
                )
                res_pass = transform.ApplyRegisteredPassOp(transform.AnyOpType.get(), funcs2.result, "scf-for-to-while")

                # yield the original input handle (same as `transform.yield %arg0`)
                transform.YieldOp([sequence.bodyTarget])


        def lower_to_llvm_schedule():
            sequence = transform.NamedSequenceOp(
                "lower_to_llvm_schedule",
                [transform.AnyOpType.get()],
                [transform.AnyOpType.get()],
                arg_attrs=[{"transform.readonly": UnitAttr.get()}],
            )

            with InsertionPoint(sequence.body):
                result = transform.lower_to_llvm_new(
                    sequence.bodyTarget,
                    reassociate_fp_reductions=True,
                    enable_arm_sve=not preserve_cumsum_vector_transfers,
                    enable_index_optimizations=True,
                    vscale_range=self.sve_vscale,
                )
                transform.YieldOp([sequence.bodyTarget])


        ## instead of using mlir-opt we embed the optimization passes in the transform dialect
        def opt():
            sequence = transform.NamedSequenceOp(
                "opt",
                [transform.OperationType.get("func.func")],
                [],
                arg_attrs = [{"transform.consumed": UnitAttr.get()}],
            )

            with InsertionPoint(sequence.body):


                fp = transform.ApplyRegisteredPassOp(
                    transform.OperationType.get("func.func"),
                    sequence.bodyTarget,
                    "arith-emulate-unsupported-floats",
                    options='source-types=f8E5M2,f8E4M3FN,bf16 target-type=f32'
                )

                fp2 = transform.ApplyRegisteredPassOp(
                    transform.OperationType.get("func.func"),
                    fp.result,
                    "arith-expand",
                    options='include-f8e5m2=true include-f8e4m3fn=true'
                )

                # NOTE: by default math.exp2 is NOT rewritten here (unlike
                # the SME pipeline): llvm.exp2 reaches llc and is lowered to
                # the libm vector call. With FEXPA enabled we rewrite it here
                # into 1-ULP FEXPA sequences on SVE container chunks using
                # a direct call to the upstream llvm.aarch64.sve.fexpa.x
                # intrinsic plus standard vector.scalable.insert/extract
                # staging (chunk-width =
                # vscale_min * 4, the same vscale the function's vscale_range
                # is derived from).
                poly = transform.ApplyRegisteredPassOp(
                    transform.OperationType.get("func.func"),
                    fp2.result,
                    "test-math-polynomial-approximation",
                )

                fexpa = transform.get_parent_op(
                    transform.AnyOpType.get(),
                    poly.result,
                    deduplicate=True,
                )

                if options.enable_fexpa_exp2 and self.sve_vscale:
                    fexpa = transform.ApplyRegisteredPassOp(
                        transform.AnyOpType.get(),
                        fexpa,
                        "expand-exp2-fexpa",
                        options=f"chunk-width={4 * self.sve_vscale}",
                    )

                tptr = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    fexpa,
                    "tptr-to-llvm",
                )


                cann = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    tptr.result,
                    "canonicalize",
                )


                fin = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    cann.result,
                    "finalize-memref-to-llvm",
                )

                casts = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    fin.result,
                    "reconcile-unrealized-casts",
                )

                transform.YieldOp([])

        def transform_main():
            sequence = transform.NamedSequenceOp(
                "__transform_main",
                [transform.AnyOpType.get()],
                [],
                arg_attrs = [{"transform.readonly": UnitAttr.get()}],
            )

            with InsertionPoint(sequence.body):
                transform.IncludeOp(
                    [transform.AnyOpType.get()],
                    FlatSymbolRefAttr.get("reduction_tiling_schedule"),
                    transform.FailurePropagationMode.Propagate,
                    [sequence.bodyTarget],
                )

                # Apply pre-tiling linalg optimizations
                opts = transform.IncludeOp(
                    [],
                    FlatSymbolRefAttr.get("linalg_opts"),
                    transform.FailurePropagationMode.Suppress, # Flatten ew can emit failures for non-linalg ew ops, expected
                    [sequence.bodyTarget],
                )

                include2 = transform.IncludeOp(
                    [],
                    FlatSymbolRefAttr.get("main_type1_contraction"),
                    transform.FailurePropagationMode.Propagate,
                    [sequence.bodyTarget],
                )

                include3 = transform.IncludeOp(
                    [],
                    FlatSymbolRefAttr.get("main_type1_vectorize"),
                    transform.FailurePropagationMode.Propagate,
                    [sequence.bodyTarget],
                )

                include4 = transform.IncludeOp(
                    [],
                    FlatSymbolRefAttr.get("main_bufferize"),
                    transform.FailurePropagationMode.Propagate,
                    [sequence.bodyTarget],
                )

                if acl_opt_enabled:
                    # Match the buffered transpose before vector legalization.
                    transpose_output_functions = structured.MatchOp.match_op_names(
                        transform.AnyOpType.get(),
                        sequence.bodyTarget,
                        ["func.func"],
                    )
                    transform.ApplyRegisteredPassOp(
                        transform.AnyOpType.get(),
                        transpose_output_functions.result,
                        "triton-cpu-direct-transpose-output",
                    )

                if not preserve_cumsum_vector_transfers:
                    include_legalize = transform.IncludeOp(
                        [],
                        FlatSymbolRefAttr.get("main_type1_legalize"),
                        transform.FailurePropagationMode.Propagate,
                        [sequence.bodyTarget],
                    )


                # Revive pipeline_schedule (unroll-only spike) at the
                # legalize->loops boundary, option-gated on the unroll_size
                # CPUOptions field: kernels that pass unroll_size=N at their
                # call site opt in, all others compile unchanged.  The
                # named sequence itself is only built for opted-in kernels
                # (see the gated pipeline_schedule() call below).  Readonly
                # include: payload handle unchanged.
                if options.unroll_size is not None:
                    pipeline_include = transform.IncludeOp(
                        [transform.AnyOpType.get()],
                        FlatSymbolRefAttr.get("pipeline_schedule"),
                        transform.FailurePropagationMode.Propagate,
                        [sequence.bodyTarget],
                    )

                # NOTE: pipeline_schedule skipped - requires unimplemented
                # isMicroKernel PDL native constraint

                include6 = transform.IncludeOp(
                    [],
                    FlatSymbolRefAttr.get("main_type2_loops"),
                    transform.FailurePropagationMode.Propagate,
                    [sequence.bodyTarget],
                )

                funcs = structured.MatchOp.match_op_names(
                    transform.OperationType.get("func.func"),
                    sequence.bodyTarget,
                    ["func.func"]
                )

                ## for each
                foreach = transform.ForeachOp(
                    [],
                    funcs,
                )

                foreachBody = foreach.body.blocks.append(transform.OperationType.get("func.func"))

                with InsertionPoint(foreachBody):
                    # passes for fp8
                    transform.IncludeOp(
                        [],
                        FlatSymbolRefAttr.get("opt"),
                        transform.FailurePropagationMode.Propagate,
                        [foreachBody.arguments[0]],
                    )
                    transform.YieldOp([])

                if not preserve_cumsum_vector_transfers:
                    include7 = transform.IncludeOp(
                        [],
                        FlatSymbolRefAttr.get("main_type2_lower_to_llvm"),
                        transform.FailurePropagationMode.Propagate,
                        [sequence.bodyTarget],
                    )

                transform.YieldOp([])

        with Context() as ctx, Location.unknown():
            mod = Module.create()
            ## add attributes to the module
            mod.operation.attributes["transform.with_named_sequence"] = UnitAttr.get()

            with InsertionPoint(mod.body):
                linalg_opts()
                contraction_schedule()
                main_type1("contraction_schedule", "contraction")
                _add_outer_reduction_tiling_schedule(
                    enable_tiling=_outer_reduction_tiling_enabled(src, options)
                )
                vectorize_schedule()
                main_type1("vectorize_schedule", "vectorize")
                bufferize_schedule()
                main_bufferize()
                legalize_schedule()
                main_type1("legalize_schedule", "legalize")
                # pipeline_schedule is built (and included, see above) only
                # for kernels that opted in via the unroll_size launch kwarg:
                # kernels that did not carry no trace of it in their
                # transform module at all.
                if options.unroll_size is not None:
                    pipeline_schedule()
                loops_schedule()
                opt()
                main_type2("loops_schedule", "loops")
                lower_to_llvm_schedule()
                main_type2("lower_to_llvm_schedule", "lower_to_llvm")
                transform_main()

            ## Append our transform to the original source
            return src + "\n" + str(mod)


    def _sme_transform(self, src: str, options) -> str:
        # TODO: share with SVE transform.

        # Reduction tile for the regular SME matmul path.  With a tile of 1
        # every outer product reloads and stores the ZA accumulators; a larger
        # tile keeps them in ZA for that many steps.  It must divide every
        # matmul's K (the contraction size of the first operand), otherwise the
        # partial tile needs a vector.mask the SME lowering cannot legalize.
        matmul_ks = [
            int(shape.split("x")[-1]) for shape in re.findall(
                r"\blinalg\.(?:batch_)?matmul\b[^\n]*?ins\([^:]*:\s*tensor<([0-9x]+?)x[a-z]\w*>",
                src,
            )
        ]
        k_tile = max(1, options.sme_matmul_k_tile)
        while k_tile > 1 and any(k % k_tile for k in matmul_ks):
            k_tile //= 2
        has_bf16_matmul = re.search(
            r"\blinalg\.(?:batch_)?matmul\b[\s\S]*?xbf16\b",
            src,
        ) is not None

        def linalg_opts():
            """Apply linalg-level optimizations before tiling."""
            any_op = transform.AnyOpType.get()
            seq = transform.NamedSequenceOp(
                "linalg_opts", [any_op], [any_op],
                arg_attrs=[{"transform.readonly": UnitAttr.get()}],
            )
            with InsertionPoint(seq.body):
                funcs = structured.MatchOp.match_op_names(
                    transform.AnyOpType.get(),
                    seq.bodyTarget,
                    ["func.func"]
                )
                # EW fusion needs to happen BEFORE `linalg_erase_unnecessary_inputs` to avoid correctness issues. e.g.
                # FlagGems/tests/test_reduction_ops.py::test_accuracy_cross_entropy_loss_indices[dtype0-True-mean-1--100-shape2]
                # TODO: Follow-up https://github.com/llvm/llvm-project/issues/154290
                fused = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    funcs.result,
                    "linalg-fuse-elementwise-ops",
                )

                # linalg_fold_add_into_dest requires specialised linalg.add but linalg-fuse-ew dont
                specialized = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    fused.result,
                    "linalg-specialize-generic-ops",
                )
                with InsertionPoint(transform.ApplyPatternsOp(specialized).patterns):
                    structured.apply_patterns_linalg_fold_add_into_dest()

                # Flatten ew ops to 1D for more efficient tiling.
                # TODO: requires LLVM change to support linalgs with broadcasted inputs
                # e.g. FlagGems/tests/test_reduction_ops.py::test_accuracy_cross_entropy_loss_indices[dtype0-True-mean-1--100-shape2]
                # linalgs = structured.MatchOp.__base__(
                #     any_op,
                #     fused,
                #     interface=structured.MatchInterfaceEnum.LinalgOp,
                # )
                # structured.FlattenElementwiseLinalgOp(any_op, linalgs.result)
                transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    specialized.result,
                    "canonicalize",
                )
                transform.YieldOp([seq.bodyTarget])

        def match_structured_operand_bitwidth(
            struct,
            operand_op_name,
            position,
            expected_bitwidth,
            predicate=transform.MatchCmpIPredicate.eq,
        ):
            any_value = transform.AnyValueType.get()
            i64_type = IntegerType.get_signless(64)
            param_i64_type = transform.ParamType.get(i64_type)
            attrs = {"raw_position_list": DenseI64ArrayAttr.get([position])}
            operand = Operation.create(
                operand_op_name,
                results=[any_value],
                operands=[struct],
                attributes=attrs,
            ).results[0]
            operand_bw = Operation.create(
                "transform.match.structured.elemental_bitwidth",
                results=[param_i64_type],
                operands=[operand],
            ).results[0]
            bw_ref = transform.ParamConstantOp(
                param_i64_type,
                IntegerAttr.get(i64_type, expected_bitwidth),
            ).param
            transform.MatchParamCmpIOp(operand_bw, bw_ref, predicate)

        def match_structured_contraction_body(struct, elem_op_name, reduction_op_name):
            # The transform dialect contraction matcher requires both ops.
            Operation.create(
                "transform.match.structured.body",
                operands=[struct],
                attributes={
                    "contraction": ArrayAttr.get(
                        [
                            StringAttr.get(elem_op_name),
                            StringAttr.get(reduction_op_name),
                        ]
                    )
                },
            )

        def add_matmul_precision_constraints(struct, input_bitwidth, init_bitwidth):
            for position in [0, 1]:
                match_structured_operand_bitwidth(
                    struct,
                    "transform.match.structured.input",
                    position,
                    input_bitwidth,
                )
            match_structured_operand_bitwidth(
                struct,
                "transform.match.structured.init",
                0,
                init_bitwidth,
            )

        def make_matmul_matcher_sequence(name, add_constraints):
            any_op = transform.AnyOpType.get()
            seq = transform.NamedSequenceOp(
                name,
                [any_op],
                [any_op],
                arg_attrs=[{"transform.readonly": UnitAttr.get()}],
            )
            with InsertionPoint(seq.body):
                candidate = seq.body.arguments[0]
                match_op = Operation.create(
                    "transform.match.structured",
                    results=[any_op], operands=[candidate],
                    attributes={
                        "failure_propagation_mode": IntegerAttr.get(
                            IntegerType.get_signless(32),
                            int(transform.FailurePropagationMode.Propagate),
                        ),
                    },
                    regions=1,
                )
                body = match_op.regions[0].blocks.append(any_op)
                struct = body.arguments[0]
                with InsertionPoint(body):
                    transform.match_operation_name(
                        candidate,
                        ["linalg.matmul_transpose_a"],
                    )
                    add_constraints(struct)
                    Operation.create(
                        "transform.match.structured.yield",
                        operands=[struct],
                    )

                transform.YieldOp([match_op.results[0]])
            return name

        def make_regular_matmul_matcher(bitwidth):
            """Creates a matcher for regular SME matmuls by output bitwidth."""
            def add_constraints(struct):
                match_structured_operand_bitwidth(
                    struct,
                    "transform.match.structured.init",
                    0,
                    bitwidth,
                )

            return make_matmul_matcher_sequence(
                f"matmul_f{bitwidth}_matcher",
                add_constraints,
            )

        def make_i8_to_i32_matmul_matcher():
            """Creates the int8-to-int32 matcher for SME widening MOPA."""
            def add_i8_constraints(struct):
                match_structured_contraction_body(
                    struct,
                    "arith.muli",
                    "arith.addi",
                )
                add_matmul_precision_constraints(struct, 8, 32)

            return make_matmul_matcher_sequence(
                "matmul_i8_to_i32_matcher",
                add_i8_constraints,
            )

        def make_f16_to_f32_matmul_matcher():
            """Creates the f16-to-f32 matcher for SME widening MOPA."""
            def add_f16_constraints(struct):
                match_structured_contraction_body(
                    struct,
                    "arith.mulf",
                    "arith.addf",
                )
                add_matmul_precision_constraints(struct, 16, 32)

            return make_matmul_matcher_sequence(
                "matmul_f16_to_f32_matcher",
                add_f16_constraints,
            )

        def make_f8_to_f32_matmul_matcher():
            """Creates the f8-to-f32 matcher for the unsupported SME path."""
            def add_f8_constraints(struct):
                match_structured_contraction_body(
                    struct,
                    "arith.mulf",
                    "arith.addf",
                )
                add_matmul_precision_constraints(struct, 8, 32)

            return make_matmul_matcher_sequence(
                "matmul_f8_to_f32_matcher",
                add_f8_constraints,
            )

        def make_skip_matmul_action():
            """Create a no-op action for matmuls that must avoid SME tiling."""
            any_op_type = transform.AnyOpType.get()
            sequence = transform.NamedSequenceOp(
                "__skip_matmul",
                [any_op_type],
                [],
                arg_attrs=[{"transform.consumed": UnitAttr.get()}],
            )
            with InsertionPoint(sequence.body):
                transform.YieldOp([])
            return "__skip_matmul"

        def make_tile_matmul_for_bitwidth_action(bitwidth, reduction_tile_size=1,
                                                 name_tag=""):
            """Create a tiling sequence for a specific bitwidth."""
            VL = 128 // bitwidth
            any_op_type = transform.AnyOpType.get()
            for_op_type = transform.OperationType.get("scf.for")
            name = f"__tile_matmul_{bitwidth}bit{name_tag}"
            if reduction_tile_size != 1:
                name = f"{name}_k{reduction_tile_size}"
            sequence = transform.NamedSequenceOp(
                name,
                [any_op_type],
                [],
                arg_attrs=[{"transform.consumed": UnitAttr.get()}],
            )
            with InsertionPoint(sequence.body):
                # Apply SVL-aware tiling. The constant [16] allows the usage of all
                # available zaTiles for a given element type. Tiling by SVLxSVLxnbTiles=
                # [vscale x VL] x [vscale x 128 / bitwidth x bitwidth / 8] = [VL] x [16]
                tiled = structured.TileUsingForOp(
                    sequence.bodyTarget,
                    sizes=[[VL], [16], reduction_tile_size],
                    interchange=[0, 1, 2]
                )
                # Peel each loop from innermost to outermost
                # TODO: Consider peeling the K loop to avoid unnecessary masking.
                loops = tiled.results[1:-1]  # Skip the tiled op and the innermost/K loop.
                for l in reversed(loops):
                    castedLoop = transform.CastOp(for_op_type, l)
                    outermost_peeled, remainder = loop.LoopPeelOp(for_op_type, for_op_type, castedLoop.result).results
                # After peeling, matmuls in both the peeled loop and the remainder
                m_peeled = structured.MatchOp.match_op_names(
                    transform.AnyOpType.get(),
                    outermost_peeled,
                    ["linalg.matmul_transpose_a"],
                )
                structured.VectorizeOp(
                    m_peeled.result, [[VL], [16], reduction_tile_size]
                )
                m_remainder = structured.MatchOp.match_op_names(
                    transform.AnyOpType.get(),
                    remainder,
                    ["linalg.matmul_transpose_a"],
                )
                structured.VectorizeOp(
                    m_remainder.result, [[VL], [16], reduction_tile_size]
                )
                transform.YieldOp([])
            return name

        def tile_batch_matmul_sme():
            any_op_type = transform.AnyOpType.get()
            func_type = transform.OperationType.get("func.func")
            sequence = transform.NamedSequenceOp(
                "__tile_batch_matmul_sme",
                [any_op_type],
                [any_op_type],
                arg_attrs=[{"transform.readonly": UnitAttr.get()}],
            )
            with InsertionPoint(sequence.body):
                batch_matmuls = structured.MatchOp.match_op_names(
                    any_op_type,
                    sequence.bodyTarget,
                    ["linalg.batch_matmul"],
                )
                parent = transform.GetParentOp(any_op_type, batch_matmuls.result, deduplicate=True)
                parent_func = transform.CastOp(func_type, parent)
                structured.TileUsingForOp(
                    batch_matmuls.result,
                    sizes=[1, 0, 0, 0],
                    interchange=[0, 1, 2, 3],
                )
                transform.ApplyRegisteredPassOp(
                    func_type,
                    parent_func.result,
                    "test-linalg-rank-reduce-contraction-ops",
                )
                transform.YieldOp([sequence.bodyTarget])

        def apply_matmul_match_actions(root, matcher_list, action_list):
            any_op = transform.AnyOpType.get()
            matmuls = structured.MatchOp.match_op_names(
                any_op,
                root,
                ["linalg.matmul"],
            )
            transposed_mm = structured.TransposeMatmulOp(any_op, matmuls)
            # ForeachMatchOp iterates over elements strictly IN the target handle.
            matmul_parents = transform.GetParentOp(
                any_op,
                transposed_mm,
                deduplicate=True,
            )
            transform.ForeachMatchOp(
                any_op, [], matmul_parents, [],
                ArrayAttr.get(matcher_list),
                ArrayAttr.get(action_list),
            )

        def tile_matmul_sme():
            any_op = transform.AnyOpType.get()
            matcher_list = []
            action_list = []
            int8_matmul_matcher_name = make_i8_to_i32_matmul_matcher()
            int8_tile_action = make_tile_matmul_for_bitwidth_action(
                32,
                reduction_tile_size=4,
            )
            matcher_list.append(FlatSymbolRefAttr.get(int8_matmul_matcher_name))
            action_list.append(FlatSymbolRefAttr.get(int8_tile_action))

            # The transform matcher can distinguish 16-bit floating inputs but
            # not f16 from bf16. Keep bf16 on the regular path until LLVM can
            # select the bf16 interleave generated by BFMOPA lowering.
            if not has_bf16_matmul:
                f16_matmul_matcher_name = make_f16_to_f32_matmul_matcher()
                f16_tile_action = make_tile_matmul_for_bitwidth_action(
                    32,
                    reduction_tile_size=2,
                )
                matcher_list.append(FlatSymbolRefAttr.get(f16_matmul_matcher_name))
                action_list.append(FlatSymbolRefAttr.get(f16_tile_action))

            f8_matmul_matcher_name = make_f8_to_f32_matmul_matcher()
            skip_matmul_action = make_skip_matmul_action()
            matcher_list.append(FlatSymbolRefAttr.get(f8_matmul_matcher_name))
            action_list.append(FlatSymbolRefAttr.get(skip_matmul_action))

            for bitwidth in [16, 32, 64]:
                matmul_matcher_name = make_regular_matmul_matcher(bitwidth)
                # name_tag keeps these apart from the widening actions above,
                # which may use the same bitwidth and reduction tile.
                tile_action = make_tile_matmul_for_bitwidth_action(
                    bitwidth, reduction_tile_size=k_tile, name_tag="_regular"
                )
                matcher_list.append(FlatSymbolRefAttr.get(matmul_matcher_name))
                action_list.append(FlatSymbolRefAttr.get(tile_action))

            seq = transform.NamedSequenceOp(
                "__tile_and_vec_sme", [any_op], [any_op],
                arg_attrs=[{"transform.readonly": UnitAttr.get()}],
            )
            with InsertionPoint(seq.body):
                apply_matmul_match_actions(seq.bodyTarget, matcher_list, action_list)
                # cleaned = apply_cleanup(module.updated, run_vector_hoists=True)
                transform.YieldOp([seq.bodyTarget])

        def bufferize_schedule():
            sequence = transform.NamedSequenceOp(
                "__bufferize_schedule",
                [transform.AnyOpType.get()],
                [transform.AnyOpType.get()],
                arg_attrs = [{"transform.consumed": UnitAttr.get()}],
            )

            with InsertionPoint(sequence.body):
                # Normalize vector contractions while transfers still have
                # tensor semantics, then hoist their invariant accumulator
                # subsets into loop-carried vectors before bufferization.
                with InsertionPoint(
                    transform.ApplyPatternsOp(sequence.bodyTarget).patterns
                ):
                    vector.ApplyLowerMaskedTransfersPatternsOp()
                    vector.ApplyTransferPermutationPatternsOp()
                    vector.ApplyVectorReductionToContractPatternsOp()
                with InsertionPoint(
                    transform.ApplyPatternsOp(sequence.bodyTarget).patterns
                ):
                    vector.ApplyCastAwayVectorLeadingOneDimPatternsOp()
                    vector.ApplyLowerContractionPatternsOp(
                        lowering_strategy=vector.VectorContractLowering.OuterProduct
                    )
                    vector.ApplyLowerMasksPatternsOp()
                    transform.ApplyCanonicalizationPatternsOp()
                invariant = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    sequence.bodyTarget,
                    "loop-invariant-code-motion",
                )
                hoisted = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    invariant.result,
                    "loop-invariant-subset-hoisting",
                )
                # Subset hoisting adds temporary tensor loop arguments. Drop
                # their now-unused yields before bufferization, otherwise the
                # alias analysis may allocate/copy a dynamic accumulator tile.
                canonical = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(), hoisted.result, "canonicalize"
                )
                buff = bufferization.OneShotBufferizeOp(
                    canonical.result, bufferize_function_boundaries=True,
                    allow_return_allocs_from_loops=True,
                    )

                funcs = structured.MatchOp.match_op_names(
                    transform.AnyOpType.get(),
                    buff.result,
                    ["func.func"],
                )

                target = _promote_buffers_to_stack(funcs.result)

                linalg2loops = transform.ApplyRegisteredPassOp(
                    transform.OperationType.get("func.func"),
                    target,
                    "convert-linalg-to-loops",
                )

                # Lower vector.multi_reduction to vector.contract (+ some helpful patterns).
                with InsertionPoint(transform.ApplyPatternsOp(linalg2loops).patterns):
                    vector.ApplyLowerMaskedTransfersPatternsOp()
                    vector.ApplyTransferPermutationPatternsOp()
                    vector.ApplyVectorReductionToContractPatternsOp()

                # Lower vector.contract to vector.outerproduct. Also drop unit
                # dims, specifically to prevent vector.transfer_read of vector<[4]x1xf32>,
                # which can't be lowered in generic path.
                with InsertionPoint(transform.ApplyPatternsOp(linalg2loops).patterns):
                    vector.ApplyCastAwayVectorLeadingOneDimPatternsOp()
                    tensor.ApplyFoldTensorSubsetOpsIntoVectorTransfersPatternsOp()
                    vector.ApplyLowerContractionPatternsOp(lowering_strategy=vector.VectorContractLowering.OuterProduct)
                    vector.ApplyLowerMasksPatternsOp()
                    transform.ApplyCanonicalizationPatternsOp()

                all_loops = structured.MatchOp.__base__(
                    transform.AnyOpType.get(),
                    buff.result,
                    interface=structured.MatchInterfaceEnum.LoopLikeInterface
                )

                transform.apply_licm(
                    all_loops.result,
                )

                loop.loop_hoist_loop_invariant_subsets(
                    all_loops.result,
                )

                dealloced = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    buff.result,
                    "buffer-deallocation-pipeline",
                )
                converted = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    dealloced.result,
                    "convert-bufferization-to-memref",
                )
                transform.YieldOp([converted.result])

        def arm_sme_lowering_schedule():
            sequence = transform.NamedSequenceOp(
                "__arm_sme_lowering_schedule",
                [transform.AnyOpType.get()],
                [transform.AnyOpType.get()],
                arg_attrs = [{"transform.consumed": UnitAttr.get()}],
            )
            with InsertionPoint(sequence.body):
                transform.lower_to_arm_sme(
                    sequence.bodyTarget,
                )
                # Fuse integer outerproducts into SME widening MOPA operations.
                funcs = structured.MatchOp.match_op_names(
                    transform.OperationType.get("func.func"),
                    sequence.bodyTarget,
                    ["func.func"],
                )
                transform.ApplyRegisteredPassOp(
                    transform.OperationType.get("func.func"),
                    funcs.result,
                    "arm-sme-outer-product-fusion",
                )
                res = cleanup_schedule(sequence.bodyTarget)
                transform.YieldOp([res])

        def lower_to_llvm():
            sequence = transform.NamedSequenceOp(
                "__lower_to_llvm_schedule",
                [transform.AnyOpType.get()],
                [transform.AnyOpType.get()],
                arg_attrs = [{"transform.consumed": UnitAttr.get()}],
            )
            with InsertionPoint(sequence.body):
                transform.lower_to_llvm_new(
                    sequence.bodyTarget,
                    reassociate_fp_reductions=True,
                    enable_arm_sve=True,
                    enable_index_optimizations=True,
                    vscale_range=0,
                )
                res = cleanup_schedule(sequence.bodyTarget)
                transform.YieldOp([res])

        def cleanup_schedule(target):
            cse = transform.ApplyRegisteredPassOp(
                transform.AnyOpType.get(),
                target,
                "cse",
            )

            with InsertionPoint(transform.ApplyPatternsOp(cse).patterns):
                structured.apply_patterns_linalg_tiling_canonicalization()
                loop.apply_patterns_scf_for_loop_canonicalization()

            looplike = structured.MatchOp.__base__(
                transform.AnyOpType.get(),
                cse.result,
                interface=structured.MatchInterfaceEnum.LoopLikeInterface
            )

            transform.apply_licm(
                looplike.result,
            )

            funcs = structured.MatchOp.match_op_names(
                transform.AnyOpType.get(),
                cse.result,
                ["func.func"]
            )

            a = transform.structured.HoistRedundantVectorTransfersOp(
                transform.AnyOpType.get(),
                funcs.result,
            )

            b = transform.structured.HoistRedundantVectorBroadcastsOp(
                transform.AnyOpType.get(),
                a.result,
            )

            transform.ApplyRegisteredPassOp(
                transform.AnyOpType.get(),
                b.result,
                "canonicalize",
            )
            return cse.result

        def vector_lowering():
            sequence = transform.NamedSequenceOp(
                "__vector_lowering_schedule",
                [transform.AnyOpType.get()],
                [transform.AnyOpType.get()],
                arg_attrs = [{"transform.consumed": UnitAttr.get()}],
            )

            with InsertionPoint(sequence.body):
                funcs = structured.MatchOp.match_op_names(
                    sequence.bodyTarget,
                    ["func.func"],
                )
                with InsertionPoint(transform.ApplyPatternsOp(funcs.result).patterns):
                    # Lower potention multireduction before contration patters to avoid missing lowering opportunities after vector reduction to contract patterns.
                    vector.ApplyLowerMultiReductionPatternsOp(lowering_strategy=vector.VectorMultiReductionLowering.InnerReduction)
                    vector.ApplyLowerContractionPatternsOp(lowering_strategy=vector.VectorContractLowering.OuterProduct)
                    vector.ApplyTransferPermutationPatternsOp()
                    # Repeat lowerMultiReduction in case lowerContraction generated some multi reductions.
                    vector.ApplyLowerMultiReductionPatternsOp(lowering_strategy=vector.VectorMultiReductionLowering.InnerReduction)
                    # Do not split transfers back into vector.transfer_read
                    # branches here: dynamically sized boundary buffers can
                    # repeatedly match that split. The lower-transfer/SCF
                    # patterns below lower their masks directly.
                    vector.ApplyLowerTransferPatternsOp()
                    # TODO: Check if full unroll false is still necessary with tiling.
                    vector.ApplyTransferToScfPatternsOp(full_unroll=True)
                    vector.ApplyLowerShapeCastPatternsOp()

                funcs = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    funcs.result,
                    "lower-outer-reduction-sve",
                    options=f"vscale={self.sve_vscale}",
                )

                with InsertionPoint(transform.ApplyPatternsOp(funcs.result).patterns):
                    # TODO: CHECK if we still need that lowering strategy once we have auto tiling.
                    vector.ApplyLowerTransposePatternsOp()

                res_pass = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(), sequence.bodyTarget, "scf-for-to-while")
                # Cleanup after scf-for-to-while to eliminate any
                # bufferization.clone/redundant ops before LLVM lowering.
                cse = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(), res_pass.result, "cse")
                can = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(), cse.result, "canonicalize")
                transform.YieldOp([can])

        def opt():
            sequence = transform.NamedSequenceOp(
                "opt",
                [transform.OperationType.get("func.func")],
                [],
                arg_attrs = [{"transform.consumed": UnitAttr.get()}],
            )

            with InsertionPoint(sequence.body):


                fp = transform.ApplyRegisteredPassOp(
                    transform.OperationType.get("func.func"),
                    sequence.bodyTarget,
                    "arith-emulate-unsupported-floats",
                    options='source-types=f8E5M2,f8E4M3FN,bf16 target-type=f32'
                )

                fp2 = transform.ApplyRegisteredPassOp(
                    transform.OperationType.get("func.func"),
                    fp.result,
                    "arith-expand",
                    options='include-f8e5m2=true include-f8e4m3fn=true'
                )

                # math.exp2 has no polynomial approximation of its own and
                # would otherwise become a scalar exp2f libm call; inside the
                # ZA-using kernel each such call also pays for the lazy ZA
                # save.  Rewrite it as exp(x * ln 2) so the exp approximation
                # below inlines it.
                fp2 = transform.ApplyRegisteredPassOp(
                    transform.OperationType.get("func.func"),
                    fp2.result,
                    "test-expand-math",
                )
                poly = transform.ApplyRegisteredPassOp(
                    transform.OperationType.get("func.func"),
                    fp2.result,
                    "test-math-polynomial-approximation",
                )

                p = transform.get_parent_op(
                    transform.AnyOpType.get(),
                    poly.result,
                    deduplicate=True,
                )

                tptr = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    p,
                    "tptr-to-llvm",
                )


                cann = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    tptr.result,
                    "canonicalize",
                )


                fin = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    cann.result,
                    "finalize-memref-to-llvm",
                )

                casts = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    fin.result,
                    "reconcile-unrealized-casts",
                )

                transform.YieldOp([])

        def transform_main():
            sequence = transform.NamedSequenceOp(
                "__transform_main",
                [transform.AnyOpType.get()],
                [],
                arg_attrs = [{"transform.readonly": UnitAttr.get()}],
            )
            with InsertionPoint(sequence.body):
                funcs = structured.MatchOp.match_op_names(
                    transform.AnyOpType.get(),
                    sequence.bodyTarget,
                    ["func.func"]
                )
                module = transform.get_parent_op(
                    transform.AnyOpType.get(),
                    funcs.result,
                    deduplicate=True,
                )
                tiled_reductions = transform.IncludeOp(
                    [transform.AnyOpType.get()],
                    FlatSymbolRefAttr.get("reduction_tiling_schedule"),
                    transform.FailurePropagationMode.Propagate,
                    [module],
                )
                optimized_linalgs = transform.IncludeOp(
                    [transform.AnyOpType.get()],
                    FlatSymbolRefAttr.get("linalg_opts"),
                    transform.FailurePropagationMode.Suppress, # Flatten ew can emit failures for non-linalg ew ops, expected
                    [tiled_reductions],
                )
                optimized_linalgs = transform.IncludeOp(
                    [transform.AnyOpType.get()],
                    FlatSymbolRefAttr.get("__tile_batch_matmul_sme"),
                    transform.FailurePropagationMode.Propagate,
                    [optimized_linalgs],
                )
                vectorized = transform.IncludeOp(
                    [transform.AnyOpType.get()],
                    FlatSymbolRefAttr.get("__tile_and_vec_sme"),
                    transform.FailurePropagationMode.Propagate,
                    [optimized_linalgs],
                )
                bufferized = transform.IncludeOp(
                    [transform.AnyOpType.get()],
                    FlatSymbolRefAttr.get("__bufferize_schedule"),
                    transform.FailurePropagationMode.Propagate,
                    [vectorized],
                )
                sme = transform.IncludeOp(
                    [transform.AnyOpType.get()],
                    FlatSymbolRefAttr.get("__arm_sme_lowering_schedule"),
                    transform.FailurePropagationMode.Propagate,
                    [bufferized],
                )
                lowvec = transform.IncludeOp(
                    [transform.AnyOpType.get()],
                    FlatSymbolRefAttr.get("__vector_lowering_schedule"),
                    transform.FailurePropagationMode.Propagate,
                    [sme],
                )
                funcs = structured.MatchOp.match_op_names(
                    transform.OperationType.get("func.func"),
                    lowvec,
                    ["func.func"]
                )
                foreach = transform.ForeachOp(
                    [],
                    funcs,
                )
                foreachBody = foreach.body.blocks.append(transform.OperationType.get("func.func"))

                with InsertionPoint(foreachBody):
                    # passes for fp8
                    transform.IncludeOp(
                        [],
                        FlatSymbolRefAttr.get("opt"),
                        transform.FailurePropagationMode.Propagate,
                        [foreachBody.arguments[0]],
                    )
                    transform.YieldOp([])

                transform.IncludeOp(
                    [transform.AnyOpType.get()],
                    FlatSymbolRefAttr.get("__lower_to_llvm_schedule"),
                    transform.FailurePropagationMode.Propagate,
                    [lowvec],
                )

                transform.YieldOp([])


        with Context() as ctx, Location.unknown():
            mod = Module.create()
            mod.operation.attributes["transform.with_named_sequence"] = UnitAttr.get()

            with InsertionPoint(mod.body):
                linalg_opts()
                _add_outer_reduction_tiling_schedule(
                    enable_tiling=_outer_reduction_tiling_enabled(src, options)
                )
                tile_batch_matmul_sme()
                tile_matmul_sme()
                bufferize_schedule()
                arm_sme_lowering_schedule()
                vector_lowering()
                opt()
                lower_to_llvm()
                transform_main()

            ## Append our transform to the original source
            return src + "\n" + str(mod)

    @timer
    def _optimize_ttsharedir(self, src: str, options):
        # A backend instance is reused across kernels; do not reuse its SME choice.
        self._used_sme = False
        has_matmul = re.search(r"\blinalg\.(?:batch_)?matmul\b", src) is not None
        # Track whether the SME pipeline was used for this kernel so that
        # _llir_to_bin can pass the correct -mattr flags to llc. Passing `+sme`
        # to llc for IR generated specifically for SVE can cause ISel failures.
        if (os.environ.get("TRITON_SHARED_FORCE_SME_PIPELINE", "0") == "1"):
            if not has_matmul:
                warnings.warn("Running SME pipeline on payload without matmul.")
            self._used_sme = True
            return self._sme_transform(src, options)
        if (os.environ.get("TRITON_SHARED_FORCE_SVE_PIPELINE", "0") == "1"):
            return self._sve_transform(src, options)
        if not self.cpu_arch == "aarch64":
            return src

        if ("sme" in self.cpu_features and has_matmul):
            self._used_sme = True
            return self._sme_transform(src, options)
        if ("sve" in self.cpu_features):
            return self._sve_transform(src, options)

        warnings.warn("Neither SME or SVE detected/enabled, skipping transform.")
        return src

    def _extract_mlir_function(self, filepath: str) -> None:
        """
        Reads an MLIR source file, retains external llvm.func declarations and
        extracts the multiple llvm.func definition with it's body, then overwrites the file
        with these declarations followed by the function body.

        Args:
            filepath: Path to the MLIR source file to process.
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        #Line without "{" Considered as llvm.func declaration
        decl_pattern = re.compile(r"^\s*llvm\.func\b.*\)[^{]*$")
        body_start_pattern = re.compile(r"^\s*llvm\.func\b.*\{")

        decl_lines = []
        body_lines = []
        in_body = False
        brace_balance = 0
        output = "#loc = loc(unknown)\n"

        for line in lines:
            if not in_body:
                # Collect external declarations (no body)
                if decl_pattern.match(line):
                    decl_lines.append(line)
                    continue
                # Detect start of first function with body
                if body_start_pattern.search(line):
                    in_body = True
                    brace_balance = line.count('{') - line.count('}')
                    body_lines.append(line)
                    continue
            else:
                body_lines.append(line)
                brace_balance += line.count('{') - line.count('}')

                #Resetting in_body flag after finishing a llvm.func definition.
                if brace_balance == 0:
                    in_body=False

        if not body_lines:
            return

        # Dedent the function body block
        dedented_body = textwrap.dedent(''.join(body_lines)).strip() + '\n'

        # Combine declarations and body
        output += ''.join(decl_lines).strip()
        if decl_lines:
            output += '\n\n'
        output += dedented_body

        # Overwrite file
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(output)


    @staticmethod
    def _add_cumsum_vector_post_pipeline(pm):
        # Bufferize preserved transfers before converting the scan vectors to LLVM.
        triton_shared.to_llir.add_convert_linalg_to_affine_loops(pm)
        triton_shared.to_llir.add_empty_tensor_to_alloc_tensor(pm)
        triton_shared.to_llir.add_one_shot_bufferize(pm)
        triton_shared.to_llir.add_convert_vector_to_scf(pm)
        triton_shared.to_llir.add_lower_affine(pm)
        triton_shared.to_llir.add_convert_linalg_to_loops(pm)
        triton_shared.to_llir.add_expand_strided_metadata(pm)
        triton_shared.to_llir.add_convert_scf_to_cf(pm)
        triton_shared.to_llir.add_convert_math_to_libm(pm)
        triton_shared.to_llir.add_convert_vector_to_llvm(
            pm, reassociate_fp_reductions=True)
        triton_shared.to_llir.add_convert_to_llvm(pm)
        triton_shared.to_llir.add_mark_nontemporal_loads(pm)
        triton_shared.to_llir.add_promote_i1_to_i8(pm)


    @timer
    def _ttsharedir_to_llir(self, ttsharedir: str):
        with tempfile.TemporaryDirectory() as tmpdir:
            ttshared_path = os.path.join(tmpdir, "ttshared.mlir")
            llmlir_path = os.path.join(tmpdir, "ll.mlir")
            llir_path = os.path.join(tmpdir, "ll.ir")
            Path(ttshared_path).write_text(ttsharedir)
            kernel_debug_dir = _new_debug_dump_dir(ttsharedir)
            _dump_ir_if_needed(kernel_debug_dir, [ttshared_path])
            context = ir.context()
            triton_shared.ir.load_dialects(context)
            mod = ir.parse_mlir_module(ttshared_path, context)
            pm = ir.pass_manager(context)
            pm.enable_debug()
            use_cumsum_vector_post_pipeline = (
                _acl_opt_enabled()
                and "triton_shared.cumsum_vector_scan" in ttsharedir
            )


            if os.environ.get("TRITON_SHARED_FORCE_SME_PIPELINE", "0") == "1" or \
               os.environ.get("TRITON_SHARED_FORCE_SVE_PIPELINE", "0") == "1" or \
               (self.cpu_arch == "aarch64" and {"sme", "sve"} & set(self.cpu_features)):
                # DEBUG: run passes one at a time and dump IR between each
                if kernel_debug_dir:
                    os.makedirs(kernel_debug_dir, exist_ok=True)
                    Path(os.path.join(kernel_debug_dir, "00_input.mlir")).write_text(str(mod))

                    pm1 = ir.pass_manager(context)
                    triton_shared.to_llir.add_transform_interpreter(pm1)
                    pm1.run(mod)
                    Path(os.path.join(kernel_debug_dir, "01_after_transform_interpreter.mlir")).write_text(str(mod))

                    pm2 = ir.pass_manager(context)
                    triton_shared.to_llir.add_test_transform_dialect_erase_schedule(pm2)
                    pm2.run(mod)
                    Path(os.path.join(kernel_debug_dir, "02_after_erase_schedule.mlir")).write_text(str(mod))

                    pm_hoist = ir.pass_manager(context)
                    triton_shared.to_llir.add_hoist_static_allocs(pm_hoist)
                    pm_hoist.run(mod)

                    pm3 = ir.pass_manager(context)
                    if use_cumsum_vector_post_pipeline:
                        self._add_cumsum_vector_post_pipeline(pm3)
                    else:
                        triton_shared.to_llir.add_convert_math_to_libm(pm3)
                        triton_shared.to_llir.add_convert_vector_to_llvm(
                            pm3, reassociate_fp_reductions=True)
                        triton_shared.to_llir.add_convert_to_llvm(pm3)
                        triton_shared.to_llir.add_mark_nontemporal_loads(pm3)
                        triton_shared.to_llir.add_promote_i1_to_i8(pm3)
                    pm3.run(mod)
                    Path(os.path.join(kernel_debug_dir, "03_after_convert_to_llvm.mlir")).write_text(str(mod))

                    pm4 = ir.pass_manager(context)
                    triton_shared.to_llir.add_canonicalizer(pm4)
                    pm4.run(mod)
                    Path(os.path.join(kernel_debug_dir, "04_after_canonicalize.mlir")).write_text(str(mod))

                    pm5 = ir.pass_manager(context)
                    triton_shared.to_llir.add_strip_debug_info(pm5)
                    pm5.run(mod)
                    Path(os.path.join(kernel_debug_dir, "05_after_strip_debug.mlir")).write_text(str(mod))

                    pm6 = ir.pass_manager(context)
                    triton_shared.to_llir.add_llvm_legalize_float8_types(pm6)
                    pm6.run(mod)
                    Path(os.path.join(kernel_debug_dir, "06_after_legalize_float8.mlir")).write_text(str(mod))
                else:
                    triton_shared.to_llir.add_transform_interpreter(pm)
                    triton_shared.to_llir.add_test_transform_dialect_erase_schedule(pm)
                    triton_shared.to_llir.add_hoist_static_allocs(pm)
                    if use_cumsum_vector_post_pipeline:
                        self._add_cumsum_vector_post_pipeline(pm)
                    else:
                        triton_shared.to_llir.add_convert_math_to_libm(pm)
                        triton_shared.to_llir.add_convert_vector_to_llvm(
                            pm, reassociate_fp_reductions=True)
                        triton_shared.to_llir.add_convert_to_llvm(pm)
                        triton_shared.to_llir.add_mark_nontemporal_loads(pm)
                        triton_shared.to_llir.add_promote_i1_to_i8(pm)
                    triton_shared.to_llir.add_canonicalizer(pm)
                    triton_shared.to_llir.add_strip_debug_info(pm)
                    triton_shared.to_llir.add_llvm_legalize_float8_types(pm)
            else:
                triton_shared.to_llir.add_convert_linalg_to_affine_loops(pm)
                triton_shared.to_llir.add_empty_tensor_to_alloc_tensor(pm)
                triton_shared.to_llir.add_one_shot_bufferize(pm)
                triton_shared.to_llir.add_lower_affine(pm)
                triton_shared.to_llir.add_convert_linalg_to_loops(pm)
                triton_shared.to_llir.add_expand_strided_metadata(pm)
                triton_shared.to_llir.add_convert_scf_to_cf(pm)
                triton_shared.to_llir.add_convert_math_to_libm(pm)
                triton_shared.to_llir.add_convert_vector_to_llvm(
                    pm, reassociate_fp_reductions=True)
                triton_shared.to_llir.add_convert_to_llvm(pm)
                triton_shared.to_llir.add_mark_nontemporal_loads(pm)
                triton_shared.to_llir.add_promote_i1_to_i8(pm)
                triton_shared.to_llir.add_strip_debug_info(pm)

            pm.run(mod)
            Path(llmlir_path).write_text(str(mod))

            # TritonShared-MLIR to LLVM-MLIR
            self._extract_mlir_function(llmlir_path)
            _dump_ir_if_needed(kernel_debug_dir, [llmlir_path])
            # LLVM-MLIR to LLVM-IR
            mlir_translate_path = _get_llvm_bin_path("mlir-translate")
            subprocess.check_call([mlir_translate_path, llmlir_path,
                "--mlir-to-llvmir",
                "-o",
                llir_path])
            _dump_ir_if_needed(kernel_debug_dir, [llir_path])
            return Path(llir_path).read_text()


    def _sme_pipeline_used(self):
        return os.environ.get("TRITON_SHARED_FORCE_SME_PIPELINE", "0") == "1" \
            or (self.cpu_arch == "aarch64" and "sme" in self.cpu_features
                and getattr(self, "_used_sme", False))

    def _llvm_target_flags(self):
        """Target selection shared by the IR optimizer and the code generator.

        Both have to be told the same machine.  `llc` was already getting it;
        `opt` was not, and without a triple it builds a TargetTransformInfo for
        a machine with no vector registers, so LoopVectorize declines every
        loop and the whole kernel body stays scalar.  Passing -mtriple to opt
        also makes it stamp the matching `target datalayout` into the IR it
        emits, which is what llc then reads.
        """
        if self._sme_pipeline_used():
            features = "+sme,+dotprod,+v9a,+v8.5a,+v8.4a,+v8.3a,+v8.2a,+v8.1a,+sve,+sve2"
            if "bf16" in self.cpu_features:
                features += ",+bf16"
            return (
                "-mtriple=aarch64-linux-gnu",
                f"-mattr={features}",
            )
        if os.environ.get("TRITON_SHARED_FORCE_SVE_PIPELINE", "0") == "1" \
            or (self.cpu_arch == "aarch64" and "sve" in self.cpu_features):
            features = "+sve,+dotprod,+v8.5a,+v8.4a,+v8.3a,+v8.2a,+v8.1a,+spe"
            if "bf16" in self.cpu_features:
                features += ",+bf16"
            return (
                "-mtriple=aarch64-linux-gnu",
                f"-mattr={features}",
            )
        return ()


    @timer
    def _optimize_llir(self, llir: str, options=None):
        if options is not None and options.enable_fast_math:
            llir = _add_fast_math_attrs(llir)
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = os.path.join(tmpdir, "kernel.ll")
            llir_path = os.path.join(tmpdir, "ll.ir")
            Path(src_path).write_text(llir)
            opt_path = _get_llvm_bin_path("opt")
            if os.path.exists(opt_path):
                use_o3 = options is not None and options.enable_opt_o3
                #FIXME: should we add other opt optimizations too?
                subprocess.check_call([
                    opt_path,
                    "-S",
                    *self._llvm_target_flags(),
                    # SME-pipeline kernels run entirely in streaming mode
                    # (aarch64_pstate_sm_body); LLVM disables scalable
                    # auto-vectorization there by default, which leaves every
                    # elementwise loop scalar.  Opt-in via
                    # TRITON_SHARED_ENABLE_SME_STREAMING_AUTOVEC=1.
                    *(["-enable-scalable-autovec-in-streaming-mode"]
                      if options is not None
                      and options.enable_sme_streaming_autovec
                      and self._sme_pipeline_used() else []),
                    ("-passes=default<O3>" if use_o3 else
                     "-passes=function(loop-mssa(loop-rotate,loop-idiom),instcombine<max-iterations=1;no-verify-fixpoint>,sroa),simplifycfg,dse,loop-vectorize"),
                    src_path,
                    "-o",
                    llir_path,
                ])
                kernel_debug_dir = _new_debug_dump_dir(llir)
                _dump_ir_if_needed(kernel_debug_dir, [llir_path])
                return Path(llir_path).read_text()
        return llir


    @timer
    def _llir_to_bin(self, llir: str, metadata, options):
        pattern = r"define void @(\w+)\(.+"
        matches = re.findall(pattern, llir)
        assert len(matches) != 0
        metadata["name"] = matches[0]
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = os.path.join(tmpdir, "kernel.ll")
            dst_path = os.path.join(tmpdir, "kernel.o")
            Path(src_path).write_text(llir)
            llc_path = _get_llvm_bin_path("llc")
            flags = self._llvm_target_flags()
            if flags:
                flags += ("-disable-interleaved-load-combine=true",)
                if options.disable_machine_scheduler:
                    flags += ("-enable-misched=false",)
                    flags += ("-enable-post-misched=false",)

            fp_flags = ["-fp-contract=fast"] if options.enable_fast_math else []
            subprocess.check_call([llc_path, src_path, "-filetype=obj", "-O3"] + fp_flags + ["-o", dst_path] + list(flags))
            ## dump binary
            _debug_dump_dir = os.getenv("TRITON_SHARED_DUMP_PATH", "")
            _dump_ir_if_needed(_debug_dump_dir, [dst_path])
            return Path(dst_path).read_bytes()



    def add_stages(self, stages, options):
        stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
        stages["ttsharedir"] = lambda src, metadata: self._optimize_ttsharedir(self._ttir_to_ttsharedir(src, options), options)
        stages["llir"] = lambda src, metadata: self._optimize_llir(self._ttsharedir_to_llir(src), options)
        stages["obj"] = lambda src, metadata: self._llir_to_bin(src, metadata, options)


    @functools.lru_cache()
    def hash(self):
        # Normalize unset and explicit enablement to one cache identity while
        # keeping ACL and linalg modes independent.
        return (
            f"{self.target}-acl={int(_acl_opt_enabled())}"
            f"-linalg={int(_enable_linalg_tiling_pipeline())}"
        )

    # The CPU backend does not use any extra python modules, return an empty dictionary
    def get_module_map(self) -> Dict[str, ModuleType]:
        return {}
