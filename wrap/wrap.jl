using Clang.Generators
import Clang.LibClang as LC
using JuliaFormatter

include_dir = abspath(get(ENV, "ROCM_PATH", "/opt/rocm"), "include")
cd(@__DIR__)
header = joinpath(include_dir, "rccl", "rccl.h")
isfile(header) || error("Missing $header. Set ROCM_PATH to a ROCm installation with development headers.")

args = get_default_args()
push!(args, "-isystem$include_dir", "-D__HIP_PLATFORM_AMD__")
options = load_options("generator.toml")
ctx = create_context([header], args, options)
# Clang can recover from a missing include by substituting int for unknown C types.
tu = only(ctx.trans_units)
for i in 1:LC.clang_getNumDiagnostics(tu)
    diagnostic = LC.clang_getDiagnostic(tu, i - 1)
    severity = LC.clang_getDiagnosticSeverity(diagnostic)
    LC.clang_disposeDiagnostic(diagnostic)
    severity in (LC.CXDiagnostic_Error, LC.CXDiagnostic_Fatal) &&
        error("Clang could not parse $header. See the diagnostics above.")
end
build!(ctx, BUILDSTAGE_NO_PRINTING)

# Check RCCL status returns while preserving pointer and string returns.
for node in get_nodes(ctx.dag)
    Generators.is_function(node) || continue
    body = node.exprs[1].args[2]
    ccall_expr = only(body.args)
    signature = ccall_expr.args[end]
    if signature.args[end] == :ncclResult_t
        body.args[1] = Expr(:macrocall, Symbol("@check"), nothing, ccall_expr)
    end
end

build!(ctx, BUILDSTAGE_PRINTING_ONLY)
format_file(options["general"]["output_file_path"], YASStyle())
