@doc replace(ParallelKernel.HIDE_COMMUNICATION_DOC, "@init_parallel_kernel" => "@init_parallel_stencil")
macro hide_communication(args...)
    check_initialized(__module__);
    checks = inplace_hide_communication_checks(__module__, args...)
    esc(quote
        $(checks...)
        ParallelStencil.ParallelKernel.@hide_communication($(args...))
    end);
end

# Runtime checks that none of the kernels called within @hide_communication has in-place arrays (keyword argument `inplace`): the computations of the boundary regions and of the inner region run concurrently on different streams, which in-place updates do not support.
function inplace_hide_communication_checks(caller::Module, args...)
    package = get_package(caller)
    if (package ∉ INPLACE_SUPPORTED_PACKAGES) || isempty(args) || !isa(args[end], Expr) return [] end
    checks = Expr[]
    postwalk(args[end]) do ex
        if isa(ex, Expr) && ex.head == :macrocall && ex.args[1] == Symbol("@parallel") && is_call(ex.args[end])
            push!(checks, :(ParallelStencil.check_no_inplace_hide_communication($(create_metadata_call(ex.args[end])))))
        end
        return ex
    end
    return checks
end
@doc replace(ParallelKernel.GET_PRIORITY_STREAM_DOC, "@init_parallel_kernel" => "@init_parallel_stencil")
macro get_priority_stream(args...)
    check_initialized(__module__);
    esc(:(ParallelStencil.ParallelKernel.@get_priority_stream($(args...))));
end
@doc replace(ParallelKernel.GET_STREAM_DOC, "@init_parallel_kernel" => "@init_parallel_stencil")
macro get_stream(args...)
    check_initialized(__module__);
    esc(:(ParallelStencil.ParallelKernel.@get_stream($(args...))));
end
