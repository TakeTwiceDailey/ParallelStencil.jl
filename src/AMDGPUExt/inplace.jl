## COMMIT KERNEL FOR IN-PLACE UPDATES (see src/inplace.jl)

function inplace_commit_kernel_amdgpu!(A, buf, ranges, w, ::Val{e}, ::Val{bdims}, nblocks_xy, blkz_skip::Int, li_first::Int, li_last::Int, skip_first::Int, skip_last::Int) where {e, bdims}
    blkx, blky, blkz = Int(AMDGPU.workgroupIdx().x), Int(AMDGPU.workgroupIdx().y), Int(AMDGPU.workgroupIdx().z) + blkz_skip
    apply_skip = (AMDGPU.workgroupIdx().z == AMDGPU.gridGroupDim().z)
    nli = ParallelStencil.inplace_commit_count(li_first, li_last, skip_first, skip_last, apply_skip)
    idx = Int(AMDGPU.workitemIdx().x) - 1
    while idx < nli
        li = ParallelStencil.inplace_commit_li(idx, li_first, skip_first, skip_last, apply_skip)
        ParallelStencil.inplace_commit_entry!(A, buf, ranges, w, e, bdims, nblocks_xy, li, blkx, blky, blkz)
        idx += Int(AMDGPU.workgroupDim().x)
    end
    return nothing
end

function ParallelStencil.inplace_commit_backend!(::Val{:AMDGPU}, A, buf, ranges, w, e::Val, bdims::Val, nblocks, stream, blkz_skip::Int, nbz_launch::Int, li_first::Int, li_last::Int, skip_first::Int, skip_last::Int)
    nthreads = min(256, cld(li_last - li_first + 1, 32)*32)
    AMDGPU.@roc gridsize=(nblocks[1], nblocks[2], nbz_launch) groupsize=nthreads stream=stream inplace_commit_kernel_amdgpu!(A, buf, ranges, w, e, bdims, (nblocks[1], nblocks[2]), blkz_skip, li_first, li_last, skip_first, skip_last)
    return nothing
end
