using ..RCCLLoader: librccl

const NULL = C_NULL
const INT_MIN = typemin(Cint)
# RCCL accepts the opaque HIP stream handle supplied by AMDGPU.
const hipStream_t = Ptr{Cvoid}

macro check(call)
    quote
        local status = $(esc(call))
        status == ncclSuccess || throw(NCCLError(status))
        status
    end
end
