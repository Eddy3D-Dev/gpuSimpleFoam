// Stand-in for NVIDIA AmgX, which does not exist for Apple GPUs: set-up calls
// succeed, everything that needs a matrix's values fails with a message.
//
// This file is part of gpuSimpleFoam (GPL v3, see the LICENSE file).
#ifndef gs_amgx_c_h
#define gs_amgx_c_h

#include <cstdio>

enum AMGX_RC { AMGX_RC_OK = 0, AMGX_RC_NOT_IMPLEMENTED = 11 };
enum AMGX_Mode { AMGX_mode_dDDI };
enum AMGX_SOLVE_STATUS { AMGX_SOLVE_SUCCESS = 0, AMGX_SOLVE_FAILED = 1 };
typedef struct gsNoAmgx *AMGX_config_handle, *AMGX_resources_handle,
    *AMGX_matrix_handle, *AMGX_vector_handle, *AMGX_solver_handle;

inline AMGX_RC AMGX_get_error_string(AMGX_RC, char* buf, const int n)
{
    std::snprintf(buf, n, "AmgX is not available in the Metal build; use gpuAMG for this solve");
    return AMGX_RC_OK;
}

#define GS_AMGX_STUB(name, result)                                             \
    template<class... A> inline AMGX_RC name(const A&...) { return result; }
GS_AMGX_STUB(AMGX_initialize, AMGX_RC_OK)
GS_AMGX_STUB(AMGX_finalize, AMGX_RC_OK)
GS_AMGX_STUB(AMGX_config_create, AMGX_RC_OK)
GS_AMGX_STUB(AMGX_config_destroy, AMGX_RC_OK)
GS_AMGX_STUB(AMGX_resources_create_simple, AMGX_RC_OK)
GS_AMGX_STUB(AMGX_resources_destroy, AMGX_RC_OK)
GS_AMGX_STUB(AMGX_matrix_destroy, AMGX_RC_OK)
GS_AMGX_STUB(AMGX_vector_destroy, AMGX_RC_OK)
GS_AMGX_STUB(AMGX_solver_destroy, AMGX_RC_OK)
// upstream creates these empty handles for every solver, used or not
GS_AMGX_STUB(AMGX_matrix_create, AMGX_RC_OK)
GS_AMGX_STUB(AMGX_vector_create, AMGX_RC_OK)
GS_AMGX_STUB(AMGX_matrix_upload_all, AMGX_RC_NOT_IMPLEMENTED)
GS_AMGX_STUB(AMGX_vector_upload, AMGX_RC_NOT_IMPLEMENTED)
GS_AMGX_STUB(AMGX_vector_download, AMGX_RC_NOT_IMPLEMENTED)
GS_AMGX_STUB(AMGX_solver_create, AMGX_RC_NOT_IMPLEMENTED)
GS_AMGX_STUB(AMGX_solver_setup, AMGX_RC_NOT_IMPLEMENTED)
GS_AMGX_STUB(AMGX_solver_solve, AMGX_RC_NOT_IMPLEMENTED)
GS_AMGX_STUB(AMGX_solver_get_iterations_number, AMGX_RC_NOT_IMPLEMENTED)
GS_AMGX_STUB(AMGX_solver_get_status, AMGX_RC_NOT_IMPLEMENTED)
GS_AMGX_STUB(AMGX_solver_resetup, AMGX_RC_NOT_IMPLEMENTED)
GS_AMGX_STUB(AMGX_matrix_replace_coefficients, AMGX_RC_NOT_IMPLEMENTED)
#undef GS_AMGX_STUB

#endif
