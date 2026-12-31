// ---------------------------------------------------------------- NGX calls straight into OptiScaler
// Included from upscaler.inl. The NGX functions the upscaler uses are defined here instead of linking
// NVIDIA's static NGX loader (nvsdk_ngx_s.lib). That loader looks for nvngx.dll through the registry and
// LoadLibrary and relies on OptiScaler intercepting the load; some OptiScaler builds (AMD-NR 0.3.5.8.24) no
// longer do that for this path, and NGX init failed. OptiScaler exports the NGX entry points itself, so the
// calls go to whichever loaded module exports them (winmm.dll for Styx 1, nvngx.dll where OptiScaler is
// installed under that name). The NVSDK_NGX_Parameter_* helpers are thin wrappers around the parameter
// object's own virtual methods, as in NVIDIA's library.

static HMODULE NgxModule()
{
    static HMODULE module = nullptr;
    if (module == nullptr) {
        static const wchar_t* const names[] = { L"winmm.dll", L"nvngx.dll", L"version.dll", L"dxgi.dll", L"d3d12.dll",
                                                L"dbghelp.dll", L"winhttp.dll", L"wininet.dll", L"OptiScaler.dll" };
        for (const wchar_t* name : names) {
            HMODULE m = GetModuleHandleW(name);
            if (m != nullptr && GetProcAddress(m, "NVSDK_NGX_D3D11_Init_Ext") != nullptr &&
                GetProcAddress(m, "NVSDK_NGX_D3D11_EvaluateFeature") != nullptr) {
                module = m;
                wchar_t path[MAX_PATH] {};
                GetModuleFileNameW(m, path, MAX_PATH);
                LOGI("upscaler: NGX entry points from %ls", path);
                break;
            }
        }
    }
    return module;
}

template <class Fn> static Fn NgxProc(const char* name)
{
    HMODULE m = NgxModule();
    return m != nullptr ? reinterpret_cast<Fn>(GetProcAddress(m, name)) : nullptr;
}

// The SDK's C++ Init (with feature info) is NVIDIA's own wrapper around the exported Init_Ext.
NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_Init(unsigned long long id, const wchar_t* path, ID3D11Device* device,
                                                 const NVSDK_NGX_FeatureCommonInfo*, NVSDK_NGX_Version version)
{
    using Fn = NVSDK_NGX_Result(NVSDK_CONV*)(unsigned long long, const wchar_t*, ID3D11Device*, NVSDK_NGX_Version,
                                             const NVSDK_NGX_Parameter*);
    auto fn = NgxProc<Fn>("NVSDK_NGX_D3D11_Init_Ext");
    return fn ? fn(id, path, device, version, nullptr) : NVSDK_NGX_Result_FAIL_NotImplemented;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_Shutdown1(ID3D11Device* device)
{
    using Fn = NVSDK_NGX_Result(NVSDK_CONV*)(ID3D11Device*);
    auto fn = NgxProc<Fn>("NVSDK_NGX_D3D11_Shutdown1");
    return fn ? fn(device) : NVSDK_NGX_Result_FAIL_NotImplemented;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_GetCapabilityParameters(NVSDK_NGX_Parameter** out)
{
    using Fn = NVSDK_NGX_Result(NVSDK_CONV*)(NVSDK_NGX_Parameter**);
    auto fn = NgxProc<Fn>("NVSDK_NGX_D3D11_GetCapabilityParameters");
    return fn ? fn(out) : NVSDK_NGX_Result_FAIL_NotImplemented;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_DestroyParameters(NVSDK_NGX_Parameter* params)
{
    using Fn = NVSDK_NGX_Result(NVSDK_CONV*)(NVSDK_NGX_Parameter*);
    auto fn = NgxProc<Fn>("NVSDK_NGX_D3D11_DestroyParameters");
    return fn ? fn(params) : NVSDK_NGX_Result_FAIL_NotImplemented;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_CreateFeature(ID3D11DeviceContext* ctx, NVSDK_NGX_Feature feature,
                                                          NVSDK_NGX_Parameter* params, NVSDK_NGX_Handle** out)
{
    using Fn = NVSDK_NGX_Result(NVSDK_CONV*)(ID3D11DeviceContext*, NVSDK_NGX_Feature, NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
    auto fn = NgxProc<Fn>("NVSDK_NGX_D3D11_CreateFeature");
    return fn ? fn(ctx, feature, params, out) : NVSDK_NGX_Result_FAIL_NotImplemented;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_ReleaseFeature(NVSDK_NGX_Handle* handle)
{
    using Fn = NVSDK_NGX_Result(NVSDK_CONV*)(NVSDK_NGX_Handle*);
    auto fn = NgxProc<Fn>("NVSDK_NGX_D3D11_ReleaseFeature");
    return fn ? fn(handle) : NVSDK_NGX_Result_FAIL_NotImplemented;
}

// The helpers evaluate through the C variant; OptiScaler exports the C++ one, which takes the same arguments.
// No progress callback is used.
NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_EvaluateFeature_C(ID3D11DeviceContext* ctx, const NVSDK_NGX_Handle* handle,
                                                              const NVSDK_NGX_Parameter* params,
                                                              PFN_NVSDK_NGX_ProgressCallback_C)
{
    using Fn = NVSDK_NGX_Result(NVSDK_CONV*)(ID3D11DeviceContext*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, void*);
    auto fn = NgxProc<Fn>("NVSDK_NGX_D3D11_EvaluateFeature");
    return fn ? fn(ctx, handle, params, nullptr) : NVSDK_NGX_Result_FAIL_NotImplemented;
}

void NVSDK_CONV NVSDK_NGX_Parameter_SetF(NVSDK_NGX_Parameter* p, const char* name, float v) { p->Set(name, v); }
void NVSDK_CONV NVSDK_NGX_Parameter_SetUI(NVSDK_NGX_Parameter* p, const char* name, unsigned int v) { p->Set(name, v); }
void NVSDK_CONV NVSDK_NGX_Parameter_SetI(NVSDK_NGX_Parameter* p, const char* name, int v) { p->Set(name, v); }
void NVSDK_CONV NVSDK_NGX_Parameter_SetD3d11Resource(NVSDK_NGX_Parameter* p, const char* name, ID3D11Resource* v)
{
    p->Set(name, v);
}
NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_Parameter_GetI(NVSDK_NGX_Parameter* p, const char* name, int* out)
{
    return p->Get(name, out);
}
