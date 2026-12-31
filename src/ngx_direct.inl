// ---------------------------------------------------------------- NGX calls straight into OptiScaler
// Included from addon.cpp's upscaler.inl. The NGX functions the upscaler uses are defined here instead of linking
// NVIDIA's static NGX loader (nvsdk_ngx_s.lib). That loader looks for nvngx.dll through the registry and
// LoadLibrary and relies on OptiScaler intercepting the load; some OptiScaler builds (AMD-NR 0.3.5.8.24) no
// longer do that for this path, and NGX init failed. OptiScaler exports the NGX entry points itself, so the
// calls go to whichever loaded module exports them. The NVSDK_NGX_Parameter_* helpers are thin wrappers around
// the parameter object's own virtual methods, as in NVIDIA's library.
//
// OptiScaler is installed as nvngx.dll and loaded by LoadOptiScaler() once the game's swapchain exists. As a
// proxy DLL (winmm.dll, up to v1.4.0) it is active from the start and raises the feature level of the game's
// DX11 check, which fails under Proton. An OptiScaler that is already loaded under a proxy name is used as is.
//
// Every call is guarded: a fault inside OptiScaler or a driver is logged and switches the upscaler off, the game
// keeps running.

static bool g_ngxFaulted = false;
static DWORD g_faultCode = 0;
static void* g_faultAddress = nullptr;

static int NgxFault(DWORD code, EXCEPTION_POINTERS* ep)
{
    g_faultCode = code;
    g_faultAddress = ep->ExceptionRecord->ExceptionAddress;
    return EXCEPTION_EXECUTE_HANDLER;
}

static NVSDK_NGX_Result LogNgxFault(const char* what)
{
    g_ngxFaulted = true;
    HMODULE m = nullptr;
    char name[MAX_PATH] = "?";
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           static_cast<LPCSTR>(g_faultAddress), &m))
        GetModuleFileNameA(m, name, MAX_PATH);
    const char* base = strrchr(name, '\\');
    LOGE("upscaler: %s crashed (exception 0x%08lx at %s+0x%llx), upscaler switched off", what, g_faultCode,
         base ? base + 1 : name,
         static_cast<unsigned long long>(static_cast<uint8_t*>(g_faultAddress) - reinterpret_cast<uint8_t*>(m)));
    return NVSDK_NGX_Result_Fail;
}

// Only modules in the game folder count: NVIDIA's driver has an nvngx.dll with the same exports.
static std::wstring GameFolder()
{
    wchar_t path[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, path, MAX_PATH);
    if (wchar_t* slash = wcsrchr(path, L'\\'))
        slash[1] = L'\0';
    return path;
}

static HMODULE NgxModule()
{
    static HMODULE module = nullptr;
    if (module == nullptr) {
        const std::wstring folder = GameFolder();
        for (const wchar_t* name : {L"nvngx.dll", L"winmm.dll", L"version.dll", L"dbghelp.dll", L"winhttp.dll",
                                    L"wininet.dll", L"OptiScaler.dll", L"OptiScaler.asi"}) {
            HMODULE m = GetModuleHandleW((folder + name).c_str());
            if (m != nullptr && GetProcAddress(m, "NVSDK_NGX_D3D11_Init_Ext") != nullptr &&
                GetProcAddress(m, "NVSDK_NGX_D3D11_EvaluateFeature") != nullptr) {
                module = m;
                LOGI("upscaler: using OptiScaler's NGX interface (%ls)", name);
                break;
            }
        }
    }
    return module;
}

// Loads OptiScaler from the game folder unless it already runs under a proxy name.
static void LoadOptiScaler()
{
    static bool tried = false;
    if (tried)
        return;
    tried = true;
    if (NgxModule() != nullptr) {
        LOGW("upscaler: OptiScaler was loaded as a proxy DLL. Since v1.5.0 it belongs in nvngx.dll, delete the old "
             "winmm.dll");
        return;
    }
    const std::wstring path = GameFolder() + L"nvngx.dll";
    if (GetFileAttributesW(path.c_str()) == INVALID_FILE_ATTRIBUTES) {
        LOGW("upscaler: OptiScaler not found, nvngx.dll is missing next to the game exe");
        return;
    }
    // OptiScaler reads its ini when it loads. Unless DLSS is chosen it has no use for NVIDIA's own NGX runtime,
    // and starting that anyway is an extra step that only NVIDIA cards would go through.
    const std::string ini = GameDirFile("OptiScaler.ini");
    char choice[32] = {};
    GetPrivateProfileStringA("Upscalers", "Dx11Upscaler", "auto", choice, sizeof(choice), ini.c_str());
    const bool mayUseDlss = _stricmp(choice, "dlss") == 0 || _stricmp(choice, "auto") == 0;
    WritePrivateProfileStringA("DLSS", "Enabled", mayUseDlss ? "auto" : "false", ini.c_str());
    if (LoadLibraryW(path.c_str()) == nullptr)
        LOGW("upscaler: loading nvngx.dll failed (error %lu)", GetLastError());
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
    if (!fn)
        return NVSDK_NGX_Result_FAIL_NotImplemented;
    __try {
        return fn(id, path, device, version, nullptr);
    } __except (NgxFault(GetExceptionCode(), GetExceptionInformation())) {
        return LogNgxFault(__FUNCTION__);
    }
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_Shutdown1(ID3D11Device* device)
{
    using Fn = NVSDK_NGX_Result(NVSDK_CONV*)(ID3D11Device*);
    auto fn = NgxProc<Fn>("NVSDK_NGX_D3D11_Shutdown1");
    if (!fn)
        return NVSDK_NGX_Result_FAIL_NotImplemented;
    __try {
        return fn(device);
    } __except (NgxFault(GetExceptionCode(), GetExceptionInformation())) {
        return LogNgxFault(__FUNCTION__);
    }
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_GetCapabilityParameters(NVSDK_NGX_Parameter** out)
{
    using Fn = NVSDK_NGX_Result(NVSDK_CONV*)(NVSDK_NGX_Parameter**);
    auto fn = NgxProc<Fn>("NVSDK_NGX_D3D11_GetCapabilityParameters");
    if (!fn)
        return NVSDK_NGX_Result_FAIL_NotImplemented;
    __try {
        return fn(out);
    } __except (NgxFault(GetExceptionCode(), GetExceptionInformation())) {
        return LogNgxFault(__FUNCTION__);
    }
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_DestroyParameters(NVSDK_NGX_Parameter* params)
{
    using Fn = NVSDK_NGX_Result(NVSDK_CONV*)(NVSDK_NGX_Parameter*);
    auto fn = NgxProc<Fn>("NVSDK_NGX_D3D11_DestroyParameters");
    if (!fn)
        return NVSDK_NGX_Result_FAIL_NotImplemented;
    __try {
        return fn(params);
    } __except (NgxFault(GetExceptionCode(), GetExceptionInformation())) {
        return LogNgxFault(__FUNCTION__);
    }
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_CreateFeature(ID3D11DeviceContext* ctx, NVSDK_NGX_Feature feature,
                                                          NVSDK_NGX_Parameter* params, NVSDK_NGX_Handle** out)
{
    using Fn = NVSDK_NGX_Result(NVSDK_CONV*)(ID3D11DeviceContext*, NVSDK_NGX_Feature, NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
    auto fn = NgxProc<Fn>("NVSDK_NGX_D3D11_CreateFeature");
    if (!fn)
        return NVSDK_NGX_Result_FAIL_NotImplemented;
    __try {
        return fn(ctx, feature, params, out);
    } __except (NgxFault(GetExceptionCode(), GetExceptionInformation())) {
        return LogNgxFault(__FUNCTION__);
    }
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_ReleaseFeature(NVSDK_NGX_Handle* handle)
{
    using Fn = NVSDK_NGX_Result(NVSDK_CONV*)(NVSDK_NGX_Handle*);
    auto fn = NgxProc<Fn>("NVSDK_NGX_D3D11_ReleaseFeature");
    if (!fn)
        return NVSDK_NGX_Result_FAIL_NotImplemented;
    __try {
        return fn(handle);
    } __except (NgxFault(GetExceptionCode(), GetExceptionInformation())) {
        return LogNgxFault(__FUNCTION__);
    }
}

// The helpers evaluate through the C variant; OptiScaler exports the C++ one, which takes the same arguments.
// No progress callback is used.
NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_EvaluateFeature_C(ID3D11DeviceContext* ctx, const NVSDK_NGX_Handle* handle,
                                                              const NVSDK_NGX_Parameter* params,
                                                              PFN_NVSDK_NGX_ProgressCallback_C)
{
    using Fn = NVSDK_NGX_Result(NVSDK_CONV*)(ID3D11DeviceContext*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, void*);
    auto fn = NgxProc<Fn>("NVSDK_NGX_D3D11_EvaluateFeature");
    if (!fn)
        return NVSDK_NGX_Result_FAIL_NotImplemented;
    __try {
        return fn(ctx, handle, params, nullptr);
    } __except (NgxFault(GetExceptionCode(), GetExceptionInformation())) {
        return LogNgxFault(__FUNCTION__);
    }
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
