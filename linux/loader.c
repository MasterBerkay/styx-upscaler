// StyxLinuxLoader.addon64: loads OptiScaler late, for Proton / Wine.
//
// OptiScaler raises a requested D3D feature level of 11_0 to 11_1. Under Proton, Styx's DX11 check then fails and
// the game falls back to DX9. So OptiScaler is installed as nvngx.dll, which nothing loads by itself, instead of
// winmm.dll. This ReShade add-on loads it when the game's swapchain exists, which is after that check.
// StyxUpscaler.addon64 finds the NGX functions in it at the first upscaled frame.
//
// Plain C against ReShade's exported C functions, so mingw-w64 is enough. Build: see build.sh.

#include <stdbool.h>
#include <stdint.h>
#include <windows.h>
#include <psapi.h>

#define RESHADE_API_VERSION 20    // ReShade 6.8.0
#define EVENT_INIT_SWAPCHAIN 6    // reshade::addon_event::init_swapchain

__declspec(dllexport) const char* NAME = "Styx Linux Loader";
__declspec(dllexport) const char* DESCRIPTION = "Loads OptiScaler (nvngx.dll) after the game's DX11 check.";

static HMODULE g_reshade;

static FARPROC ReShadeProc(const char* name)
{
    if (g_reshade == NULL) {
        HMODULE modules[1024];
        DWORD bytes = 0;
        if (!K32EnumProcessModules(GetCurrentProcess(), modules, sizeof(modules), &bytes))
            return NULL;
        if (bytes > sizeof(modules))
            bytes = sizeof(modules);
        for (DWORD i = 0; i < bytes / sizeof(HMODULE); ++i) {
            if (GetProcAddress(modules[i], "ReShadeRegisterAddon") && GetProcAddress(modules[i], "ReShadeUnregisterAddon")) {
                g_reshade = modules[i];
                break;
            }
        }
    }
    return g_reshade ? GetProcAddress(g_reshade, name) : NULL;
}

static void OnInitSwapchain(void* swapchain, bool resize)
{
    (void)swapchain;
    (void)resize;
    static LONG done;
    if (InterlockedExchange(&done, 1))
        return;
    wchar_t path[MAX_PATH + 16];
    DWORD n = GetModuleFileNameW(NULL, path, MAX_PATH);
    while (n > 0 && path[n - 1] != L'\\')
        --n;
    lstrcpyW(path + n, L"nvngx.dll");
    LoadLibraryW(path);
}

BOOL WINAPI DllMain(HMODULE module, DWORD reason, LPVOID reserved)
{
    (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) {
        bool (*add)(void*, uint32_t) = (bool (*)(void*, uint32_t))(void*)ReShadeProc("ReShadeRegisterAddon");
        void (*event)(void*, uint32_t, void*) = (void (*)(void*, uint32_t, void*))(void*)ReShadeProc("ReShadeRegisterEventForAddon");
        if (!add || !event || !add(module, RESHADE_API_VERSION))
            return FALSE;
        event(module, EVENT_INIT_SWAPCHAIN, (void*)&OnInitSwapchain);
    } else if (reason == DLL_PROCESS_DETACH) {
        void (*remove)(void*) = (void (*)(void*))(void*)ReShadeProc("ReShadeUnregisterAddon");
        if (remove)
            remove(module);
    }
    return TRUE;
}
