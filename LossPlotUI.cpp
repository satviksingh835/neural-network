// Makes the UI (an ImGui window), which is needed to show the ImPlot loss plot

#include "LossPlot.hpp"

#include <windows.h>
#include <d3d11.h>
#include <imgui.h>
#include <imgui_impl_dx11.h>
#include <imgui_impl_win32.h>
#include <implot.h>

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(
    HWND window, UINT message, WPARAM wparam, LPARAM lparam
);

namespace {
ID3D11Device* device = nullptr;
ID3D11DeviceContext* device_context = nullptr;
IDXGISwapChain* swap_chain = nullptr;
ID3D11RenderTargetView* render_target = nullptr;
UINT resize_width = 0;
UINT resize_height = 0;
bool imgui_ready = false;

bool create_render_target() {
    ID3D11Texture2D* back_buffer = nullptr;
    if (FAILED(swap_chain->GetBuffer(0, IID_PPV_ARGS(&back_buffer)))) {
        return false;
    }

    const HRESULT result = device->CreateRenderTargetView(back_buffer, nullptr, &render_target);
    back_buffer->Release();
    return SUCCEEDED(result);
}

bool create_device(HWND window) {
    DXGI_SWAP_CHAIN_DESC description = {};
    description.BufferCount = 2;
    description.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    description.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    description.OutputWindow = window;
    description.SampleDesc.Count = 1;
    description.Windowed = TRUE;
    description.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;

    const D3D_FEATURE_LEVEL feature_levels[] = {
        D3D_FEATURE_LEVEL_11_0,
        D3D_FEATURE_LEVEL_10_0
    };
    D3D_FEATURE_LEVEL feature_level;
    HRESULT result = D3D11CreateDeviceAndSwapChain(
        nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0,
        feature_levels, ARRAYSIZE(feature_levels), D3D11_SDK_VERSION,
        &description, &swap_chain, &device, &feature_level, &device_context
    );
    if (result == DXGI_ERROR_UNSUPPORTED) {
        result = D3D11CreateDeviceAndSwapChain(
            nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0,
            feature_levels, ARRAYSIZE(feature_levels), D3D11_SDK_VERSION,
            &description, &swap_chain, &device, &feature_level, &device_context
        );
    }

    return SUCCEEDED(result) && create_render_target();
}

void cleanup_device() {
    if (render_target != nullptr) { 
        render_target->Release();
        render_target = nullptr;
    }
    if (swap_chain != nullptr) {
        swap_chain->Release();
        swap_chain = nullptr;
    }
    if (device_context != nullptr) {
        device_context->Release();
        device_context = nullptr;
    }
    if (device != nullptr) {
        device->Release();
        device = nullptr;
    }
}

LRESULT WINAPI window_proc(HWND window, UINT message, WPARAM wparam, LPARAM lparam) { 
    if (imgui_ready && ImGui_ImplWin32_WndProcHandler(window, message, wparam, lparam)) {
        return TRUE;
    }

    switch (message) {
    case WM_SIZE:
        if (wparam != SIZE_MINIMIZED) {
            resize_width = LOWORD(lparam);
            resize_height = HIWORD(lparam);
        }
        return 0;
    case WM_SYSCOMMAND:
        if ((wparam & 0xfff0) == SC_KEYMENU) {
            return 0;
        }
        break;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(window, message, wparam, lparam);
}
}

bool showLossPlotWindow(const std::vector<double>& loss_history) {
    const wchar_t* class_name = L"TrainingLossPlotWindow";
    WNDCLASSEXW window_class = {};
    window_class.cbSize = sizeof(window_class);
    window_class.style = CS_CLASSDC;
    window_class.lpfnWndProc = window_proc;
    window_class.hInstance = GetModuleHandleW(nullptr);
    window_class.lpszClassName = class_name;

    if (RegisterClassExW(&window_class) == 0) {
        return false;
    }

    HWND window = CreateWindowW(
        class_name, L"Training Loss", WS_OVERLAPPEDWINDOW,
        100, 100, 960, 640, nullptr, nullptr, window_class.hInstance, nullptr
    );
    if (window == nullptr) {
        UnregisterClassW(class_name, window_class.hInstance);
        return false;
    }

    if (!create_device(window)) {
        cleanup_device();
        DestroyWindow(window);
        UnregisterClassW(class_name, window_class.hInstance);
        return false;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImGui::StyleColorsDark();
    const bool imgui_initialized = ImGui_ImplWin32_Init(window);
    const bool renderer_initialized = imgui_initialized && ImGui_ImplDX11_Init(device, device_context);
    imgui_ready = imgui_initialized;
    if (!renderer_initialized) {
        if (imgui_initialized) {
            ImGui_ImplWin32_Shutdown();
        }
        imgui_ready = false;
        ImPlot::DestroyContext();
        ImGui::DestroyContext();
        cleanup_device();
        DestroyWindow(window);
        UnregisterClassW(class_name, window_class.hInstance);
        return false;
    }

    ShowWindow(window, SW_SHOWDEFAULT);
    UpdateWindow(window);

    bool succeeded = true;
    bool done = false;
    bool occluded = false;
    while (!done) {
        MSG message;
        while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
            if (message.message == WM_QUIT) {
                done = true;
            }
        }
        if (done) {
            break;
        }

        if (occluded && swap_chain->Present(0, DXGI_PRESENT_TEST) == DXGI_STATUS_OCCLUDED) {
            Sleep(10);
            continue;
        }
        occluded = false;

        if (resize_width != 0 && resize_height != 0) {
            render_target->Release();
            render_target = nullptr;
            const HRESULT result = swap_chain->ResizeBuffers(
                0, resize_width, resize_height, DXGI_FORMAT_UNKNOWN, 0
            );
            resize_width = 0;
            resize_height = 0;
            if (FAILED(result) || !create_render_target()) {
                succeeded = false;
                break;
            }
        }

        ImGui_ImplDX11_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();
        ImGui::SetNextWindowSize(ImVec2(900, 560), ImGuiCond_FirstUseEver);
        ImGui::Begin("Training Loss");
        drawLossPlot(loss_history);
        ImGui::End();
        ImGui::Render();

        const float clear_color[] = {0.10f, 0.10f, 0.10f,1.00f};
        device_context->OMSetRenderTargets(1, &render_target, nullptr);
        device_context->ClearRenderTargetView(render_target, clear_color);
        ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());

        const HRESULT result = swap_chain->Present(1, 0);
        if (FAILED(result)) {
            succeeded = false;
            break;
        }
        occluded = result == DXGI_STATUS_OCCLUDED; 
    }

    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    imgui_ready = false;
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    cleanup_device();
    DestroyWindow(window);
    UnregisterClassW(class_name, window_class.hInstance);
    return succeeded;
}
