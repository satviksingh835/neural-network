// Makes the UI (an ImGui window), which is needed to show the ImPlot loss plot
//
// Backend: GLFW + OpenGL 3. macOS only offers a core profile for GL 3.2 and
// above, so the hints below ask for 3.2 core with forward compatibility; that
// same combination is valid on Linux and Windows, which keeps one code path.

#include "LossPlot.hpp"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <implot.h>

#include <GLFW/glfw3.h>

#include <cstdio>

namespace {

// GLSL 150 is the shader version that pairs with a GL 3.2 core context.
const char* const GLSL_VERSION = "#version 150";

void glfw_error_callback(int error, const char* description) {
    std::fprintf(stderr, "GLFW error %d: %s\n", error, description);
}

}  // namespace

bool showLossPlotWindow(const std::vector<double>& loss_history) {
    glfwSetErrorCallback(glfw_error_callback);
    if (glfwInit() == GLFW_FALSE) {
        return false;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 2);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);

    GLFWwindow* window = glfwCreateWindow(960, 640, "Training Loss", nullptr, nullptr);
    if (window == nullptr) {
        glfwTerminate();
        return false;
    }

    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);  // vsync, as the Direct3D path did with Present(1, 0)

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImGui::StyleColorsDark();

    const bool imgui_initialized = ImGui_ImplGlfw_InitForOpenGL(window, true);
    const bool renderer_initialized = imgui_initialized && ImGui_ImplOpenGL3_Init(GLSL_VERSION);
    if (!renderer_initialized) {
        if (imgui_initialized) {
            ImGui_ImplGlfw_Shutdown();
        }
        ImPlot::DestroyContext();
        ImGui::DestroyContext();
        glfwDestroyWindow(window);
        glfwTerminate();
        return false;
    }

    while (glfwWindowShouldClose(window) == GLFW_FALSE) {
        glfwPollEvents();

        // Spend no time rendering while minimised or hidden; this stands in for
        // the occlusion test the swap chain used to provide.
        if (glfwGetWindowAttrib(window, GLFW_ICONIFIED) != 0) {
            glfwWaitEvents();
            continue;
        }

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        ImGui::SetNextWindowSize(ImVec2(900, 560), ImGuiCond_FirstUseEver);
        ImGui::Begin("Training Loss");
        drawLossPlot(loss_history);
        ImGui::End();
        ImGui::Render();

        // The framebuffer is measured in pixels, which is not the window size in
        // screen coordinates on a Retina display.
        int framebuffer_width = 0;
        int framebuffer_height = 0;
        glfwGetFramebufferSize(window, &framebuffer_width, &framebuffer_height);
        glViewport(0, 0, framebuffer_width, framebuffer_height);
        glClearColor(0.10f, 0.10f, 0.10f, 1.00f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glfwSwapBuffers(window);
    }

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return true;
}
